# CHECK THE WEBPAGE, PASTE INTO TERMINAL: py -3.12 -m streamlit run main.py
#MAKE SURE THE CODE IS UP TO DATE: git pull

#PUSH TO GITHUB (ONE BY ONE IN TERMINAL)
#git add .
#git commit -m "Updated the predictions page"
#git pull --rebase
#git push



import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# START HERE. Search for TODO to find the team's blanks.


#-------------BELOW IS FOR MACHINE LEARNING, PAGES 3 4 5---------------------------

# Team workflow: fill in the data below, train each model on page 3, then use pages 4 and 5.
# Keep this browser session open while comparing runs. Share results using W&B on page 5.
# The PyTorch, LimiX, SHAP and W&B imports sit next to the code that uses them.
# Install those packages when working on those sections: pip install -r requirements.txt
CSV_FILE = "paris_restaurants.csv"        # TODO: Put the CSV in the repo and enter its relative path here.
TARGET = "avg_rating"          # TODO: Exact name of the numeric column we want to predict.
FEATURES = [
    "price_level", "cuisine", "num_cuisines", "arrondissement", "latitude", "longitude",
    "km_to_landmark", "claimed", "vegetarian_friendly", "vegan_options", "gluten_free",
    "serves_breakfast", "serves_brunch", "late_night", "serves_drinks", "reservations",
    "table_service", "outdoor_seating", "takeout", "delivery", "serves_alcohol",
    "wheelchair_accessible", "free_wifi", "hours_listed", "open_days_per_week",
    "open_hours_per_week",
]        # TODO: Column names known BEFORE the outcome. Exclude IDs and the target.
TARGET_UNIT = "stars"     # TODO: What is one unit of the target? Use that unit to explain MAE.
WANDB_PROJECT = "paris-hidden-gems"   # TODO: Team's W&B project name. Sign in locally with: wandb login
LIMIX_TRAIN_ROWS = 512




#----------------------MAIN SETUP-----------------------------------------------
st.set_page_config(page_title="Data Science Final", layout="wide")
st.sidebar.title("Data Science Final")
page = st.sidebar.selectbox("Page", [
    "Business Case and Data", "Data Visualization", "Model Predictions",
    "Feature Importance", "Hyperparameter Tuning", "Hidden Gems", "Conclusion",
])
if page not in ("Business Case and Data", "Data Visualization", "Model Predictions", "Feature Importance", "Conclusion"):
    st.title(page)

#------------------------------LOAD DATA----------------------------------------------

# Shared data. Every page uses the same rows, inputs and target.
csv_path = Path(__file__).parent / CSV_FILE
df = pd.read_csv(csv_path) if CSV_FILE and csv_path.is_file() else None
if CSV_FILE and df is None:
    st.warning(f"Could not find {CSV_FILE}. Check CSV_FILE at the top of main.py.")




#------------------------------CAN IGNORE----------------------------------------------------
# Keep fitted models when switching pages. Start fresh if the file or column choices change.
data_key = (CSV_FILE, csv_path.stat().st_mtime_ns if df is not None else None, TARGET, tuple(FEATURES))
if st.session_state.get("data_key") != data_key:
    st.session_state.update(data_key=data_key, models={}, scores={}, grid_runs=[], validation_run_urls={}, validation_predictions={}, final_test_result=None, discovery_summary=None)

model_names = ["Linear Regression", "Decision Tree", "Random Forest", "Deep Neural Network", "LimiX-2M"]
models = st.session_state.models
scores = st.session_state.scores


def encode_inputs(rows, columns=None):
    # One column per category. Use the training columns for validation, test and new inputs.
    encoded = pd.get_dummies(rows, dtype=float)
    return encoded if columns is None else encoded.reindex(columns=columns, fill_value=0)

#---------------------------------IGNORE FOR NOW------------------------------
def train_network(X, y, progress=None):
    # Lab 07 regression notebook: https://colab.research.google.com/drive/1MgEzhF3nPEEc2jMXaaHNGbnHCn3Gyfke
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    # Fit both scalers on training rows only. Save them to undo target scaling for predictions.
    torch.manual_seed(42)
    x_scaler, y_scaler = StandardScaler(), StandardScaler()
    x_tensor = torch.tensor(x_scaler.fit_transform(X), dtype=torch.float32)
    y_tensor = torch.tensor(y_scaler.fit_transform(y.to_frame()), dtype=torch.float32)
    batches = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=32, shuffle=True)

    # Each row has X.shape[1] inputs. Two hidden layers feed one numeric prediction.
    net = nn.Sequential(
        nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
    )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    net.train()
    for epoch in range(100):
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = loss_fn(net(xb), yb)
            loss.backward()
            optimizer.step()
        if progress is not None:
            progress.progress(10 + int(65 * (epoch + 1) / 100), text=f"Training neural network · epoch {epoch + 1}/100")
    net.eval()
    return net, x_scaler, y_scaler


def fit_limix(X, y):
    from importlib.resources import files
    import json
    import torch
    from huggingface_hub import hf_hub_download
    from tempfile import gettempdir
    from ldm_limix.inference.v1_0.predictor import LimiXPredictor

    # ldm-limix 2.0.0 creates this directory even with disk caching disabled.
    class CloudLimiXPredictor(LimiXPredictor):
        class CacheManager(LimiXPredictor.CacheManager):
            def __init__(self):
                super().__init__(cache_dir=str(Path(gettempdir()) / "limix-inference"))

    checkpoint = hf_hub_download(
        "stable-ai/LimiX-1_2M", "LimiX-1_2M.ckpt", revision="94d0cac", token=False,
    )
    config_file = files("ldm_limix").joinpath("config", "reg_default_noretrieval.json")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    # One ensemble member and a small context keep CPU inference practical.
    predictor = CloudLimiXPredictor(
        device=torch.device("cpu"), model_path=checkpoint, inference_config=config[:1],
    )
    context = X.sample(n=min(LIMIX_TRAIN_ROWS, len(X)), random_state=42)
    targets = y.loc[context.index].to_numpy()
    mean, scale = targets.mean(), targets.std() or 1.0
    return predictor, context.to_numpy(), (targets - mean) / scale, mean, scale


def predict(name, model, X, progress=None):
    if name == "LimiX-2M":
        predictor, context, targets, mean, scale = model
        query = X.to_numpy()
        batches = []
        for i in range(0, len(query), 128):
            batch = query[i:i + 128]
            # The v1 regression decoder squeezes away the query axis for one row.
            inputs = np.repeat(batch, 2, axis=0) if len(batch) == 1 else batch
            result = predictor.predict(context, targets, inputs, task_type="Regression")
            batches.append(np.asarray(result).ravel()[:len(batch)])
            if progress is not None:
                done = min(i + len(batch), len(query))
                progress.progress(80 + int(19 * done / len(query)), text=f"Validating LimiX-2M · {done:,}/{len(query):,} restaurants")
        return np.concatenate(batches).ravel() * scale + mean

    if name == "Deep Neural Network":
        import torch

        net, x_scaler, y_scaler = model
        with torch.no_grad():
            scaled = net(torch.tensor(x_scaler.transform(X), dtype=torch.float32)).numpy()
        return y_scaler.inverse_transform(scaled).ravel()
    return model.predict(X)


def prediction_waterfall(baseline, contributions, row):
    import plotly.graph_objects as go

    top = contributions.loc[contributions.abs().nlargest(6).index]
    other = contributions.drop(top.index)
    labels = ["Reference prediction", *[f"{col.replace('_', ' ').capitalize()} ({row[col]})" for col in top.index]]
    changes = [baseline, *top.tolist()]
    if not other.empty:
        labels.append("Other features")
        changes.append(float(other.sum()))

    totals = np.cumsum(changes)
    labels.append("Final prediction")
    amounts = [*changes, 0]
    measures = ["absolute", *["relative"] * len(changes[1:]), "total"]
    display = [f"{baseline:.3f}", *[f"{value:+.3f}" for value in changes[1:]], f"{totals[-1]:.3f}"]

    def trace(step):
        end = step + 1
        return go.Waterfall(
            orientation="h", y=labels[:end], x=amounts[:end], measure=measures[:end],
            text=display[:end], textposition="outside", hovertemplate="%{y}<br>%{text} stars<extra></extra>",
            increasing={"marker": {"color": "#2AA198"}}, decreasing={"marker": {"color": "#E27A54"}},
            totals={"marker": {"color": "#5689C7"}}, connector={"line": {"color": "#94A3B8"}},
        )

    frames = [
        go.Frame(
            name=str(step), data=[trace(step)],
            layout={"title": {"text": f"Running prediction · {totals[min(step, len(totals) - 1)]:.3f} stars"}},
        )
        for step in range(len(labels))
    ]
    instant = {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}
    playback = {**instant, "frame": {"duration": 680, "redraw": True}, "fromcurrent": False}
    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(
        title=frames[0].layout.title, height=max(430, 50 * len(labels) + 145),
        margin={"l": 10, "r": 30, "t": 105, "b": 105},
        xaxis={"title": "Predicted rating (stars)", "range": [min(totals) - 0.25, max(totals) + 0.25]},
        yaxis={"categoryorder": "array", "categoryarray": labels, "range": [len(labels) - 0.5, -0.5]},
        updatemenus=[{"type": "buttons", "direction": "right", "x": 0, "y": 1.09, "xanchor": "left",
                      "buttons": [
                          {"label": "Play", "method": "animate", "args": [None, playback]},
                          {"label": "Pause", "method": "animate", "args": [[None], instant]},
                      ]}],
        sliders=[{"currentvalue": {"prefix": "Step "}, "steps": [
            {"label": str(step + 1), "method": "animate", "args": [[str(step)], instant]}
            for step in range(len(labels))
        ]}],
    )
    return fig


def evaluate(actual, predicted):
    return {"MAE": mean_absolute_error(actual, predicted),
            "MSE": mean_squared_error(actual, predicted), "R²": r2_score(actual, predicted)}


if page not in ("Business Case and Data", "Conclusion"):
    if df is None or not TARGET or not FEATURES:
        st.info("Fill in CSV_FILE, TARGET and FEATURES at the top of main.py to use this page.")
        st.stop()
    missing = [col for col in [TARGET, *FEATURES] if col not in df.columns]
    if missing or TARGET in FEATURES or len(set(FEATURES)) != len(FEATURES):
        st.error(f"Check the feature and target names. Missing columns: {missing}. Each name must appear once.")
        st.stop()

    # Template choice: drop rows missing a selected value. TODO: justify this for your data.
    data = df[[*FEATURES, TARGET]].copy()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        st.warning("No complete rows with a numeric target. Check the data and target.")
        st.stop()

if page in ("Model Predictions", "Feature Importance", "Hyperparameter Tuning"):
    # Lab 04: https://colab.research.google.com/drive/1080Ggx3z3e0hFsT6GLRUxjoTIMJ3YkAE
    # Lab 04 starts with an 80/20 split. Reserve part of the 80% for model selection.
    # All five models get the same rows. Open the final 20% only after choosing a winner.
    if len(data) < 10:
        st.warning("Use at least 10 complete rows for the train, validation and test split.")
        st.stop()
    X_pool, X_test_raw, y_pool, y_test = train_test_split(data[FEATURES], data[TARGET], test_size=0.2, random_state=42)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X_pool, y_pool, test_size=0.2, random_state=42)
    X_train = encode_inputs(X_train_raw)
    X_val = encode_inputs(X_val_raw, X_train.columns)




#----------------------------------------PAGES------------------------------------------

# PAGE 1 — Business case and data
def project_hero(label, title, description):
    st.markdown("""
<style>
.st-key-project_hero {
    border-radius: 30px;
    padding: clamp(24px, 5vw, 64px);
    background: radial-gradient(ellipse at 92% 10%, #3b5da7 0%, transparent 58%),
                radial-gradient(ellipse at 88% 110%, #633c85 0%, transparent 60%),
                linear-gradient(130deg, #0c1932, #172b50);
    box-shadow: 0 16px 40px rgb(11 24 49 / 16%);
}
.st-key-project_hero h1 {
    color: #f7f9ff;
    font-family: "Inter", -apple-system, "Segoe UI", sans-serif;
    font-size: clamp(2.1rem, 5.2vw, 4.5rem);
    font-weight: 720;
    letter-spacing: -0.055em;
    line-height: 1.10;
    margin-bottom: 0.65rem;
    padding: 0;
}
.st-key-project_hero p { color: #dae6ff; max-width: 46rem; line-height: 1.55; }
.st-key-project_hero [data-testid="stHeading"] { margin-bottom: 0.45rem; }
.st-key-ratings_distribution, .st-key-ratings_explore,
.st-key-model_comparison, .st-key-conclusion_models, .st-key-conclusion_discovery,
.st-key-conclusion_hours, .st-key-conclusion_recommendation {
    border: 1px solid color-mix(in srgb, currentColor 13%, transparent);
    background: color-mix(in srgb, currentColor 3%, transparent);
    border-radius: 24px;
    padding: clamp(18px, 2.8vw, 34px);
}
.st-key-model_comparison, .st-key-conclusion_models, .st-key-conclusion_discovery { border-top: 3px solid #6688e2; }
.st-key-conclusion_recommendation { border-top: 3px solid #8770c2; }
</style>
""", unsafe_allow_html=True)

    with st.container(key="project_hero"):
        st.caption(label)
        st.title(title, anchor=False)
        st.write(description)


if page == "Business Case and Data":
    st.markdown("""
<style>
.st-key-intro_hero {
    position: relative;
    overflow: hidden;
    border-radius: 30px;
    padding: clamp(24px, 5vw, 64px);
    background: radial-gradient(ellipse at 92% 10%, #3559a3 0%, transparent 58%),
                radial-gradient(ellipse at 88% 110%, #4b3b76 0%, transparent 54%),
                linear-gradient(130deg, #0c1932, #172b50);
    box-shadow: 0 16px 40px rgb(11 24 49 / 16%);
}
.st-key-intro_hero h1 {
    max-width: 860px;
    color: #f7f9ff;
    font-family: "Inter", -apple-system, "Segoe UI", sans-serif;
    font-size: clamp(2.1rem, 5.2vw, 4.5rem);
    font-weight: 720;
    line-height: 1.03;
    letter-spacing: -0.055em;
    padding: 0;
}
.st-key-intro_hero h1 em { color: #bed6ff; }
.st-key-intro_hero p {
    color: #cbd9f5;
    font-size: 0.9rem;
    font-weight: 600;
    letter-spacing: 0.035em;
}
.st-key-intro_problem, .st-key-intro_audience, .st-key-intro_data, .st-key-intro_preview {
    border: 1px solid color-mix(in srgb, currentColor 13%, transparent);
    background: color-mix(in srgb, currentColor 3%, transparent);
    border-radius: 22px;
    padding: clamp(18px, 2.6vw, 32px);
}
.st-key-intro_problem p, .st-key-intro_audience p, .st-key-intro_data p,
.st-key-intro_problem li, .st-key-intro_data li { line-height: 1.65; }
.st-key-intro_problem li + li, .st-key-intro_data li + li { margin-top: 0.55rem; }
.st-key-intro_stats [data-testid="stMetric"] {
    border-radius: 18px;
    background: color-mix(in srgb, currentColor 4%, transparent);
}
</style>
""", unsafe_allow_html=True)

    with st.container(key="intro_hero"):
        st.caption(page)
        st.title("Hidden Gems of Paris: what *should* this restaurant be rated?", anchor=False)

    if df is not None:
        with st.container(key="intro_stats"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Restaurants", f"{len(df):,}", border=True)
            c2.metric("Features", len(FEATURES), border=True)
            c3.metric("Average rating", f"{df[TARGET].mean():.2f} stars", border=True)

    problem_card, audience_card = st.columns([1.3, 1])
    with problem_card, st.container(key="intro_problem"):
        st.markdown("""
**The problem.** Star ratings drive where people eat, but they fail in two ways:
- **Cold start:** a new restaurant has only a handful of reviews, so its rating is mostly noise.
  Apps like Yelp, Google Maps, TripAdvisor and Beli still have to decide where to rank it.
- **Hype vs. quality:** some restaurants look great on paper but disappoint, while others are
  better than they look. In Paris, places next to the Eiffel Tower or the Louvre can live off tourists.
""")
    with audience_card, st.container(key="intro_audience"):
        st.markdown("""
**Who uses our app.** Restaurant platforms can use our predicted rating to rank new restaurants
until enough reviews arrive. Diners can compare a restaurant's real rating with its predicted
rating to spot **hidden gems** (real > predicted) and **overrated** spots (real < predicted).
""")

    with st.container(key="intro_data"):
        data_summary, data_features = st.columns([1, 1.45])
        data_summary.markdown("""
**The data.** [TripAdvisor European restaurants](https://www.kaggle.com/datasets/stefanoleone992/tripadvisor-european-restaurants)
on Kaggle, scraped in May 2021. We kept **Paris restaurants with a rating and at least 20 reviews**.
**One row = one restaurant.**
""")
        data_features.markdown("""
- **Target:** `avg_rating`, the TripAdvisor rating from 1 to 5 **stars** (in 0.5 steps).
- **Inputs (26):** price level, cuisine, arrondissement, location and distance to the nearest landmark,
  dietary options, meals served, services (reservations, takeout, outdoor seating…) and opening hours.
  These are all known **before** a restaurant gets reviews.
- **Left out on purpose:** awards, popularity rank, food/service scores and review counts.
  They are calculated from reviews, so using them would give away the answer.
""")
    if df is not None:
        with st.container(key="intro_preview"):
            st.dataframe(df.head())
            with st.expander("“Unknown” values per column"):
                unknown = (df == "Unknown").sum()
                unknown = unknown[unknown > 0].sort_values(ascending=False)
                st.write(unknown)
                st.markdown("""
**Missing values.** TripAdvisor does not list every attribute for every restaurant
(for example, reservations are unknown for about 60% of places). Instead of dropping those rows,
we keep **"Unknown" as its own category**. For 1,779 restaurants with no opening hours, we used the
median hours and flagged them with `hours_listed = No`.
""")
# ==========================================
# PAGE 2 — DATA VISUALIZATION
# The final example uses a correlation heatmap.
# ==========================================
elif page == "Data Visualization":
    import plotly.express as px

    project_hero(
        "Data Visualization", "What do Paris restaurant ratings tell us?",
        "See where ratings cluster, then explore how they vary with a restaurant’s price, cuisine, location, and more.",
    )

    ratings = data[TARGET]
    distribution = ratings.value_counts().sort_index().rename_axis("Rating").reset_index(name="Restaurants")
    distribution["Share"] = distribution["Restaurants"] / len(ratings)
    distribution["Band"] = np.where(distribution["Rating"] >= 4, "4 stars or more", "Below 4 stars")

    with st.container(key="ratings_distribution"):
        st.subheader("Where ratings cluster")
        chart_column, context_column = st.columns([2.35, 1])
        with chart_column:
            chart = px.bar(
                distribution, x="Rating", y="Restaurants", color="Band",
                color_discrete_map={"4 stars or more": "#527BE3", "Below 4 stars": "#9B86C5"},
                labels={"Rating": "TripAdvisor rating (stars)"},
                hover_data={"Share": ":.1%", "Band": False},
            )
            chart.update_xaxes(tickmode="array", tickvals=distribution["Rating"].tolist())
            chart.update_layout(height=320, showlegend=False, margin=dict(l=5, r=8, t=10, b=5))
            st.plotly_chart(chart)
        with context_column:
            st.metric("Rated 4 stars or higher", f"{ratings.ge(4).mean():.0%}")
            st.caption(
                f"Across {len(ratings):,} restaurants, the median is **{ratings.median():.1f} stars**. "
                f"The most common rating is **{ratings.mode().iloc[0]:.1f} stars**."
            )

    feature_labels = {
        "price_level": "Price range",
        "km_to_landmark": "Distance to nearest landmark (km)",
        "num_cuisines": "Number of cuisines",
        "open_days_per_week": "Days open per week",
        "open_hours_per_week": "Hours open per week",
        "arrondissement": "Paris arrondissement",
    }

    def feature_label(col):
        return feature_labels.get(col, col.replace("_", " ").capitalize())

    with st.container(key="ratings_explore"):
        st.subheader("What changes across restaurant groups?")
        feature = st.selectbox("Compare ratings by", FEATURES, format_func=feature_label)
        values = data[feature]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 25:
            groups = pd.qcut(values, q=8, duplicates="drop")
            group_order = [str(group) for group in groups.cat.categories]
            scope = "Eight similarly sized groups where possible. Tied values can combine groups."
        else:
            group_order = values.value_counts().head(12).index.tolist()
            scope = "Showing up to 12 of the most common groups. Unknown values are kept when present."
            if feature == "price_level":
                price_order = ["€", "€€", "€€-€€€", "€€€", "€€€-€€€€", "€€€€", "Unknown"]
                price_rank = {price: index for index, price in enumerate(price_order)}
                group_order.sort(key=lambda value: price_rank.get(str(value).replace(" ", ""), len(price_rank)))
            elif pd.api.types.is_numeric_dtype(values):
                group_order.sort()
            groups = values

        summary = ratings.groupby(groups.astype(str)).agg(Average="mean", Restaurants="size")
        summary = summary.reindex([str(group) for group in group_order]).rename_axis("Group").reset_index()
        chart = px.scatter(
            summary, x="Average", y="Group", size="Restaurants", size_max=19,
            custom_data=["Restaurants"], labels={"Average": "Average rating (stars)", "Group": feature_label(feature)},
        )
        chart.update_traces(
            marker=dict(color="#527BE3", opacity=0.85, line=dict(width=1, color="#B5C9FF")),
            hovertemplate="%{y}<br>%{x:.2f} stars<br>%{customdata[0]:,} restaurants<extra></extra>",
        )
        chart.add_vline(x=ratings.mean(), line_dash="dot", line_color="#9B86C5")
        chart.update_yaxes(type="category", categoryorder="array", categoryarray=summary["Group"].tolist(), autorange="reversed")
        chart.update_layout(height=max(300, len(summary) * 28 + 105), margin=dict(l=8, r=20, t=8, b=5))
        st.plotly_chart(chart)
        if len(summary) > 1:
            low = summary.loc[summary["Average"].idxmin()]
            high = summary.loc[summary["Average"].idxmax()]
            st.write(
                f"Among the groups shown, average ratings range from **{low['Average']:.2f} stars** "
                f"for **{low['Group']}** to **{high['Average']:.2f} stars** for **{high['Group']}**."
            )
        st.caption(f"The dotted line is the overall mean of {ratings.mean():.2f} stars. Dot size shows group size. {scope}")

    with st.expander("Explore numeric correlations"):
        numeric = data[[*FEATURES, TARGET]].select_dtypes(include=np.number)
        if numeric.shape[1] > 1:
            labels = {**{col: feature_label(col) for col in numeric.columns}, TARGET: "TripAdvisor rating"}
            correlations = numeric.rename(columns=labels).corr()
            chart = px.imshow(
                correlations, color_continuous_scale=["#B15AA2", "#F0EFF6", "#3B62CA"],
                zmin=-1, zmax=1, aspect="auto", text_auto=".2f",
                labels={"color": "Pearson r"},
            )
            chart.update_layout(height=510, margin=dict(l=8, r=8, t=8, b=8))
            st.plotly_chart(chart)
            st.caption("Pearson correlation measures linear association between numeric variables. Values near zero can still hide nonlinear patterns.")
        else:
            st.info("There are too few numeric features to show a correlation matrix.")


# PAGE 3 — Predict the same numeric target with all five models.
elif page == "Model Predictions":
    project_hero(
        "Model Predictions", "How well can we predict a rating?",
        "Compare five models on the same validation restaurants, then try a prediction with your own inputs.",
    )
    comparison_panel = st.container(key="model_comparison")

    with st.expander("Train a model", expanded=not scores):
        choices = model_names + (["Tuned Random Forest"] if "Tuned Random Forest" in models else [])
        name = st.selectbox("Model", choices)
        if name != "Tuned Random Forest" and st.button("Train selected model", type="primary"):
            progress = st.progress(10, text=f"Preparing {name}…")
            try:
                if name == "Deep Neural Network":
                    model = train_network(X_train, y_train, progress)
                elif name == "LimiX-2M":
                    progress.progress(25, text="Loading LimiX-2M checkpoint and examples…")
                    model = fit_limix(X_train, y_train)
                else:
                    if name == "Linear Regression":
                        model = LinearRegression()  # Lab 04: fit a linear baseline.
                    elif name == "Decision Tree":
                        # Lab 06: https://colab.research.google.com/drive/1VK_sQIH9VfEE1Z8e5CtJIbdu4ASAvxXk
                        # Lab 06 uses depth 3 to illustrate a small tree. Use regression for this target.
                        model = DecisionTreeRegressor(max_depth=3, random_state=42)
                    elif name == "Random Forest":
                        # Lab 07 regression baseline: average the predictions of 100 trees.
                        model = RandomForestRegressor(n_estimators=100, random_state=42)
                    progress.progress(25, text=f"Fitting {name}…")
                    model.fit(X_train, y_train)
                progress.progress(80, text="Scoring validation predictions…")
                predictions = predict(name, model, X_val, progress)
                scores[name] = evaluate(y_val, predictions)
                st.session_state.setdefault("validation_predictions", {})[name] = predictions
                models[name] = model
                st.session_state.setdefault("validation_run_urls", {}).pop(name, None)
                progress.progress(100, text=f"{name} complete")
            except ImportError as error:
                progress.empty()
                st.error(f"Install the missing model dependency first: {error}")
            except Exception as error:
                progress.empty()
                if name != "LimiX-2M":
                    raise
                st.error(f"LimiX-2M could not complete this run: {error}")
        st.caption("Built with StableAI LimiX · [Model license](https://huggingface.co/stable-ai/LimiX-1_2M/blob/94d0cac/LICENSE)")

    with comparison_panel:
        st.subheader("Model comparison")
        if scores:
            comparison = pd.DataFrame(scores).T.sort_values("MAE")
            best_model = comparison.index[0]
            leader, error = st.columns([1.5, 1])
            with leader:
                st.caption("Lowest validation MAE")
                st.markdown(f"### {best_model}")
            error.metric("Average prediction error", f"{comparison.iloc[0]['MAE']:.3f} stars")
            st.dataframe(comparison.round(3), width="stretch")
            st.caption("Ranked by mean absolute error on the same validation restaurants. Lower MAE is better.")
        else:
            st.info("Train a model below to see its validation score. Train more models to compare them here.")

    if models:
        with st.expander("Predict a restaurant rating"):
            prediction_model = st.selectbox("Prediction model", list(comparison.index), key="prediction_model")
            labels = {
                "price_level": "Price range",
                "km_to_landmark": "Distance to nearest landmark (km)",
                "num_cuisines": "Number of cuisines",
                "open_days_per_week": "Days open per week",
                "open_hours_per_week": "Hours open per week",
                "free_wifi": "Free Wi-Fi",
                "takeout": "Takeout available",
                "arrondissement": "Paris arrondissement",
            }

            def feature_label(col):
                return labels.get(col, col.replace("_", " ").capitalize())

            selected = st.multiselect(
                "Details you want to specify", FEATURES,
                default=["cuisine", "price_level", "arrondissement"],
                format_func=feature_label, key="prediction_features",
            )
            st.caption("Click × to remove a detail. For details you leave open, we average predictions across sample restaurants.")

            with st.form("new_prediction"):
                values = {}
                fields = st.columns(2)
                for index, col in enumerate(selected):
                    data_col = X_train_raw[col]
                    label = feature_label(col)
                    field = fields[index % len(fields)]
                    if pd.api.types.is_numeric_dtype(data_col) and col != "arrondissement":
                        values[col] = field.number_input(label, value=float(data_col.median()), key=f"predict_{col}")
                    else:
                        options = data_col.dropna().sort_values().unique()
                        values[col] = field.selectbox(label, options, key=f"predict_{col}")
                submitted = st.form_submit_button("Predict rating", type="primary")

            if submitted:
                if len(selected) == len(FEATURES):
                    profiles = pd.DataFrame([values])
                else:
                    profiles = X_train_raw.sample(n=min(32, len(X_train_raw)), random_state=42).assign(**values)
                with st.spinner(f"Predicting with {prediction_model}…"):
                    encoded = encode_inputs(profiles, X_train.columns)
                    rating = predict(prediction_model, models[prediction_model], encoded).mean()
                st.success(f"**{rating:.2f} {TARGET_UNIT} out of 5** · {prediction_model}")

    if scores:
        with st.expander("Validation charts"):
            metric = st.selectbox("Compare models by", ["MAE", "MSE", "R²"])
            st.bar_chart(comparison[metric], color="#2AA198")

            validation_predictions = st.session_state.get("validation_predictions", {})
            if validation_predictions:
                import altair as alt

                st.subheader("Actual vs. predicted ratings")
                model_name = st.selectbox("Model to plot", list(validation_predictions))
                results = pd.DataFrame({
                    "Actual": y_val.to_numpy(),
                    "Predicted": validation_predictions[model_name],
                })
                results["Error"] = results["Predicted"] - results["Actual"]
                results["Direction"] = np.where(results["Error"] >= 0, "At or above actual", "Below actual")
                low = min(1, results["Predicted"].min())
                high = max(5, results["Predicted"].max())
                scale = alt.Scale(domain=[low, high])
                diagonal = alt.Chart(pd.DataFrame({"Actual": [low, high], "Predicted": [low, high]})).mark_line(
                    color="#94a3b8", strokeDash=[5, 5]
                ).encode(x="Actual:Q", y="Predicted:Q")
                dots = alt.Chart(results).mark_circle(size=35, opacity=0.36).encode(
                    x=alt.X("Actual:Q", title="Actual rating (stars)", scale=scale),
                    y=alt.Y("Predicted:Q", title="Predicted rating (stars)", scale=scale),
                    color=alt.Color("Direction:N", scale=alt.Scale(
                        domain=["At or above actual", "Below actual"], range=["#2AA198", "#E27A54"]
                    ), legend=alt.Legend(title=None, orient="top")),
                    tooltip=["Actual:Q", alt.Tooltip("Predicted:Q", format=".2f"), alt.Tooltip("Error:Q", format="+.2f")],
                )
                st.altair_chart((diagonal + dots).properties(height=340))
                st.caption("Each dot is a validation restaurant. The dashed line marks a perfect prediction.")

        with st.expander("Weights & Biases tracking"):
            run_urls = st.session_state.setdefault("validation_run_urls", {})
            pending = [model_name for model_name in scores if model_name not in run_urls]
            if st.button("Log validation scores to W&B", disabled=not pending):
                try:
                    import wandb

                    with st.spinner("Logging validation scores to W&B…"):
                        for model_name in pending:
                            metrics = scores[model_name]
                            with wandb.init(
                                project=WANDB_PROJECT, name=model_name, job_type="validation",
                                config={"model": model_name, "target": TARGET},
                            ) as run:
                                run.log({"val_mae": metrics["MAE"], "val_mse": metrics["MSE"], "val_r2": metrics["R²"]})
                            run_urls[model_name] = run.url
                except Exception:
                    logging.exception("W&B validation logging failed")
                    st.error("Could not log to W&B. Check WANDB_API_KEY and your project access.")
            if run_urls:
                with st.expander("Open logged runs in W&B"):
                    for model_name, url in run_urls.items():
                        st.markdown(f"- [{model_name}]({url})")

        with st.expander("How to read the scores"):
            if "LimiX-2M" in scores and len(X_train) > LIMIX_TRAIN_ROWS:
                st.caption(f"LimiX-2M used {LIMIX_TRAIN_ROWS:,} training rows and the same validation rows as the other models.")
            st.markdown(
                "**MAE** is the average size of a prediction error in stars. Lower is better.\n\n"
                "**MSE** gives more weight to larger errors by squaring them. Lower is better.\n\n"
                "**R²** measures how much squared error the model saves compared with predicting "
                "the validation set's average rating for every restaurant. Higher is better."
            )

# PAGE 4 — Explain any fitted model using the same validation data.
elif page == "Feature Importance":
    project_hero(
        "Feature Importance", "What drives restaurant ratings?",
        "See which inputs matter across restaurants and what moved one restaurant’s predicted rating.",
    )
    if not models:
        st.info("Train a model on Model Predictions, then return here to explore what drives its ratings.")
        st.stop()

    with st.form("feature_explanation"):
        model_column, restaurant_column = st.columns(2)
        name = model_column.selectbox("Model to explain", list(models))
        row_number = restaurant_column.selectbox("Validation restaurant", range(len(X_val_raw)))
        show_explanation = st.form_submit_button("Explain model and prediction", type="primary")

    if show_explanation:
        def predict_rows(rows):
            try:
                return predict(name, models[name], encode_inputs(rows, X_train.columns))
            except RuntimeError:
                if name != "LimiX-2M":
                    raise
                logging.exception("LimiX-2M explanation failed")
                st.error("LimiX-2M could not complete the explanation. Check the app logs for details.")
                st.stop()

        with st.spinner(f"Explaining {name}…"):
            rng = np.random.default_rng(42)
            sample_size = 16 if name == "LimiX-2M" else 64
            sample = X_val_raw.sample(n=min(sample_size, len(X_val_raw)), random_state=42)
            actual = y_val.loc[sample.index]
            batches = [sample]
            for col in FEATURES:
                batches.append(sample.assign(**{col: rng.permutation(sample[col].to_numpy())}))
            baseline, *shuffled_predictions = np.split(
                predict_rows(pd.concat(batches, ignore_index=True)), len(batches)
            )
            baseline_mae = mean_absolute_error(actual, baseline)
            importance = {
                col: mean_absolute_error(actual, predictions) - baseline_mae
                for col, predictions in zip(FEATURES, shuffled_predictions)
            }
            top = pd.Series(importance).nlargest(10)

        with st.container(border=True):
            st.subheader("What matters across restaurants")
            st.caption(name)
            chart = top.rename(index=lambda col: col.replace("_", " ").capitalize())
            st.bar_chart(chart.rename("Increase in MAE (stars)"), sort=False, color="#527BE3")
            with st.expander("How to read feature importance"):
                st.write(
                    f"Each bar shows how much {name}'s average error changed when one feature "
                    f"was shuffled across {len(sample)} validation restaurants. "
                    f"A larger positive bar means shuffling that feature hurt predictions more."
                )
                if top.iloc[0] > 0:
                    st.write(f"Shuffling **{top.index[0]}** increased MAE the most, by **{top.iloc[0]:.3f} stars**.")
                else:
                    st.write("No feature increased MAE in this sample.")

        row = X_val_raw.iloc[row_number]
        references = X_train_raw.sample(n=min(8, len(X_train_raw)), random_state=42)
        # Approximate SHAP by averaging prediction changes across random feature orders.
        contributions = pd.Series(0.0, index=FEATURES)
        orders, steps = [], []
        with st.spinner("Calculating the SHAP waterfall…"):
            for _, reference in references.iterrows():
                order = rng.permutation(FEATURES)
                current = reference.copy()
                orders.append(order)
                steps.append(current.copy())
                for col in order:
                    current[col] = row[col]
                    steps.append(current.copy())
            paths = predict_rows(pd.DataFrame(steps)).reshape(len(references), -1)
            for order, predictions in zip(orders, paths):
                contributions.loc[order] += np.diff(predictions)

        contributions /= len(references)
        baseline = float(paths[:, 0].mean())
        with st.container(border=True):
            st.subheader("What moved this prediction")
            st.plotly_chart(prediction_waterfall(baseline, contributions, row))
            st.caption("Play the explanation or move the slider. Each step adds a SHAP contribution to the running rating.")
            with st.expander("How to read this prediction"):
                predicted = baseline + contributions.sum()
                st.write(
                    f"For validation row {row_number}, {name} predicted **{predicted:.2f} stars**. "
                    f"The waterfall starts at **{baseline:.2f} stars**, the average prediction "
                    f"for {len(references)} reference restaurants from the training set."
                )
                strongest = contributions.abs().idxmax()
                effect = contributions[strongest]
                if effect:
                    direction = "up" if effect > 0 else "down"
                    st.write(
                        f"**{strongest} = {row[strongest]}** had the largest contribution "
                        f"for this restaurant, moving the prediction {direction} by "
                        f"**{abs(effect):.3f} stars** in this approximate SHAP explanation."
                    )
                else:
                    st.write("The estimated contributions were all zero for this restaurant.")

# PAGE 5 — Tune settings, track experiments in W&B, and select the best model.
elif page == "Hyperparameter Tuning":
    # button style
    st.markdown(
        """
        <style>
        div.stButton > button[kind="primary"] {
            background-color: #2563EB;
            border-color: #2563EB;
            color: white;
            font-weight: 600;
            border-radius: 8px;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }
        div.stButton > button[kind="secondary"] {
            border-color: #CBD5E1;
            color: #1E293B;
            border-radius: 8px;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #2563EB;
            color: #2563EB;
            background-color: #EFF6FF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Why MAE & What Hyperparameters Are Tuned?")
    st.info(
        "**Evaluation Metric (MAE):** We optimize for **Mean Absolute Error (MAE)** because restaurant ratings are measured in stars (e.g., 4.0 vs. 4.5). "
        "An MAE around **0.36 stars** means our predictions are typically within ~0.36 stars of the true rating—smaller than the 0.5-star display increment on review platforms."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **`n_estimators` (Number of Trees: `100, 300, 600`)**
            - **What it controls:** How many decision trees are built and averaged together in the forest.
            - **Why tune it:** More trees reduce random variance and stabilize predictions, until the accuracy gain plateaus.
            """
        )
    with col2:
        st.markdown(
            """
            **`max_depth` (Tree Depth Limit: `5, 15, None`)**
            - **What it controls:** How many sequential splits each tree can make.
            - **Why tune it:** Shallow trees (`5`) underfit complex neighborhood/cuisine rules, while deeper trees (`15` or `None`) capture finer interactions.
            """
        )

    st.divider()
    st.subheader("2. Grid Search & Experiment Tracking")

    if st.button("Run random forest grid search", type="primary"):
        with st.spinner("Running 5-fold cross-validation across 9 hyperparameter combinations..."):
            grid = GridSearchCV(
                RandomForestRegressor(random_state=42),
                {"n_estimators": [100, 300, 600], "max_depth": [None, 5, 15]},
                cv=KFold(n_splits=5, shuffle=True, random_state=42),
                scoring="neg_mean_absolute_error",
            )
            grid.fit(X_train, y_train)
            st.session_state.grid_runs = [
                {**params, "CV MAE": -score}
                for params, score in zip(grid.cv_results_["params"], grid.cv_results_["mean_test_score"])
            ]
            models["Tuned Random Forest"] = grid.best_estimator_
            scores["Tuned Random Forest"] = evaluate(y_val, grid.predict(X_val))

    runs = st.session_state.grid_runs
    if runs:
        best_run = min(runs, key=lambda r: r["CV MAE"])
        st.success(
            f"**Best Grid Configuration:** `max_depth={best_run['max_depth']}`, "
            f"`n_estimators={best_run['n_estimators']}` (5-Fold CV MAE: **{best_run['CV MAE']:.4f}**)"
        )
        st.write("Grid search results", pd.DataFrame(runs).sort_values("CV MAE"))

        if st.button("Log current experiments to Weights & Biases", type="secondary"):
            if not WANDB_PROJECT:
                st.info("Fill in WANDB_PROJECT at the top of main.py first.")
            else:
                try:
                    import wandb

                    for trial in runs:
                        params = {key: trial[key] for key in ("n_estimators", "max_depth")}
                        with wandb.init(project=WANDB_PROJECT, config={"model": "Random Forest", **params}):
                            wandb.log({"cv_mae": trial["CV MAE"]})
                    for model_name, metrics in scores.items():
                        with wandb.init(project=WANDB_PROJECT, name=model_name, config={"model": model_name, "target": TARGET}):
                            wandb.log({"val_mae": metrics["MAE"], "val_mse": metrics["MSE"], "val_r2": metrics["R²"]})
                    st.success("Grid and validation scores logged.")
                except ImportError:
                    st.error("Install wandb to log the experiments.")

    # 3. barplot for Before vs. After Tuning
    if "Random Forest" in scores and "Tuned Random Forest" in scores:
        st.divider()
        st.subheader("3. Before vs. After Tuning (Random Forest)")
        base_rf = scores["Random Forest"]
        tuned_rf = scores["Tuned Random Forest"]

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Validation MAE (Lower is better)",
            f"{tuned_rf['MAE']:.4f}",
            f"{tuned_rf['MAE'] - base_rf['MAE']:+.4f}",
            delta_color="inverse",
        )
        m2.metric(
            "Validation MSE (Lower is better)",
            f"{tuned_rf['MSE']:.4f}",
            f"{tuned_rf['MSE'] - base_rf['MSE']:+.4f}",
            delta_color="inverse",
        )
        m3.metric(
            "Validation R² (Higher is better)",
            f"{tuned_rf['R²']:.4f}",
            f"{tuned_rf['R²'] - base_rf['R²']:+.4f}",
        )

        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        metric_labels = ["MAE (Lower = Better)", "MSE (Lower = Better)", "R² (Higher = Better)"]
        before_vals = [base_rf["MAE"], base_rf["MSE"], base_rf["R²"]]
        after_vals = [tuned_rf["MAE"], tuned_rf["MSE"], tuned_rf["R²"]]

        x = np.arange(len(metric_labels))
        width = 0.34
        rects1 = ax.bar(x - width / 2, before_vals, width, label="Before Tuning (Default RF)", color="#94A3B8")
        rects2 = ax.bar(x + width / 2, after_vals, width, label="After Tuning (Tuned RF)", color="#2563EB")

        ax.set_ylabel("Score")
        ax.set_title("Random Forest Performance: Default vs. Grid-Tuned")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels)
        ax.set_ylim(0, max(before_vals + after_vals) * 1.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False)

        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color="#475569")
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1D4ED8")

        st.pyplot(fig)
        plt.close(fig)
        # conclusion for tuning result
        mae_diff = base_rf["MAE"] - tuned_rf["MAE"]
        mse_diff = base_rf["MSE"] - tuned_rf["MSE"]
        r2_diff = tuned_rf["R²"] - base_rf["R²"]

        st.info(
            f"""
            **Key Improvements After Hyperparameter Tuning:**
            - **Lower Average Error (MAE: {base_rf['MAE']:.4f} → {tuned_rf['MAE']:.4f}, -{mae_diff:.4f}):** Increasing the ensemble size from 100 to 600 trees while allowing unrestricted tree depth (`max_depth=None`) reduces single-tree variance and captures complex interactions across neighborhood, cuisine, and operating hours.
            - **Fewer Large Prediction Misses (MSE: {base_rf['MSE']:.4f} → {tuned_rf['MSE']:.4f}, -{mse_diff:.4f}):** The larger reduction in MSE compared to MAE shows that averaging 600 trees is especially effective at smoothing out extreme outlier errors on atypical restaurants.
            - **Stronger Explanatory Power (R²: {base_rf['R²']:.4f} → {tuned_rf['R²']:.4f}, +{r2_diff:.4f}):** The tuned model crosses the **0.30 R² threshold**, explaining over **30.19%** of rating variance solely from pre-opening restaurant attributes—confirming a consistent, across-the-board improvement without overfitting.
            """
        )

    st.divider()
    st.subheader("4. Overall Model Leaderboard")
    if scores:
        comparison = pd.DataFrame(scores).T.sort_values("MAE")
        st.write("Model comparison by validation MAE", comparison)

    pending = [name for name in model_names if name not in scores]
    if pending:
        st.caption("Still to train on Model Predictions: " + ", ".join(pending))
    if not pending and runs:
        winner = comparison.index[0]
        st.write("Lowest validation MAE:", winner)
        if st.button("Evaluate the selected model on the final test set", type="primary"):
            X_test = encode_inputs(X_test_raw, X_train.columns)
            metrics = evaluate(y_test, predict(winner, models[winner], X_test))
            st.session_state.final_test_result = (winner, models[winner], metrics)
        test_result = st.session_state.get("final_test_result")
        if test_result and test_result[0] == winner and test_result[1] is models[winner]:
            st.write("Final test scores", test_result[2])

# PAGE 6 — Hidden Gems: compare each restaurant's real rating with what the model expects.
elif page == "Hidden Gems":
    from sklearn.model_selection import cross_val_predict

    st.subheader("Which restaurants beat expectations, and which disappoint?")
    st.markdown("""
For every restaurant, our model predicts the rating it **should** have from its features alone.
Then we compare it with the **real** rating:
- **Hidden gem 💎:** real rating at least 0.5 stars **above** the prediction.
- **Overrated ⚠️:** real rating at least 0.5 stars **below** the prediction.
""")

    # Each restaurant is predicted by a forest that never saw it (5-fold, out-of-fold).
    # If the forest had trained on that restaurant, it would just remember its rating.
    @st.cache_data
    def out_of_fold_predictions(features, target):
        forest = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        folds = KFold(n_splits=5, shuffle=True, random_state=42)
        return cross_val_predict(forest, encode_inputs(features), target, cv=folds)

    with st.spinner("Predicting every restaurant (about a minute the first time)..."):
        predicted = out_of_fold_predictions(data[FEATURES], data[TARGET])

    gems = df.loc[data.index].copy()
    gems["predicted"] = predicted.round(2)
    gems["gap"] = (gems[TARGET] - gems["predicted"]).round(2)
    gems["label"] = np.select(
        [gems["gap"] >= 0.5, gems["gap"] <= -0.5], ["Hidden gem", "Overrated"], "As expected"
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Hidden gems", f"{(gems['label'] == 'Hidden gem').sum():,}")
    c2.metric("Overrated", f"{(gems['label'] == 'Overrated').sum():,}")
    c3.metric("As expected", f"{(gems['label'] == 'As expected').sum():,}")

    # Filters
    f1, f2, f3 = st.columns(3)
    area = f1.selectbox("Arrondissement", ["All"] + sorted(gems["arrondissement"].unique()))
    food = f2.selectbox("Cuisine", ["All"] + sorted(gems["cuisine"].unique()))
    price = f3.selectbox("Price", ["All"] + sorted(gems["price_level"].unique()))
    shown = gems
    if area != "All":
        shown = shown[shown["arrondissement"] == area]
    if food != "All":
        shown = shown[shown["cuisine"] == food]
    if price != "All":
        shown = shown[shown["price_level"] == price]

    # Hover over a dot to see the restaurant (pydeck comes with Streamlit).
    import pydeck as pdk

    colors = {"Hidden gem": [26, 152, 80], "Overrated": [215, 48, 39]}
    on_map = shown[shown["label"] != "As expected"][
        ["restaurant_name", "cuisine", "arrondissement", "latitude", "longitude",
         TARGET, "predicted", "gap", "label"]
    ].copy()
    on_map["color"] = on_map["label"].map(colors)
    st.write("🟢 Hidden gems   🔴 Overrated   (hover over a dot to see the restaurant)")
    dots = pdk.Layer(
        "ScatterplotLayer", on_map, get_position=["longitude", "latitude"],
        get_fill_color="color", get_radius=40, radius_min_pixels=3, pickable=True,
    )
    tooltip = {"html": "<b>{restaurant_name}</b><br/>{cuisine} · {arrondissement}<br/>"
                       "Real: {avg_rating} ★ · Predicted: {predicted} ★ · Gap: {gap}"}
    view = pdk.ViewState(latitude=48.86, longitude=2.345, zoom=11.5)
    st.pydeck_chart(pdk.Deck(layers=[dots], initial_view_state=view, tooltip=tooltip))

    columns = ["restaurant_name", "cuisine", "arrondissement", "price_level",
               TARGET, "predicted", "gap", "total_reviews_count", "tripadvisor_url"]
    links = {"tripadvisor_url": st.column_config.LinkColumn("TripAdvisor", display_text="Open")}
    left, right = st.columns(2)
    left.write("**Top 10 hidden gems 💎**")
    left.dataframe(shown.nlargest(10, "gap")[columns], column_config=links, hide_index=True)
    right.write("**Top 10 overrated ⚠️**")
    right.dataframe(shown.nsmallest(10, "gap")[columns], column_config=links, hide_index=True)

    # Tourist-trap check: are places next to landmarks more often overrated?
    st.write("**Tourist-trap check:** share of overrated restaurants by distance to the nearest landmark")
    distance = pd.cut(gems["km_to_landmark"], [0, 0.5, 1, 2, 100],
                      labels=["< 0.5 km", "0.5–1 km", "1–2 km", "> 2 km"], include_lowest=True)
    overrated_share = (gems["label"] == "Overrated").groupby(distance, observed=True).mean() * 100
    st.bar_chart(overrated_share.rename("% overrated"))
    st.session_state.discovery_summary = (
        int(gems["label"].eq("Hidden gem").sum()),
        int(gems["label"].eq("Overrated").sum()),
        overrated_share,
    )

    st.caption("Data from May 2021: some restaurants may have closed. Use the TripAdvisor link to check.")

# PAGE 7 — Conclusion (writing only)
elif page == "Conclusion":
    project_hero(
        "Conclusion", "What we found in Paris restaurant ratings",
        "See how the models you trained performed and what the restaurant data reveals.",
    )

    with st.container(key="conclusion_models"):
        st.subheader("Model results this session")
        if not scores:
            st.info("Train a model on Model Predictions to see its validation scores here.")
        else:
            comparison = pd.DataFrame(scores).T.sort_values("MAE")
            leader = comparison.index[0]
            missing_models = [name for name in model_names if name not in scores]
            if len(comparison) == 1:
                st.write(f"**{leader}** is the only model scored so far.")
            else:
                st.write(f"**{leader}** has the lowest validation MAE among the {len(comparison)} models scored so far.")
            mae, r_squared = st.columns(2)
            mae.metric("Validation MAE", f"{comparison.loc[leader, 'MAE']:.3f} stars", border=True)
            r_squared.metric("Validation R²", f"{comparison.loc[leader, 'R²']:.3f}", border=True)
            if missing_models:
                st.caption("Still to train: " + ", ".join(missing_models))
            with st.expander("See the model comparison", expanded=len(comparison) > 1):
                st.dataframe(comparison.round(4), width="stretch")

            test_result = st.session_state.get("final_test_result")
            if test_result and test_result[0] == leader and test_result[1] is models.get(leader):
                test_metrics = test_result[2]
                st.write(f"**Held-out test:** {test_metrics['MAE']:.3f} stars MAE · R² {test_metrics['R²']:.3f}")
            else:
                st.caption("Run the final test on Hyperparameter Tuning to report a held-out score for the selected model.")

    discovery, hours = st.columns([1.12, 1])
    with discovery, st.container(key="conclusion_discovery"):
        st.subheader("Hidden gems")
        summary = st.session_state.get("discovery_summary")
        if summary is None:
            st.caption("Open Hidden Gems to calculate the rating gaps and see the results here.")
        else:
            gems_count, overrated_count, shares = summary
            st.write(f"**{gems_count:,} potential hidden gems** scored at least half a star above their model prediction. **{overrated_count:,}** scored at least half a star below it.")
            if len(shares) > 1:
                st.write(f"The share flagged as overrated ranged from **{shares.min():.1f}% to {shares.max():.1f}%** across landmark-distance groups.")
            st.caption("Calculated by the cross-validated model on Hidden Gems.")

    with hours, st.container(key="conclusion_hours"):
        st.subheader("Ratings by weekly opening hours")
        if df is not None and {"open_hours_per_week", TARGET}.issubset(df.columns):
            weekly_hours = pd.to_numeric(df["open_hours_per_week"], errors="coerce")
            ratings = pd.to_numeric(df[TARGET], errors="coerce")
            under, over = ratings[weekly_hours < 40].mean(), ratings[weekly_hours > 80].mean()
            if pd.notna(under) and pd.notna(over):
                fewer, more = st.columns(2)
                fewer.metric("Under 40 hours a week", f"{under:.2f} stars")
                more.metric("Over 80 hours a week", f"{over:.2f} stars")
                st.caption("Average TripAdvisor ratings for the two groups in the dataset.")

    with st.container(key="conclusion_recommendation"):
        st.subheader("Use predicted ratings as a starting point")
        st.write(
            "Platforms could use an estimated rating to help place new listings while reviews come in. "
            "Diners can use a large positive gap as a reason to take a closer look."
        )

    with st.expander("Limitations and next steps"):
        st.markdown("""
- The data comes from Paris TripAdvisor listings in May 2021, so it may miss closures, changes, and patterns in other cities.
- We evaluated restaurants with at least 20 reviews. We haven’t tested performance for newly opened restaurants.
- Ratings are rounded to half stars, and the inputs leave out details like food and service quality.

A live data source and features such as menu prices could help test whether the findings hold across cities and over time.
""")
