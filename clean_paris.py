"""Turn Kaggle's TripAdvisor European restaurants CSV into paris_restaurants.csv for main.py.

Dataset: https://www.kaggle.com/datasets/stefanoleone992/tripadvisor-european-restaurants
(scraped May 2021, CC0 public domain)

Usage:
    python clean_paris.py tripadvisor_european_restaurants.csv

What it does:
- Keeps restaurants in Paris with a rating and at least 20 reviews (about 10,000 rows,
  small enough for TabPFN and with ratings that are not just noise).
- Builds flat feature columns; missing values become "Unknown" so main.py keeps the row.
- Leaves out every column that is computed from reviews (awards, popularity rank,
  food/service/value scores, review counts per star): using them would leak the answer.
- Adds km_to_landmark: distance to the nearest major tourist sight (tourist-trap angle).

Only the Python standard library is used.
"""

import argparse
import csv
import math
import re
from collections import Counter

MIN_REVIEWS = 20
TOP_CUISINES = 15

# Generic labels that say little about the food itself.
NOT_CUISINE = {"European", "International", "Contemporary", "Healthy", "Fusion"}

LANDMARKS = {
    "Eiffel Tower": (48.8584, 2.2945),
    "Louvre": (48.8606, 2.3376),
    "Notre-Dame": (48.8530, 2.3499),
    "Sacre-Coeur": (48.8867, 2.3431),
    "Arc de Triomphe": (48.8738, 2.2950),
}

FEATURE_COLUMNS = [
    "price_level", "cuisine", "num_cuisines", "arrondissement", "latitude", "longitude",
    "km_to_landmark", "claimed", "vegetarian_friendly", "vegan_options", "gluten_free",
    "serves_breakfast", "serves_brunch", "late_night", "serves_drinks",
    "reservations", "table_service", "outdoor_seating", "takeout", "delivery",
    "serves_alcohol", "wheelchair_accessible", "free_wifi",
    "hours_listed", "open_days_per_week", "open_hours_per_week",
]
INFO_COLUMNS = ["restaurant_name", "address", "total_reviews_count", "nearest_landmark", "tripadvisor_url"]
TARGET = "avg_rating"


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def km_between(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (haversine)."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def split_list(text):
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def flag(items, *names):
    """Yes if any name is listed, No if the list exists but lacks it, Unknown if the list is empty."""
    if not items:
        return "Unknown"
    return "Yes" if any(n in items for n in names) else "No"


def yn(value):
    return {"Y": "Yes", "N": "No"}.get(value, "Unknown")


def arrondissement(address):
    m = re.search(r"\b75(0(?:0[1-9]|1\d|20)|116)\b", address or "")
    if not m:
        return "Unknown"
    code = m.group(1)
    return "Paris 16" if code == "116" else f"Paris {int(code)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tripadvisor_csv")
    parser.add_argument("--min-reviews", type=int, default=MIN_REVIEWS)
    parser.add_argument("--out", default="paris_restaurants.csv")
    args = parser.parse_args()

    csv.field_size_limit(10**9)
    rows = []
    with open(args.tripadvisor_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["city"] != "Paris" or not r["avg_rating"]:
                continue
            if (to_float(r["total_reviews_count"]) or 0) < args.min_reviews:
                continue
            lat, lon = to_float(r["latitude"]), to_float(r["longitude"])
            # Drop missing or wrong coordinates (some rows point hundreds of km away).
            if lat is None or lon is None or not (48.80 <= lat <= 48.92 and 2.22 <= lon <= 2.48):
                continue
            rows.append(r)
    print(f"Paris restaurants with a rating and >= {args.min_reviews} reviews: {len(rows)}")

    cuisine_counts = Counter(c for r in rows for c in split_list(r["cuisines"]) if c not in NOT_CUISINE)
    top_cuisines = [c for c, _ in cuisine_counts.most_common(TOP_CUISINES)]

    days = sorted(v for r in rows if (v := to_float(r["open_days_per_week"])) is not None)
    hours = sorted(v for r in rows if (v := to_float(r["open_hours_per_week"])) is not None)
    median_days = days[len(days) // 2]
    median_hours = hours[len(hours) // 2]

    out = []
    for r in rows:
        lat, lon = float(r["latitude"]), float(r["longitude"])
        dists = {name: km_between(lat, lon, *pos) for name, pos in LANDMARKS.items()}
        nearest = min(dists, key=dists.get)
        cuisines = split_list(r["cuisines"])
        meals = split_list(r["meals"])
        feats = split_list(r["features"])
        d, h = to_float(r["open_days_per_week"]), to_float(r["open_hours_per_week"])
        out.append({
            "restaurant_name": r["restaurant_name"],
            "address": r["address"],
            "total_reviews_count": int(float(r["total_reviews_count"])),
            "nearest_landmark": nearest,
            "tripadvisor_url": f"https://www.tripadvisor.com/Restaurant_Review-{r['restaurant_link']}",
            "price_level": r["price_level"] or "Unknown",
            "cuisine": next((c for c in cuisines if c in top_cuisines), "Other" if cuisines else "Unknown"),
            "num_cuisines": len(cuisines),
            "arrondissement": arrondissement(r["address"]),
            "latitude": lat,
            "longitude": lon,
            "km_to_landmark": round(dists[nearest], 2),
            "claimed": {"Claimed": "Yes", "Unclaimed": "No"}.get(r["claimed"], "Unknown"),
            "vegetarian_friendly": yn(r["vegetarian_friendly"]),
            "vegan_options": yn(r["vegan_options"]),
            "gluten_free": yn(r["gluten_free"]),
            "serves_breakfast": flag(meals, "Breakfast"),
            "serves_brunch": flag(meals, "Brunch"),
            "late_night": flag(meals, "After-hours"),
            "serves_drinks": flag(meals, "Drinks"),
            "reservations": flag(feats, "Reservations"),
            "table_service": flag(feats, "Table Service"),
            "outdoor_seating": flag(feats, "Outdoor Seating"),
            "takeout": flag(feats, "Takeout"),
            "delivery": flag(feats, "Delivery"),
            "serves_alcohol": flag(feats, "Serves Alcohol", "Full Bar", "Wine and Beer"),
            "wheelchair_accessible": flag(feats, "Wheelchair Accessible"),
            "free_wifi": flag(feats, "Free Wifi"),
            # Hours are missing for many places: fill the median and keep a flag so the model knows.
            "hours_listed": "Yes" if h is not None else "No",
            "open_days_per_week": d if d is not None else median_days,
            "open_hours_per_week": h if h is not None else median_hours,
            TARGET: float(r["avg_rating"]),
        })

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INFO_COLUMNS + FEATURE_COLUMNS + [TARGET])
        writer.writeheader()
        writer.writerows(out)
    print(f"Wrote {len(out)} rows to {args.out}")
    print("Top cuisines:", ", ".join(top_cuisines))
    print("\nPaste into main.py:")
    print(f'CSV_FILE = "{args.out}"')
    print(f'TARGET = "{TARGET}"')
    print(f"FEATURES = {FEATURE_COLUMNS}")
    print('TARGET_UNIT = "stars"')


if __name__ == "__main__":
    main()
