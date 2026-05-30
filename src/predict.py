import argparse
import json

import joblib
import numpy as np
import pandas as pd


def load_settings(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict house price")
    parser.add_argument("--config", default="config/settings.json", help="Path to config JSON")
    parser.add_argument("--size", type=float, required=True, help="House area in m2")
    parser.add_argument("--rooms", type=float, default=3, help="Number of rooms")
    parser.add_argument("--toilets", type=float, default=2, help="Number of toilets")
    parser.add_argument("--floors", type=float, default=2, help="Number of floors")
    parser.add_argument("--house-type", type=float, default=3, help="House type code")
    parser.add_argument("--latitude", type=float, required=True, help="Latitude")
    parser.add_argument("--longitude", type=float, required=True, help="Longitude")
    parser.add_argument("--region", required=True, help="Region name")
    parser.add_argument("--area", required=True, help="Area/district name")
    parser.add_argument("--category", default="Nha o", help="Category name")
    args = parser.parse_args()

    cfg = load_settings(args.config)
    model = joblib.load(cfg["model_output"])

    sample = pd.DataFrame(
        [
            {
                "size": args.size,
                "rooms": args.rooms,
                "toilets": args.toilets,
                "floors": args.floors,
                "house_type": args.house_type,
                "latitude": args.latitude,
                "longitude": args.longitude,
                "region_name": args.region,
                "area_name": args.area,
                "category_name": args.category,
            }
        ]
    )

    pred_log = model.predict(sample)[0]
    pred_price = float(np.expm1(pred_log))
    print(f"Predicted price: {pred_price:,.0f} VND")


if __name__ == "__main__":
    main()
