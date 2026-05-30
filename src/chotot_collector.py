import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set

import requests
from unidecode import unidecode


def load_settings(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_parent_dir(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


def normalize_text(value: str) -> str:
    return unidecode((value or "").strip().lower())


def load_existing_ids(raw_output: str) -> Set[int]:
    ids: Set[int] = set()
    raw_path = Path(raw_output)
    if not raw_path.exists():
        return ids

    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ad_id = obj.get("ad_id")
            if isinstance(ad_id, int):
                ids.add(ad_id)
    return ids


def fetch_page(session: requests.Session, endpoint: str, params: Dict, timeout: int, retries: int, backoff: float) -> Dict:
    for attempt in range(1, retries + 1):
        try:
            response = session.get(endpoint, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt == retries:
                raise
            logging.warning("Request failed (attempt %s/%s): %s", attempt, retries, exc)
            time.sleep(backoff * attempt)
    return {}


def extract_ads(payload: Dict) -> List[Dict]:
    ads = payload.get("ads", [])
    if not isinstance(ads, list):
        return []
    return [ad for ad in ads if isinstance(ad, dict)]


def is_target_city(ad: Dict, target_cities: Iterable[str]) -> bool:
    city = normalize_text(ad.get("region_name", ""))
    return any(target in city for target in target_cities)


def collect_once(config_path: str = "config/settings.json") -> Dict[str, int]:
    settings = load_settings(config_path)
    query_cfg = settings["query"]
    endpoint = settings["endpoint"]
    target_cities = [normalize_text(x) for x in settings["major_cities"]]
    limit = int(query_cfg["limit"])
    max_pages = int(query_cfg["max_pages"])

    timeout = int(settings["request_timeout_seconds"])
    retries = int(settings["max_retries"])
    backoff = float(settings["backoff_seconds"])
    raw_output = settings["raw_output"]

    ensure_parent_dir(raw_output)
    known_ids = load_existing_ids(raw_output)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    total_seen = 0
    total_new = 0
    total_city_matched = 0

    with requests.Session() as session:
        session.headers.update(headers)

        with open(raw_output, "a", encoding="utf-8") as writer:
            for page_idx in range(max_pages):
                offset = page_idx * limit
                params = {
                    "cg": query_cfg["cg"],
                    "st": query_cfg["st"],
                    "limit": str(limit),
                    "o": str(offset),
                }
                payload = fetch_page(session, endpoint, params, timeout, retries, backoff)
                ads = extract_ads(payload)
                if not ads:
                    break

                for ad in ads:
                    total_seen += 1
                    if not is_target_city(ad, target_cities):
                        continue
                    total_city_matched += 1

                    ad_id = ad.get("ad_id")
                    if not isinstance(ad_id, int) or ad_id in known_ids:
                        continue

                    known_ids.add(ad_id)
                    line = json.dumps(ad, ensure_ascii=False)
                    line = line.replace("\u2028", " ").replace("\u2029", " ")
                    writer.write(line + "\n")
                    total_new += 1

    return {
        "seen": total_seen,
        "city_matched": total_city_matched,
        "new_saved": total_new,
    }


def build_logger() -> None:
    Path("logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/collector.log", encoding="utf-8"),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect housing data from Chotot")
    parser.add_argument("--config", default="config/settings.json", help="Path to config JSON")
    args = parser.parse_args()

    build_logger()
    result = collect_once(args.config)
    logging.info(
        "Collection done | seen=%s | city_matched=%s | new_saved=%s",
        result["seen"],
        result["city_matched"],
        result["new_saved"],
    )


if __name__ == "__main__":
    main()
