"""
Thu thập dữ liệu mua bán nhà đất từ mogi.vn
Đầu ra: data/raw/mogi_ads.jsonl  và  data/raw/mogi_ads.csv

Hỗ trợ 5 thành phố lớn:
  tp-ho-chi-minh | ha-noi | da-nang | hai-phong | can-tho
"""
import argparse
import csv
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://mogi.vn"

CITY_SLUGS = {
    "tp-ho-chi-minh": "TP. Hồ Chí Minh",
    "ha-noi": "Hà Nội",
    "da-nang": "Đà Nẵng",
    "hai-phong": "Hải Phòng",
    "can-tho": "Cần Thơ",
}

# URL pattern: /tp-ho-chi-minh/mua-ban-nha-dat?page=N
PAGE_URL_TPL = "/{city}/mua-ban-nha-dat?page={page}"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://mogi.vn/",
}

CSV_FIELDS = [
    "id", "title", "price_text",
    "area_m2", "bedrooms", "bathrooms",
    "address", "city",
    "date", "url", "source",
]


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _text(tag, default: str = "") -> str:
    return tag.get_text(strip=True) if tag else default


def _parse_number(raw: str) -> Optional[float]:
    """Trích xuất số đầu tiên trong chuỗi."""
    m = re.search(r"[\d]+(?:[,\.][\d]+)?", (raw or "").replace("\xa0", ""))
    if not m:
        return None
    try:
        return float(m.group().replace(",", "."))
    except ValueError:
        return None


def _parse_price_text(raw: str) -> str:
    """Chuẩn hóa chuỗi giá về dạng readable, giữ nguyên nếu đã gọn."""
    return (raw or "").strip()


# ──────────────────────────────────────────────
# Parsing một tin đăng (thẻ <li> chứa prop-info)
# ──────────────────────────────────────────────

def parse_listing(li_tag, city_name: str) -> Optional[Dict]:

    info = li_tag.find("div", class_="prop-info")
    if not info:
        return None

    # URL & tiêu đề
    link_tag = info.find("a", class_="link-overlay")
    if not link_tag:
        return None
    url = link_tag.get("href", "")
    if url and not url.startswith("http"):
        url = BASE_URL + url
    title = _text(link_tag.find("h2", class_="prop-title"))

    # ID từ div.prop-favorite
    fav_div = li_tag.find("div", class_="prop-favorite")
    listing_id = fav_div.get("id", "") if fav_div else ""

    # Nếu không có ID từ prop-favorite, lấy từ URL
    if not listing_id:
        m = re.search(r"-id(\d+)$", url.rstrip("/"))
        if m:
            listing_id = m.group(1)

    # Địa chỉ
    address = _text(info.find("div", class_="prop-addr"))

    # Thuộc tính: [area, bedrooms, bathrooms]
    attrs = info.find("ul", class_="prop-attr")
    area_m2 = None
    bedrooms = None
    bathrooms = None
    if attrs:
        lis = attrs.find_all("li")
        if len(lis) >= 1:
            area_m2 = _parse_number(_text(lis[0]))
        if len(lis) >= 2:
            bedrooms = _parse_number(_text(lis[1]))   # vd "3 PN"
        if len(lis) >= 3:
            bathrooms = _parse_number(_text(lis[2]))  # vd "2 WC"

    # Giá
    price_tag = info.find("div", class_="price")
    price_text = _parse_price_text(_text(price_tag))

    # Ngày đăng
    extra = li_tag.find("div", class_="prop-extra")
    date = _text(extra.find("div", class_="prop-created")) if extra else ""

    return {
        "id": listing_id,
        "title": title,
        "price_text": price_text,
        "area_m2": area_m2,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "address": address,
        "city": city_name,
        "date": date,
        "url": url,
        "source": "mogi",
    }


# ──────────────────────────────────────────────
# Lấy một trang
# ──────────────────────────────────────────────

def fetch_page(session: requests.Session,
               city_slug: str,
               page: int,
               city_name: str,
               timeout: int,
               retries: int) -> List[Dict]:
    path = PAGE_URL_TPL.format(city=city_slug, page=page)
    url = BASE_URL + path
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            # Listings nằm trong <ul> chứa các <li> có div.prop-info
            items = soup.find_all("li")
            result = []
            for li in items:
                if li.find("div", class_="prop-info"):
                    item = parse_listing(li, city_name)
                    if item:
                        result.append(item)
            return result
        except requests.RequestException as exc:
            if attempt == retries:
                logging.warning("mogi %s page %s failed: %s", city_slug, page, exc)
                return []
            time.sleep(2 * attempt)
    return []


# ──────────────────────────────────────────────
# Load IDs đã biết — chống trùng
# ──────────────────────────────────────────────

def load_known_ids(jsonl_path: str) -> Set[str]:
    ids: Set[str] = set()
    p = Path(jsonl_path)
    if not p.exists():
        return ids
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("id"):
                    ids.add(str(obj["id"]))
            except json.JSONDecodeError:
                continue
    return ids


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def collect(max_pages_per_city: int = 10,
            jsonl_out: str = "data/raw/mogi_ads.jsonl",
            timeout: int = 20,
            retries: int = 3,
            delay: float = 1.5) -> Dict[str, int]:

    Path(jsonl_out).parent.mkdir(parents=True, exist_ok=True)
    known_ids = load_known_ids(jsonl_out)
    total_seen = total_new = 0

    with requests.Session() as session:
        session.headers.update(HEADERS)

        with open(jsonl_out, "a", encoding="utf-8") as jf:
            for city_slug, city_name in CITY_SLUGS.items():
                logging.info("mogi: collecting city=%s", city_name)
                for page in range(1, max_pages_per_city + 1):
                    ads = fetch_page(session, city_slug, page, city_name, timeout, retries)
                    if not ads:
                        logging.info("mogi: %s page %s empty, skip to next city", city_name, page)
                        break

                    for ad in ads:
                        total_seen += 1
                        if not ad.get("id") or ad["id"] in known_ids:
                            continue
                        known_ids.add(ad["id"])
                        total_new += 1
                        jf.write(json.dumps(ad, ensure_ascii=False) + "\n")

                    logging.info("mogi: %s page %s/%s | new total=%s",
                                 city_name, page, max_pages_per_city, total_new)
                    time.sleep(delay)

    return {"seen": total_seen, "new_saved": total_new}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler("logs/mogi.log", encoding="utf-8")],
    )
    parser = argparse.ArgumentParser(description="Scrape mogi.vn")
    parser.add_argument("--max-pages", type=int, default=10,
                        help="Số trang tối đa mỗi thành phố")
    parser.add_argument("--jsonl-out", default="data/raw/mogi_ads.jsonl")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="Giây chờ giữa các request")
    args = parser.parse_args()

    Path("logs").mkdir(parents=True, exist_ok=True)
    result = collect(
        max_pages_per_city=args.max_pages,
        jsonl_out=args.jsonl_out,
        delay=args.delay,
    )
    logging.info("mogi done | seen=%s | new_saved=%s", result["seen"], result["new_saved"])


if __name__ == "__main__":
    main()
