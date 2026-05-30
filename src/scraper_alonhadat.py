"""
Thu thập dữ liệu mua bán nhà đất từ alonhadat.com.vn
Đầu ra: data/raw/alonhadat_ads.jsonl  và  data/raw/alonhadat_ads.csv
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

BASE_URL = "https://alonhadat.com.vn"

# URL phân trang: trang 1 = /nha-dat/can-ban.html, trang N = /nha-dat/can-ban/trang-N.html
PAGE_URL_TPL = "/nha-dat/can-ban/trang-{page}.html"
PAGE_URL_1 = "/nha-dat/can-ban.html"

MAJOR_CITIES = {"ho chi minh", "ha noi", "da nang", "hai phong", "can tho"}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://alonhadat.com.vn/",
}

CSV_FIELDS = [
    "id", "title", "price_vnd", "price_text",
    "area_m2", "floors", "bedrooms", "street_width",
    "direction", "street", "district", "city",
    "date", "url", "source",
]


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _normalize_city(text: str) -> str:
    """Bỏ dấu và chuyển thường để so sánh tên thành phố."""
    from unidecode import unidecode
    return unidecode((text or "").strip().lower())


def _is_major_city(city_text: str) -> bool:
    city = _normalize_city(city_text)
    return any(c in city for c in MAJOR_CITIES)


def _text(tag, default: str = "") -> str:
    return tag.get_text(strip=True) if tag else default


def _parse_number(raw: str) -> Optional[float]:
    m = re.search(r"[\d,\.]+", raw or "")
    if not m:
        return None
    try:
        return float(m.group().replace(",", "."))
    except ValueError:
        return None


def _extract_id_from_url(url: str) -> Optional[str]:
    m = re.search(r"-(\d{6,})\.html", url)
    return m.group(1) if m else None


# ──────────────────────────────────────────────
# Parsing một tin đăng
# ──────────────────────────────────────────────

def parse_listing(article) -> Optional[Dict]:
    """Trích xuất thông tin từ thẻ <article class='property-item'>."""

    # URL & tiêu đề
    link_tag = article.find("a", class_="link")
    if not link_tag:
        return None
    rel_url = link_tag.get("href", "")
    url = BASE_URL + rel_url if rel_url.startswith("/") else rel_url
    title = _text(link_tag.find("h3", class_="property-title"))

    # Ngày đăng
    time_tag = article.find("time", class_="created-date")
    date = time_tag.get("datetime", _text(time_tag)) if time_tag else ""

    # Giá
    price_tag = article.find("span", itemprop="price")
    price_vnd = price_tag.get("content", "").strip() if price_tag else ""
    price_text = _text(price_tag)

    # Diện tích
    area_tag = article.find("span", class_="area")
    area_val = _text(area_tag.find(itemprop="value")) if area_tag else ""
    area_m2 = _parse_number(area_val)

    # Số tầng (lấy số đầu tiên trong chuỗi vd "2 tầng")
    floors_tag = article.find("span", class_="floors")
    floors = _parse_number(_text(floors_tag))

    # Số phòng ngủ
    bedroom_tag = article.find("span", class_="bedroom")
    bedrooms = _parse_number(_text(bedroom_tag.find(itemprop="value")) if bedroom_tag else "")

    # Chiều rộng đường/mặt tiền
    sw_tag = article.find("span", class_="street-width")
    street_width = _parse_number(_text(sw_tag))

    # Hướng
    dir_tag = article.find("span", class_="direction")
    direction = ""
    if dir_tag:
        sp = dir_tag.find("span")
        direction = _text(sp) if sp else _text(dir_tag).replace("Hướng:", "").strip()

    # Địa chỉ
    addr = article.find("p", class_="new-address") or article.find("p", class_="old-address")
    street = _text(addr.find(itemprop="streetAddress")) if addr else ""
    district = _text(addr.find(itemprop="addressLocality")) if addr else ""
    city_raw = _text(addr.find(itemprop="addressRegion")) if addr else ""

    if not _is_major_city(city_raw):
        return None

    listing_id = _extract_id_from_url(rel_url)

    return {
        "id": listing_id,
        "title": title,
        "price_vnd": price_vnd,
        "price_text": price_text,
        "area_m2": area_m2,
        "floors": floors,
        "bedrooms": bedrooms,
        "street_width": street_width,
        "direction": direction,
        "street": street,
        "district": district,
        "city": city_raw,
        "date": date,
        "url": url,
        "source": "alonhadat",
    }


# ──────────────────────────────────────────────
# Lấy một trang
# ──────────────────────────────────────────────

def fetch_page(session: requests.Session, page: int, timeout: int, retries: int) -> List[Dict]:
    path = PAGE_URL_1 if page == 1 else PAGE_URL_TPL.format(page=page)
    url = BASE_URL + path
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "lxml")
            articles = soup.find_all("article", class_="property-item")
            result = []
            for art in articles:
                item = parse_listing(art)
                if item:
                    result.append(item)
            return result
        except requests.RequestException as exc:
            if attempt == retries:
                logging.warning("alonhadat page %s failed: %s", page, exc)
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

def collect(max_pages: int = 20,
            jsonl_out: str = "data/raw/alonhadat_ads.jsonl",
            timeout: int = 20,
            retries: int = 3,
            delay: float = 1.5) -> Dict[str, int]:

    Path(jsonl_out).parent.mkdir(parents=True, exist_ok=True)
    known_ids = load_known_ids(jsonl_out)
    total_seen = total_new = 0

    with requests.Session() as session:
        session.headers.update(HEADERS)

        with open(jsonl_out, "a", encoding="utf-8") as jf:
            for page in range(1, max_pages + 1):
                ads = fetch_page(session, page, timeout, retries)
                if not ads:
                    logging.info("alonhadat: no listings on page %s, stopping", page)
                    break

                for ad in ads:
                    total_seen += 1
                    if not ad.get("id") or ad["id"] in known_ids:
                        continue
                    known_ids.add(ad["id"])
                    total_new += 1
                    jf.write(json.dumps(ad, ensure_ascii=False) + "\n")

                logging.info("alonhadat: page %s/%s | total_new=%s",
                             page, max_pages, total_new)
                time.sleep(delay)

    return {"seen": total_seen, "new_saved": total_new}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler("logs/alonhadat.log", encoding="utf-8")],
    )
    parser = argparse.ArgumentParser(description="Scrape alonhadat.com.vn")
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--jsonl-out", default="data/raw/alonhadat_ads.jsonl")
    parser.add_argument("--delay", type=float, default=1.5, help="Giây chờ giữa các request")
    args = parser.parse_args()

    Path("logs").mkdir(parents=True, exist_ok=True)
    result = collect(
        max_pages=args.max_pages,
        jsonl_out=args.jsonl_out,
        delay=args.delay,
    )
    logging.info("alonhadat done | seen=%s | new_saved=%s", result["seen"], result["new_saved"])


if __name__ == "__main__":
    main()
