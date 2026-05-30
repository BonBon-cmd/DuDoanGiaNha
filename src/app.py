import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DISTRICT_COORDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "TP Hồ Chí Minh": {
        "Quận 1": (10.7756, 106.7004),
        "Quận 2": (10.7872, 106.7496),
        "Quận 3": (10.7831, 106.6802),
        "Quận 4": (10.7584, 106.7011),
        "Quận 7": (10.7587, 106.7300),
    },
    "Hà Nội": {
        "Hoàn Kiếm": (21.0285, 105.8542),
        "Ba Đình": (21.0333, 105.8170),
        "Đống Đa": (21.0100, 105.8260),
        "Tây Hồ": (21.0634, 105.8115),
    },
    "Đà Nẵng": {
        "Hải Châu": (16.0678, 108.2208),
        "Ngũ Hành Sơn": (16.0127, 108.2346),
        "Sơn Trà": (16.0709, 108.2434),
    },
    "Cần Thơ": {
        "Ninh Kiều": (10.0452, 105.7469),
    },
    "Hải Phòng": {
        "Hồng Bàng": (20.8470, 106.6881),
        "Ngô Quyền": (20.8559, 106.6836),
    },
}

HOUSE_TYPE_MAP = {
    "1 - Nhà mặt phố": 1.0,
    "2 - Biệt thự/liên kề": 2.0,
    "3 - Nhà ngõ/hẻm": 3.0,
    "4 - Nhà khác": 4.0,
}

DEFAULT_CATEGORIES = [
    "Nhà ở",
    "Đất",
    "Căn hộ/Chung cư",
    "Văn phòng, Mặt bằng kinh doanh",
]


def load_settings(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


def load_categories(processed_path: str) -> List[str]:
    path = Path(processed_path)
    if not path.exists():
        return DEFAULT_CATEGORIES

    try:
        df = pd.read_csv(path, usecols=["category_name"])
        categories = sorted([x for x in df["category_name"].dropna().unique().tolist() if isinstance(x, str)])
        return categories if categories else DEFAULT_CATEGORIES
    except Exception:
        return DEFAULT_CATEGORIES


def estimate_price(model, sample: pd.DataFrame) -> float:
    pred_log = model.predict(sample)[0]
    return float(np.expm1(pred_log))


def inject_custom_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Serif:wght@500;700&display=swap');

        .stApp {
            background:
                radial-gradient(1200px 700px at 5% -15%, #f4e5cf 0%, rgba(244,229,207,0) 55%),
                linear-gradient(140deg, #f8fbf4 0%, #e8f0ff 100%);
        }

        html, body, [class*="css"] {
            font-family: 'Space Grotesk', sans-serif;
        }

        h1, h2, h3 {
            font-family: 'IBM Plex Serif', serif;
            letter-spacing: 0.2px;
            color: #0f2e3f;
        }

        .panel {
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid rgba(27, 53, 72, 0.12);
            border-radius: 16px;
            padding: 14px;
            box-shadow: 0 10px 24px rgba(20, 42, 60, 0.06);
        }

        div[data-testid="stMetricValue"] {
            color: #0f4f5f;
            font-size: 2rem;
        }

        div[data-testid="stMetricLabel"] {
            color: #385467;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def ensure_session_state_defaults(categories: List[str]) -> None:
    defaults = {
        "size": 50.0,
        "rooms": 3.0,
        "toilets": 2.0,
        "floors": 2.0,
        "house_type_label": list(HOUSE_TYPE_MAP.keys())[2],
        "category_name": categories[0] if categories else DEFAULT_CATEGORIES[0],
        "listing_price": 0.0,
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main() -> None:
    st.set_page_config(
        page_title="Demo du doan gia nha",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_style()

    st.title("Ứng dụng dự đoán giá nhà đất")
    st.caption("Nhập thông số căn nhà, ứng dụng sẽ trả về giá dự đoán từ mô hình đã huấn luyện.")

    with st.sidebar:
        st.header("Cấu hình")
        config_path = st.text_input("Đường dẫn cấu hình", value="config/settings.json")

    config_file = Path(config_path)
    if not config_file.exists():
        st.error(f"Khong tim thay file config: {config_path}")
        st.stop()

    try:
        cfg = load_settings(config_path)
    except Exception as exc:
        st.error(f"Khong doc duoc file config: {exc}")
        st.stop()

    model_path = cfg.get("model_output", "models/house_price_model.joblib")
    processed_path = cfg.get("processed_output", "data/processed/housing_dataset.csv")

    categories = load_categories(processed_path)
    ensure_session_state_defaults(categories)

    with st.sidebar:
        st.subheader("Vị trí")

        # Chỉ hỗ trợ chọn theo thành phố -> quận/huyện
        city = st.selectbox("Thành phố", list(DISTRICT_COORDS.keys()), index=list(DISTRICT_COORDS.keys()).index("TP Hồ Chí Minh") if "TP Hồ Chí Minh" in DISTRICT_COORDS else 0)
        selected_area = st.selectbox("Quận/Huyện", list(DISTRICT_COORDS[city].keys()))
        selected_lat, selected_lon = DISTRICT_COORDS[city][selected_area]
        region_name = st.text_input("Thành phố/Tỉnh", value=city)
        area_name = selected_area

    left, right = st.columns([1.2, 1.0])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        with st.form("predict_form"):
            st.subheader("Thông số căn nhà")
            c1, c2, c3 = st.columns(3)
            with c1:
                size = st.number_input("Diện tích (m2)", min_value=10.0, max_value=2000.0, value=st.session_state.get("size", 50.0), step=1.0, key="size")
                rooms = st.number_input("Số phòng ngủ", min_value=0.0, max_value=30.0, value=st.session_state.get("rooms", 3.0), step=1.0, key="rooms")
            with c2:
                toilets = st.number_input("Số nhà vệ sinh", min_value=0.0, max_value=30.0, value=st.session_state.get("toilets", 2.0), step=1.0, key="toilets")
                floors = st.number_input("Số tầng", min_value=0.0, max_value=80.0, value=st.session_state.get("floors", 2.0), step=1.0, key="floors")
            with c3:
                house_type_label = st.selectbox("Loại nhà", list(HOUSE_TYPE_MAP.keys()), index=list(HOUSE_TYPE_MAP.keys()).index(st.session_state.get("house_type_label", list(HOUSE_TYPE_MAP.keys())[2])), key="house_type_label")
                category_name = st.selectbox("Danh mục", categories, index=categories.index(st.session_state.get("category_name", categories[0])) if categories and st.session_state.get("category_name") in categories else 0, key="category_name")

            listing_price = st.number_input(
                "Giá rao để so sánh (VND, tuỳ chọn)",
                min_value=0.0,
                value=st.session_state.get("listing_price", 0.0),
                step=100000000.0,
                key="listing_price",
            )
            submitted = st.form_submit_button("Dự đoán ngay")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Thông tin mô hình")
        st.write(f"Đường dẫn model: {model_path}")
        st.write(f"Đường dẫn dữ liệu đã xử lý: {processed_path}")
        st.info(f"Toạ độ tự động: ({selected_lat:.6f}, {selected_lon:.6f})")
        # Map preview
        try:
            map_df = pd.DataFrame({"lat": [float(selected_lat)], "lon": [float(selected_lon)]})
            st.map(map_df, zoom=11)
        except Exception:
            pass

        st.markdown("---")
        st.write("Nhấn nút để tải mẫu dữ liệu:")
        # prepare a tiny sample for download
        try:
            sample_for_download = pd.DataFrame(
                [
                    {
                        "size": st.session_state.get("size", 50.0),
                        "rooms": st.session_state.get("rooms", 3.0),
                        "toilets": st.session_state.get("toilets", 2.0),
                        "floors": st.session_state.get("floors", 2.0),
                        "house_type": HOUSE_TYPE_MAP.get(st.session_state.get("house_type_label"), 3.0),
                        "latitude": selected_lat,
                        "longitude": selected_lon,
                        "region_name": region_name,
                        "area_name": area_name,
                        "category_name": st.session_state.get("category_name", categories[0] if categories else DEFAULT_CATEGORIES[0]),
                        "listing_price": st.session_state.get("listing_price", 0.0),
                    }
                ]
            )
            csv = sample_for_download.to_csv(index=False).encode("utf-8")
            st.download_button("Tải mẫu dữ liệu (CSV)", data=csv, file_name="sample_input.csv", mime="text/csv")
        except Exception:
            pass
        st.markdown("</div>", unsafe_allow_html=True)

    if not submitted:
        return

    model_file = Path(model_path)
    if not model_file.exists():
        st.error("Chưa có model. Hãy chạy huấn luyện trước: python -m src.train_model --config config/settings.json")
        return

    try:
        model = load_model(model_path)
    except Exception as exc:
        st.error(f"Không load được model: {exc}")
        return

    sample = pd.DataFrame(
        [
            {
                "size": float(size),
                "rooms": float(rooms),
                "toilets": float(toilets),
                "floors": float(floors),
                "house_type": float(HOUSE_TYPE_MAP[house_type_label]),
                "latitude": float(selected_lat),
                "longitude": float(selected_lon),
                "region_name": region_name,
                "area_name": area_name,
                "category_name": category_name,
            }
        ]
    )

    try:
        predicted_price = estimate_price(model, sample)
    except Exception as exc:
        st.error(f"Dự đoán thất bại: {exc}")
        return

    st.subheader("Kết quả")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Giá dự đoán", f"{predicted_price:,.0f} VND")
    with m2:
        st.metric("Đơn giá dự đoán", f"{predicted_price / max(size, 1.0):,.0f} VND/m2")
    with m3:
        if listing_price > 0:
            delta = predicted_price - listing_price
            delta_pct = (delta / listing_price) * 100.0
            st.metric("Lệch so với giá rao", f"{delta:,.0f} VND", f"{delta_pct:+.2f}%")
        else:
            st.metric("Lệch so với giá rao", "N/A")

    st.caption("Mẫu dữ liệu đưa vào mô hình")
    st.dataframe(sample, use_container_width=True)


if __name__ == "__main__":
    main()
