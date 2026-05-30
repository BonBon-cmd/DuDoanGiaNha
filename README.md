# Vietnam Major-City House Price Prediction (Chotot)

Project nay thu thap du lieu nha dat tu Chotot va huan luyen mo hinh du doan gia nha cho cac thanh pho lon o Viet Nam.

## 1) Cai dat

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Thu thap du lieu mot lan

```bash
python -m src.chotot_collector --config config/settings.json
```

## 3) Chay thu thap lien tuc

```bash
python -m src.run_collector --config config/settings.json
```

Tuy chon:
- `--interval 600`: moi 10 phut thu thap 1 lan.
- `--max-cycles 5`: chi chay 5 vong roi dung.

## 4) Huan luyen mo hinh

```bash
python -m src.train_model --config config/settings.json
```

Pipeline train hien tai gom:
- Lam sach + loai bo ngoai le theo `price_per_m2` (1%-99%) va `size` hop ly.
- Xu ly du lieu khuyet nang cao:
	- So: `IterativeImputer` (hoc quan he giua cac bien de dien khuyet).
	- Phan loai: dien `__missing__` + one-hot.
- Thu nghiem nhieu mo hinh (`RandomForest`, `ExtraTrees`) va tu dong chon mo hinh co CV MAE tot nhat.

Ket qua:
- Du lieu da lam sach: `data/processed/housing_dataset.csv`
- Model: `models/house_price_model.joblib`
- Log train in them: model duoc chon + CV MAE + MAE/MAPE tren tap test.

## 5) Du doan gia

```bash
python -m src.predict --size 50 --rooms 3 --toilets 2 --floors 2 --house-type 3 --latitude 10.78 --longitude 106.70 --region "TP Ho Chi Minh" --area "Quan 1"
```

## 6) Ung dung demo giao dien (Streamlit)

```bash
streamlit run src/app.py
```

Tinh nang:
- Nhap thong so nha va du doan gia ngay tren giao dien.
- Chon nhanh toa do quan/huyen TP.HCM hoac nhap tay latitude/longitude.
 - Chọn nhanh toạ độ theo thành phố/quận (HCM, Hà Nội, Đà Nẵng, Cần Thơ, Hải Phòng).
- Hien thi gia du doan, don gia du doan theo m2, va do lech so voi gia rao (neu nhap).

## Ghi chu quan trong

- Can tuan thu Terms of Service cua nen tang khi thu thap du lieu.
- Endpoint/API co the thay doi theo thoi gian, can cap nhat trong `config/settings.json` neu can.
