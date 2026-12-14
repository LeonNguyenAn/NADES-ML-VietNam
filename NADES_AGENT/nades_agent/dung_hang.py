# -*- coding: utf-8 -*-
"""Dựng bảng đầu vào cho mô hình từ mô tả hệ MỚI (không nằm trong dữ liệu).

Mô tả một hệ là một dict:

    {"smiles": [s1, s2, s3 hoặc None],
     "ten":    [tên 1, tên 2, tên 3 hoặc None],   # tên nước PHẢI là "water"
     "x":      [x1, x2, x3],                      # phần mol, tổng = 1
     "T": 298.15,                                 # K
     "P": 1.0}                                    # bar, chỉ nhánh CO₂

Bảng trả về có đúng các cột mà `dac_trung.dung_dac_trung` đọc, và đã qua
`quy_chieu_chuan` với tham chiếu là dữ liệu huấn luyện của nhánh, y như lúc
sàng lọc. Phép kiểm `kiem_thu/kiem_dung_hang.py` chứng minh: lấy hàng thật,
chỉ giữ mô tả trên, dựng lại, thì ma trận đặc trưng TRÙNG KHÍT.

Vì sao không gọi thẳng `nap_du_lieu`: hàm đó đọc CSV của nhánh. Ở đây lặp lại
đúng các bước sau khi đọc, và chỉ gọi hàm của mã lõi, không chép logic.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from nades_agent import GOC_DES  # noqa: F401  (đặt sys.path)
from src.training_v2 import cau_hinh as CH
from src.training_v2 import dac_trung as DT

_THAM_CHIEU: Dict[str, pd.DataFrame] = {}


def tham_chieu(nhanh: str) -> pd.DataFrame:
    """Dữ liệu huấn luyện đã nạp của nhánh (nhớ đệm trong phiên)."""
    if nhanh not in _THAM_CHIEU:
        _THAM_CHIEU[nhanh] = DT.nap_du_lieu(nhanh)
    return _THAM_CHIEU[nhanh]


def _chuan_he(he: dict) -> dict:
    sm = list(he["smiles"]) + [None] * (3 - len(he["smiles"]))
    ten = list(he.get("ten") or []) + [None] * 3
    x = [float(v) for v in he["x"]] + [0.0] * (3 - len(he["x"]))
    if sm[2] is None:
        x[2] = 0.0
    tong = sum(x)
    if not 0.999 <= tong <= 1.001:
        raise ValueError("tổng phần mol = %.4f, phải bằng 1" % tong)
    return {"smiles": sm[:3], "ten": ten[:3], "x": x[:3], "T": float(he["T"]),
            "P": None if he.get("P") is None else float(he["P"])}


def dung_bang(nhanh: str, ds_he: List[dict]) -> pd.DataFrame:
    """Bảng đầu vào cho `DT.dung_dac_trung(nhanh, bang, nen, peoe)`."""
    c = CH.NHANH[nhanh]
    hang = []
    for he in ds_he:
        h = _chuan_he(he)
        if c["them_ap_suat"] and h["P"] is None:
            raise ValueError("[%s] nhánh cần áp suất P (bar)" % nhanh)
        r = {"x1": h["x"][0], "x2": h["x"][1], "x3": h["x"][2],
             "temperature_k": h["T"],
             "num_components": 3 if h["smiles"][2] else 2}
        if c["them_ap_suat"]:
            r["pressure_bar"] = h["P"]
        for i in range(3):
            s = h["smiles"][i]
            r["smiles%d" % (i + 1)] = s
            # mã lõi đọc component*_canonical làm TÊN (nhận nước bằng name == "water")
            r["component%d_canonical" % (i + 1)] = h["ten"][i] if h["ten"][i] else (s or "")
        hang.append(r)
    df = pd.DataFrame(hang)
    for i, cot in enumerate(CH.COT_DINH_DANH):
        df[cot] = DT._dinh_danh_chat(df["smiles%d" % (i + 1)])
    dao = _mat_na_dao(nhanh, df)
    if dao.any():
        df = df.copy()
        for u, v in DT._cap_dao_day_du(df.columns):
            if u in df.columns and v in df.columns:
                tam = df.loc[dao, u].copy()
                df.loc[dao, u] = df.loc[dao, v].values
                df.loc[dao, v] = tam.values
    return df


# ───────────── thứ tự cấu tử mô hình thấy (12/10/2026) ─────────────
# ⚠ LỖI ĐÃ SỬA 12/10/2026: trước đây bảng đi thẳng `DT.quy_chieu_chuan(df, tham_chieu)`. Hàm đó đúng cho cặp ĐÃ có trong dữ liệu
#   (quay về chiều đa số của chính cặp), nhưng cặp CHƯA GẶP có số lần hai chiều bằng nhau (0 = 0) nên bị phân định theo thứ tự bảng
#   chữ cái của mã định danh: khoảng 55 % cặp sàng lọc bị đảo, chất cho đứng vị trí 1, trong khi dữ liệu học η, σ, CO₂ đặt muối ở vị
#   trí 1 ở 76 %, 95 %, 75 % số dòng (muối ở vị trí 2 chỉ 0,6 %, 0 %, 4,4 %). Dự đoán trên cặp bị đảo lệch so với thứ tự muối trước:
#   η trung vị 0,18 log₁₀, σ 0,25 ln(1 + σ), Tₑ 15 K (đo 400 cặp, scratchpad do_dao_chieu.py). Không sửa `dac_trung.py` (nằm trong
#   vân tay lưới). Luật mới: cặp đã gặp → đúng luật cũ; cặp chưa gặp mà ĐÚNG MỘT chất mang điện → đặt chất mang điện theo chiều đa số
#   của dữ liệu học nhánh đó cho kiểu cặp này (η, σ, CO₂: muối trước; Tₑ: muối sau, vì 80 % dòng Tₑ có một muối ghi muối ở vị trí 2);
#   cặp chưa gặp còn lại (hai chất trung tính, hai chất mang điện) → giữ thứ tự đưa vào (DES loại V đã tính cả hai thứ tự).
_MUOI_SAU: Dict[str, bool] = {}
_DIEN: Dict[str, bool] = {}


def mang_dien(smiles) -> bool:
    """Chất mang điện kiểu muối hoặc ion lưỡng tính có tâm dương thật (cùng luật `sang_loc._co_dien`)."""
    s = str(smiles)
    if s not in _DIEN:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(s)
        if m is None:
            _DIEN[s] = "+" in s
        elif len(Chem.GetMolFrags(m)) > 1:
            _DIEN[s] = True
        else:
            _DIEN[s] = any(at.GetFormalCharge() > 0 and not any(nb.GetSymbol() == "O" and nb.GetFormalCharge() < 0
                                                                  for nb in at.GetNeighbors()) for at in m.GetAtoms())
    return _DIEN[s]


def muoi_dung_sau(nhanh: str) -> bool:
    """Chiều đa số của dữ liệu học nhánh cho dòng có ĐÚNG MỘT chất mang điện ở cặp {1, 2}: True nếu muối thường ở vị trí 2."""
    if nhanh not in _MUOI_SAU:
        tc = tham_chieu(nhanh)
        m1 = tc["smiles1"].map(lambda s: isinstance(s, str) and bool(s.strip()) and mang_dien(s))
        m2 = tc["smiles2"].map(lambda s: isinstance(s, str) and bool(s.strip()) and mang_dien(s))
        _MUOI_SAU[nhanh] = bool((~m1 & m2).sum() > (m1 & ~m2).sum())
    return _MUOI_SAU[nhanh]


def _mat_na_dao(nhanh: str, df: pd.DataFrame) -> np.ndarray:
    tc = tham_chieu(nhanh)
    dem: Dict[tuple, int] = {}
    for x, y in zip(tc["id_vai_tro_1"].fillna("").astype(str), tc["id_vai_tro_2"].fillna("").astype(str)):
        dem[(x, y)] = dem.get((x, y), 0) + 1
    a = df["id_vai_tro_1"].fillna("").astype(str).values
    b = df["id_vai_tro_2"].fillna("").astype(str).values
    dao = np.zeros(len(df), bool)
    sau = None
    for i, (x, y) in enumerate(zip(a, b)):
        if not x or not y or x == y:
            continue
        n_xuoi, n_nguoc = dem.get((x, y), 0), dem.get((y, x), 0)
        if n_xuoi or n_nguoc:                                    # cặp đã gặp: đúng luật quy_chieu_chuan
            dao[i] = n_nguoc > n_xuoi or (n_nguoc == n_xuoi and y < x)
            continue
        d1, d2 = mang_dien(df["smiles1"].iat[i]), mang_dien(df["smiles2"].iat[i])
        if d1 != d2:                                             # đúng một chất mang điện: theo chiều đa số của nhánh
            if sau is None:
                sau = muoi_dung_sau(nhanh)
            dao[i] = d1 if sau else d2
    return dao


def dao_thu_tu(nhanh: str, smiles_1: str, smiles_2: str) -> bool:
    """Bảng của `dung_bang` có đảo cặp (smiles_1, smiles_2) không - để kiểm thành phần theo đúng thứ tự mô hình thấy."""
    df = pd.DataFrame({"smiles1": [smiles_1], "smiles2": [smiles_2], "smiles3": [None]})
    for i, cot in enumerate(CH.COT_DINH_DANH):
        df[cot] = DT._dinh_danh_chat(df["smiles%d" % (i + 1)])
    return bool(_mat_na_dao(nhanh, df)[0])


def he_tu_hang(nhanh: str, r: pd.Series) -> dict:
    """Mô tả hệ rút từ một hàng dữ liệu đã nạp (dùng cho phép kiểm và tra số đo)."""
    sm, ten = [], []
    for i in (1, 2, 3):
        s = r.get("smiles%d" % i)
        s = s if isinstance(s, str) and s.strip() else None
        sm.append(s)
        t = r.get("component%d_canonical" % i)
        ten.append(t if isinstance(t, str) and t.strip() else None)
    x = [float(r.get("x1", 0) or 0), float(r.get("x2", 0) or 0),
         float(r.get("x3", 0) or 0) if sm[2] else 0.0]
    he = {"smiles": sm, "ten": ten, "x": x, "T": float(r["temperature_k"])}
    if CH.NHANH[nhanh]["them_ap_suat"]:
        he["P"] = float(r["pressure_bar"])
    return he


def doi_nguoc_don_vi(nhanh: str, y: np.ndarray) -> np.ndarray:
    """Đưa dự đoán về đơn vị thường: η mPa·s, σ theo đơn vị cột mục tiêu, CO₂ phần mol, Tₑ K."""
    c = CH.NHANH[nhanh]
    y = np.asarray(y, float)
    if c["bien_doi"] == "log10":
        return 10.0 ** y
    if c["bien_doi"] == "log1p":
        # 12/10/2026 tối: σ không âm. expm1 của số âm trên thang học cho σ âm (lượt điện ly v1.4: 229/2.040 dự đoán âm, 849/1.103
        # cận dưới khoảng 90 % âm) → cắt tại 0; khoảng 90 % không mất độ phủ vì giá trị thật luôn ≥ 0
        return np.clip(np.expm1(y), 0.0, None)
    if nhanh == "co2":          # mục tiêu ln_x
        return np.exp(y)
    return y
