# -*- coding: utf-8 -*-
"""Bước ③ của công cụ Tính chất: hệ + điều kiện đã có SỐ ĐO trong DATA_SACH_FINAL chưa.

Khớp theo khoá cấu tử (id_vai_tro_*, cùng khoá dùng để chia và khử lặp), không phân biệt thứ tự
vai, rồi theo phần mol (±0,01), nhiệt độ (±0,5 K) và áp suất CO₂ (±3 %).
Trả cả "số đo khớp" và "số đo cùng hệ ở điều kiện khác" (để người dùng thấy xu hướng thật).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nades_agent import dung_hang as DH
from src.training_v2 import cau_hinh as CH

DUNG_SAI_X, DUNG_SAI_T, DUNG_SAI_P = 0.01, 0.5, 0.03
DON_VI = {"te": "K", "visc": "mPa·s", "cond": "mS/cm", "co2": "phần mol CO₂"}


def _gia_tri_thuong(nhanh: str, d: pd.DataFrame) -> np.ndarray:
    v = pd.to_numeric(d[CH.NHANH[nhanh]["cot_muc_tieu"]], errors="coerce").values
    return np.exp(v) if nhanh == "co2" else v


def tra(nhanh: str, bang_he: pd.DataFrame) -> dict:
    """bang_he: một hàng từ `dung_hang.dung_bang` (đã quy chiều như dữ liệu)."""
    ref = DH.tham_chieu(nhanh)
    h = bang_he.iloc[0]
    khoa = {str(h[c]) for c in CH.COT_DINH_DANH if isinstance(h.get(c), str) and h.get(c)}
    k_ref = ref[CH.COT_DINH_DANH].fillna("").astype(str)
    cung_he = k_ref.apply(lambda r: {v for v in r if v} == khoa, axis=1).values
    d = ref.loc[cung_he].copy()
    if d.empty:
        return {"co_so_do": False, "khop": [], "cung_he_dieu_kien_khac": 0}
    # đưa x về cùng chiều với hệ hỏi (dữ liệu có thể ghi A+B, hệ hỏi B+A)
    cung_chieu = (d["id_vai_tro_1"].astype(str) == str(h["id_vai_tro_1"])).values
    x1 = np.where(cung_chieu, d["x1"].values, d["x2"].values)
    ok = np.abs(x1 - float(h["x1"])) <= DUNG_SAI_X
    if nhanh != "te":
        ok &= np.abs(d["temperature_k"].values - float(h["temperature_k"])) <= DUNG_SAI_T
    if nhanh in ("visc", "cond"):
        ok &= np.abs(d["x3"].values - float(h["x3"])) <= DUNG_SAI_X
    if nhanh == "co2":
        p = d["pressure_bar"].values
        ok &= np.abs(p - float(h["pressure_bar"])) <= DUNG_SAI_P * max(float(h["pressure_bar"]), 1e-9)
    gt = _gia_tri_thuong(nhanh, d)
    khop = [{"gia_tri": round(float(v), 6), "don_vi": DON_VI[nhanh],
             "x1": round(float(xx), 4), "T_K": round(float(t), 2),
             **({"P_bar": round(float(pp), 3)} if nhanh == "co2" else {}),
             "doi": str(doi)}
            for v, xx, t, pp, doi in zip(gt[ok], x1[ok], d["temperature_k"].values[ok],
                                         (d["pressure_bar"].values[ok] if nhanh == "co2" else np.zeros(ok.sum())),
                                         d["doi_chuan"].values[ok])]
    tom_tat = None
    if khop:
        v = [k["gia_tri"] for k in khop]
        tom_tat = {"so_diem": len(v), "nho_nhat": min(v), "lon_nhat": max(v), "trung_vi": float(np.median(v)),
                   "so_bai": len({k["doi"] for k in khop})}
    return {"co_so_do": bool(khop), "khop": khop[:20], "so_khop": len(khop), "tom_tat": tom_tat,
            "cung_he_dieu_kien_khac": int((~ok).sum()),
            "doi_cung_he": sorted(set(map(str, d["doi_chuan"].dropna())))[:10]}
