# -*- coding: utf-8 -*-
"""Giải thích SHAP cho TỪNG ứng viên của công cụ Sàng lọc (quyết định của đề tài, đề cương Bảng 3.1 dòng 3). Là MÃ, không gọi LLM.

Dùng ĐÚNG gói mô hình được chọn mà công cụ dự đoán (`goi_mo_hinh.nap`, đã kiểm băm, vân tay) và ĐÚNG cách đặt tên, nạp cây của báo cáo
SHAP nhánh (`src/training_v2/dung_bao_cao_shap.py`: `ten_dac_trung`, `nhan_viet`, `nap_mo_hinh` cắt cây theo vòng tốt nhất), nên giá trị
SHAP của một ứng viên đọc cùng nghĩa với báo cáo SHAP. TreeExplainer chính xác theo đường rẽ của cây; giá trị ở THANG HỌC (Tₑ: K;
η: log₁₀ η; σ: ln(1 + σ); CO₂: ln x). Mô hình ghép: SHAP của từng thành viên chia cho số thành viên rồi cộng theo nhãn đặc trưng.
Kiểm phép cộng: giá trị nền + tổng SHAP phải bằng dự đoán của mô hình (phép kiểm `kiem_sang_loc.py` 13).
⚠ SHAP giải thích MÔ HÌNH (vì sao mô hình cho số này), không phải cơ chế hoá lý.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from nades_agent import GOC_DES
from nades_agent import dung_hang as DH
from nades_agent import goi_mo_hinh as GM
from src.training_v2 import cau_hinh as CH
from src.training_v2 import dac_trung as DT

_GT: Dict[str, dict] = {}
THANG_HOC = {"te": "K", "visc": "log₁₀ η", "cond": "ln(1 + σ)", "co2": "ln x_CO₂"}
_BS = None


def _bo_dung_shap():
    """Nạp bộ dựng báo cáo SHAP một lần; module ấy đổi `don_vi` hiển thị của σ, η trong CH.NHANH lúc nạp → trả lại ngay."""
    global _BS
    if _BS is None:
        luu = dict(CH.NHANH)
        from src.training_v2 import dung_bao_cao_shap as BS
        CH.NHANH.clear()
        CH.NHANH.update(luu)
        _BS = BS
    return _BS


def _giai(nhanh: str) -> dict:
    if nhanh in _GT:
        return _GT[nhanh]
    import shap
    BS = _bo_dung_shap()
    goi = GM.nap(nhanh)
    tv = []
    for v in goi["thanh_vien"]:
        kk = dict(v["ke_khai"])
        kk.setdefault("cau_hinh", {"thuat_toan": v["thuat_toan"], "nen": v["nen"], "peoe": bool(v["peoe"])})   # gói TẠM η thiếu khoá này
        giai, _, n_dt, _ = BS.nap_mo_hinh(kk, GOC_DES / v["thu_muc"])
        ten = BS.ten_dac_trung(nhanh, v["nen"], bool(v["peoe"]))
        if len(ten) != n_dt:
            raise RuntimeError("[%s] số tên đặc trưng %d ≠ số đặc trưng mô hình %d" % (nhanh, len(ten), n_dt))
        tv.append({"nen": v["nen"], "peoe": bool(v["peoe"]), "gt": shap.TreeExplainer(giai), "n": n_dt,
                   "nhan": [BS.nhan_viet(t) or t for t in ten]})
    _GT[nhanh] = {"tam": bool(goi.get("tam")), "tv": tv}
    return _GT[nhanh]


def giai_thich(nhanh: str, ds_he: List[dict], top_k: int = 3) -> List[dict]:
    """Mỗi hệ (cùng dạng `sang_loc._he`): k đặc trưng có |SHAP| lớn nhất, giá trị nền, dự đoán dựng lại từ SHAP (thang học)."""
    if not ds_he:
        return []
    g = _giai(nhanh)
    if CH.NHANH[nhanh].get("them_tm_hm"):
        GM.bo_sung_tm_ung_vien()
    bang = DH.dung_bang(nhanh, ds_he)
    m = len(g["tv"])
    gop: List[Dict[str, float]] = [dict() for _ in ds_he]
    nen = np.zeros(len(ds_he))
    dung_lai = np.zeros(len(ds_he))
    for t in g["tv"]:
        X, _ = DT.dung_dac_trung(nhanh, bang, t["nen"], t["peoe"])
        if X.shape[1] != t["n"]:
            raise RuntimeError("[%s] ma trận %d cột ≠ mô hình %d" % (nhanh, X.shape[1], t["n"]))
        sv = np.asarray(t["gt"].shap_values(X), float)
        ev = float(np.ravel(t["gt"].expected_value)[0])
        nen += ev / m
        dung_lai += (ev + sv.sum(axis=1)) / m
        for i in range(len(ds_he)):
            for j in np.argsort(-np.abs(sv[i]))[: 4 * top_k]:
                gop[i][t["nhan"][j]] = gop[i].get(t["nhan"][j], 0.0) + float(sv[i, j]) / m
    ra = []
    for i in range(len(ds_he)):
        top = sorted(gop[i].items(), key=lambda kv: -abs(kv[1]))[:top_k]
        ra.append({"thang_hoc": THANG_HOC.get(nhanh), "gia_tri_nen": round(float(nen[i]), 4),
                   "du_doan_dung_lai_tu_shap": round(float(dung_lai[i]), 4),
                   "dong_gop_lon_nhat": [{"dac_trung": k, "shap": round(v, 4)} for k, v in top]})
    return ra


def tom_tat_chu(gt: dict) -> str:
    """Một dòng ngắn cho bảng: 'nhãn (+0,12) · nhãn (−0,05)'."""
    return " · ".join("%s (%s%s)" % (d["dac_trung"], "+" if d["shap"] >= 0 else "-", ("%.3g" % abs(d["shap"])).replace(".", ","))
                      for d in gt.get("dong_gop_lon_nhat", []))
