# -*- coding: utf-8 -*-
"""Bước ② của công cụ Tính chất: hỗn hợp có phải NADES theo định nghĩa của dự án không.

NADES = MỌI cấu tử đạt NP-like, hỗn hợp không phải chất lỏng ion VÀ mọi cấu tử có căn cứ nguồn gốc tự nhiên (13/10/2026 tối, quyết định của đề tài, `nguon_goc.py`); đạt NP-like mà có cấu tử chưa xác nhận nguồn gốc tự nhiên thì nhãn "DES đạt NP-like". NP-like (luật chốt):
  không kim loại · không H334/H317 theo phân loại hài hoà EU (bảng cấm trong `kiem_np_like`) ·
  với Tₑ, CO₂: không có ion kiểu IL (cation hoặc anion, `kiem_np_like.la_chat_long_ion`).
Chỉ GỌI các hàm của `src/training_v2/kiem_np_like.py`, không chép luật - luật đổi ở đó thì ở đây đổi theo.

Cấu tử NGOÀI dữ liệu và ngoài kho VietHerb chưa qua soát GHS hài hoà: gắn "cần soát GHS", không tự kết luận đạt.
"""
from __future__ import annotations

from typing import List

import pandas as pd

from nades_agent import GOC_DES  # noqa: F401
from nades_agent.dinh_danh import KHO_VH
from src.training_v2 import kiem_np_like as NP

_DA_SOAT = None


def _khoa_da_soat() -> set:
    """InChIKey14 đã qua cổng NP-like đầy đủ (4 nhánh + kho VietHerb v3)."""
    global _DA_SOAT
    if _DA_SOAT is None:
        from nades_agent import dung_hang as DH
        k = set()
        for n in ("te", "co2", "visc", "cond"):
            d = DH.tham_chieu(n)
            for c in ("id_vai_tro_1", "id_vai_tro_2", "id_vai_tro_3"):
                k |= set(d[c].dropna().astype(str))
        k |= set(pd.read_csv(KHO_VH, usecols=["inchikey14"])["inchikey14"].dropna().astype(str))
        _DA_SOAT = k
    return _DA_SOAT


def soi_cau_tu(ten: str, smiles: str, inchikey14: str) -> dict:
    ly_do, il = [], None
    if NP.RE_KIM.search(smiles or ""):
        ly_do.append("có kim loại")
    ten_l = str(ten or "").lower()
    for r, v in NP.RE_DOC.items():
        if r.search(ten_l):
            ly_do.append("chất độc hại (%s)" % v)
    cam = NP.amin_man_cam(smiles)
    if cam:
        ly_do.append("thuộc bảng cấm H334/H317 (%s)" % cam)
    il = NP.la_chat_long_ion(smiles)
    da_soat = inchikey14 in _khoa_da_soat() or smiles == "O"
    return {"ten": ten, "dat_np_like": not ly_do, "ly_do": ly_do, "kieu_il": il,
            "da_soat_ghs": bool(da_soat)}


def phan_loai_he(cau_tu: List[dict]) -> dict:
    """cau_tu: kết quả `dinh_danh_chat` của từng cấu tử (kể cả nước)."""
    soi = [soi_cau_tu(c["ten"], c["smiles"], c["inchikey14"]) for c in cau_tu]
    ly_do = ["%s: %s" % (s["ten"], "; ".join(s["ly_do"])) for s in soi if s["ly_do"]]
    il = [s for s in soi if s["kieu_il"]]
    if il:
        ly_do.append("có thành phần kiểu chất lỏng ion: " + ", ".join("%s (%s)" % (s["ten"], s["kieu_il"]) for s in il))
    chua_soat = [s["ten"] for s in soi if not s["da_soat_ghs"]]
    # 13/10/2026 tối (quyết định của đề tài): NADES chỉ khi mọi cấu tử còn có CĂN CỨ NGUỒN GỐC TỰ NHIÊN (đề cương V14 đoạn P88,
    #   nguon_goc.py); đạt NP-like mà có cấu tử chưa xác nhận nguồn gốc tự nhiên thì nhãn "DES đạt NP-like". Thứ tự xét giữ nguyên:
    #   không đạt NP-like, chưa soát GHS trước.
    from nades_agent import nguon_goc as NG
    ng = NG.nguon_goc_cau_tu(cau_tu)
    chua = [g["ten"] for g in ng if not g["tu_nhien"]]
    if ly_do:
        nhan = "DES không đạt NP-like"
    elif chua_soat:
        nhan = "Chưa kết luận (cần soát GHS hài hoà)"
    elif chua:
        nhan = "DES đạt NP-like"
        ly_do = ["có cấu tử chưa xác nhận nguồn gốc tự nhiên (không có trong VietHerb, không thuộc danh mục chất chuyển hoá tự nhiên "
                 "của đề tài): " + ", ".join(chua)]
    else:
        nhan = "NADES"
    return {"nhan": nhan, "ly_do": ly_do, "cau_tu_chua_soat_ghs": chua_soat,
            "co_thanh_phan_il": bool(il), "chi_tiet": soi, "nguon_goc": ng}
