# -*- coding: utf-8 -*-
"""Biên lỏng và khoảng dự đoán 90 % RIÊNG cho Tₑ khi cấu tử mang Tₘ DỰ ĐOÁN thay vì Tₘ thực nghiệm.

Số lấy từ phép thay Tₘ trên 51 lượt giữ riêng chất thực dụng của mô hình Tₑ được chọn
(results/bai_bao_dot3_1412/thay_tm_te/BAO_CAO.md), ghi bằng
`python -X utf8 src/training_v2/mo_hinh_tm/tong_hop_thay_tm_te.py --ghi` vào NADES_AGENT/BIEN_TE_TM_DU_DOAN.json.

Mô-đun này CHỈ đọc số. Biên hiện hành (MIEN_AP_DUNG.json) giữ cho cặp đủ Tₘ thực nghiệm. Từ 16/12/2026 (đã duyệt thiết kế
results/tm_du_doan_sang_loc_1612/THIET_KE.md) công cụ Tính chất và Sàng lọc dùng Tₘ dự đoán cho chất thiếu Tₘ thực nghiệm, biên và
khoảng 90 % của cặp đó lấy ở đây (tinh_chat.bien_te_k, sang_loc.bien_cap).
Tác giả: Nguyễn Bảo An.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Optional

from nades_agent import THU_MUC_AGENT

F_BIEN = THU_MUC_AGENT / "BIEN_TE_TM_DU_DOAN.json"
TRUONG_HOP = ("mot_cau_tu_co_dh", "mot_cau_tu_khong_dh", "moi_cau_tu")


_DEM_DOC: dict = {}      # 16/12/2026 (soát F5): (đường dẫn, mtime_ns, cỡ) → nội dung; đọc lại chỉ khi tệp đổi


def doc(f: Optional[Path] = None) -> Optional[dict]:
    """Nội dung tệp biên riêng, None khi chưa có tệp (không tự đặt số thay). Nhớ đệm theo thời điểm sửa và cỡ tệp."""
    f = Path(f) if f else F_BIEN
    try:
        st = f.stat()
    except FileNotFoundError:
        return None
    k = (str(f.resolve()), st.st_mtime_ns, st.st_size)
    if k not in _DEM_DOC:
        _DEM_DOC[k] = json.loads(f.read_text(encoding="utf-8"))
    return copy.deepcopy(_DEM_DOC[k])


def chon(so_cau_tu_tm_du_doan: int, co_dh: bool, f: Optional[Path] = None) -> Optional[dict]:
    """Biên cho một cặp: số cấu tử mang Tₘ dự đoán (0, 1, 2) và cấu tử đó có ΔHfus hay không.

    0 → None: dùng biên hiện hành. 1 → theo co_dh. Từ 2 → ca mọi cấu tử mang Tₘ dự đoán (bài đo ca này với ΔHfus bỏ).
    Trả {"truong_hop", "bien_K", "khoang_90_K"}; None khi chưa có tệp.
    """
    if isinstance(so_cau_tu_tm_du_doan, bool) or not isinstance(so_cau_tu_tm_du_doan, int) or so_cau_tu_tm_du_doan < 0:
        raise ValueError("so_cau_tu_tm_du_doan phải là số nguyên không âm")
    if so_cau_tu_tm_du_doan == 0:
        return None
    d = doc(f)
    if d is None:
        return None
    k = "moi_cau_tu" if so_cau_tu_tm_du_doan >= 2 else ("mot_cau_tu_co_dh" if co_dh else "mot_cau_tu_khong_dh")
    return {"truong_hop": k, **d["truong_hop"][k]}


LOAI_TM = ("do", "mot_du_doan", "hai_du_doan")


def loai_tm(so_cau_tu_tm_du_doan: int) -> str:
    """Loại Tₘ của cặp (dàn ý bài báo Mục 6.2, 6.4, Hình 6): 0 cấu tử mang Tₘ dự đoán "do", 1 "mot_du_doan", từ 2 "hai_du_doan"."""
    if isinstance(so_cau_tu_tm_du_doan, bool) or not isinstance(so_cau_tu_tm_du_doan, int) or so_cau_tu_tm_du_doan < 0:
        raise ValueError("so_cau_tu_tm_du_doan phải là số nguyên không âm")
    return LOAI_TM[min(so_cau_tu_tm_du_doan, 2)]
