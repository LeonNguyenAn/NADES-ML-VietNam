# -*- coding: utf-8 -*-
"""Bước ⑦ của công cụ Tính chất: kiểm quy luật vật lý trên CHÍNH số dự đoán (học từ Wang 2025).

Mô hình cây không tự tuân quy luật nhiệt độ, nên quét vài điều kiện quanh điểm hỏi rồi kiểm:
  η giảm khi T tăng · σ tăng khi T tăng · CO₂ giảm khi T tăng (P cố định) và tăng khi P tăng (T cố định)
  Tₑ: đường lỏng không vượt Tm cao nhất của cấu tử; nhánh giàu một cấu tử (x ≥ 0,9) không hạ điểm
      nóng chảy quá HAI LẦN giới hạn tập hợp + 5 K: ΔT ≤ 2·R·Tm²/ΔH·(1−x)·ν + 5 K - cùng ngưỡng luật làm sạch dữ liệu Tₑ
      (`chuan_hoa_te_v156_2509.py`); DES thật có thể lệch âm khỏi dung dịch lý tưởng nên không dùng 1 lần.
Vi phạm → gắn cờ "trái quy luật vật lý", KHÔNG sửa số.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

R = 8.314462618e-3        # kJ/(mol·K)
DUNG_SAI_TUONG_DOI = 0.01  # dao động nhỏ hơn 1 % không tính là đổi chiều
DUNG_SAI_TE_K = 5.0
HE_SO_TAP_HOP = 2.0      # cùng luật làm sạch dữ liệu Tₑ


def _don_dieu(y: np.ndarray, chieu: int) -> List[int]:
    """Chỉ số i mà y[i+1] đi NGƯỢC chiều mong đợi quá dung sai."""
    y = np.asarray(y, float)
    d = np.diff(y) * chieu
    nguong = DUNG_SAI_TUONG_DOI * np.maximum(np.abs(y[:-1]), 1e-12)
    return [int(i) for i in np.where(d < -nguong)[0]]


def theo_nhiet_do(nhanh: str, du_doan_T: Callable[[List[float]], np.ndarray], T0: float,
                  T_min: float, T_max: float) -> dict:
    """Quét T quanh T0 (±20 K, trong dải học) và kiểm chiều biến thiên."""
    luoi = [t for t in np.arange(T0 - 20, T0 + 20.01, 5.0) if T_min <= t <= T_max]
    if len(luoi) < 3:
        return {"kiem": False, "ly_do": "dải nhiệt độ trong miền quá hẹp để quét"}
    y = du_doan_T(luoi)
    chieu = {"visc": -1, "cond": 1, "co2": -1}[nhanh]
    sai = _don_dieu(y, chieu)
    ten = {"visc": "η phải giảm khi T tăng", "cond": "σ phải tăng khi T tăng",
           "co2": "độ tan CO₂ phải giảm khi T tăng"}[nhanh]
    return {"kiem": True, "quy_luat": ten, "dat": not sai,
            "luoi_T_K": [round(float(t), 2) for t in luoi], "du_doan": [float(v) for v in y],
            "doan_vi_pham": [[round(float(luoi[i]), 2), round(float(luoi[i + 1]), 2)] for i in sai]}


def theo_ap_suat(du_doan_P: Callable[[List[float]], np.ndarray], P0: float, P_min: float, P_max: float) -> dict:
    luoi = sorted({p for p in (P0 * 0.5, P0 * 0.75, P0, P0 * 1.5, P0 * 2) if P_min <= p <= P_max})
    if len(luoi) < 3:
        return {"kiem": False, "ly_do": "dải áp suất trong miền quá hẹp để quét"}
    y = du_doan_P(luoi)
    sai = _don_dieu(y, 1)
    return {"kiem": True, "quy_luat": "độ tan CO₂ phải tăng khi P tăng", "dat": not sai,
            "luoi_P_bar": [round(float(p), 4) for p in luoi], "du_doan": [float(v) for v in y],
            "doan_vi_pham": [[round(float(luoi[i]), 4), round(float(luoi[i + 1]), 4)] for i in sai]}


def duong_long(x1: np.ndarray, T_long: np.ndarray, tm: List[float], hm: List[float], so_ion: List[int],
               noi_K: float = 0.0) -> dict:
    """tm, hm: Tm (K) và ΔHfus (kJ/mol) của cấu tử 1, 2 (None nếu thiếu); so_ion: số mảnh ion của cấu tử kia.
    noi_K (16/12/2026, đã duyệt thiết kế Tₘ dự đoán mục 5.4b, "Nới theo biên, ghi ở SI"): cặp có cấu tử mang Tₘ dự đoán thì phép
    "vượt Tm cao nhất" nới thêm đúng biên lỏng của cặp; điểm nằm giữa ngưỡng cũ và ngưỡng nới không là vi phạm mà ghi vào
    co_trong_bien_tm_du_doan. noi_K = 0 cho kết quả giống hệt bản trước."""
    loi, co_noi = [], []
    tm_co = [t for t in tm if t]
    if tm_co:
        tran = max(tm_co) + DUNG_SAI_TE_K
        vuot = np.where(T_long > tran + noi_K)[0]
        if len(vuot):
            loi.append("đường lỏng vượt Tm cao nhất (%.1f K) ở %d điểm x" % (max(tm_co), len(vuot)))
        trong_noi = np.where((T_long > tran) & (T_long <= tran + noi_K))[0] if noi_K > 0 else []
        if len(trong_noi):
            # câu không có ngoặc đơn: mẫu "(thứ tự A, B) …" của ghi_chu_song_ngu bắt tham lam tới dấu ngoặc đóng cuối
            co_noi.append("đường lỏng vượt Tm cao nhất %.1f K ở %d điểm x nhưng trong biên Tₘ dự đoán %.1f K"
                          % (max(tm_co), len(trong_noi), noi_K))
    for i, (t, h) in enumerate(zip(tm, hm)):
        if not t or not h:
            continue
        x_i = x1 if i == 0 else 1 - x1
        vung = x_i >= 0.9
        if not vung.any():
            continue
        nu = max(1, so_ion[1 - i])
        gioi_han = t - HE_SO_TAP_HOP * R * t * t / h * (1 - x_i[vung]) * nu - DUNG_SAI_TE_K
        thap = T_long[vung] < gioi_han
        if thap.any():
            loi.append("nhánh giàu cấu tử %d hạ điểm nóng chảy quá giới hạn tập hợp ở %d điểm" % (i + 1, int(thap.sum())))
    ra = {"kiem": bool(tm_co), "dat": not loi, "vi_pham": loi,
          "ghi_chu": "" if tm_co else "không có Tm cấu tử nào nên không kiểm được"}
    if noi_K > 0:
        ra["co_trong_bien_tm_du_doan"] = co_noi
    return ra


def tong_hop(ket_qua: Dict[str, dict]) -> dict:
    vi_pham = [k for k, v in ket_qua.items() if v.get("kiem") and not v.get("dat")]
    return {"trai_quy_luat_vat_ly": bool(vi_pham), "muc_vi_pham": vi_pham, "chi_tiet": ket_qua}
