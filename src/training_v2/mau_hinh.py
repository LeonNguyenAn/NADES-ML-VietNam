# -*- coding: utf-8 -*-
"""Màu, hình điểm và thang màu DÙNG CHUNG cho mọi hình của đề tài (15/10/2026).

Nguồn: `data/training_v2/TRUC_QUAN_HOA_DATA.md` mục 1, 2 (và phần 1 mục 4.1, 4.3). Bốn bộ dựng báo cáo nhánh
(`dung_bao_cao_nhanh.py`, `dung_bao_cao_du_lieu.py`, `dung_bao_cao_quy_trinh.py`, `dung_bao_cao_shap.py`) import từ đây; slide và
ứng dụng web dùng ĐÚNG các mã hex này (không chép mã khác). Đổi màu thì đổi ở đây và ghi vào `QUY_TAC_VIET_BAO_CAO_NHANH.md` mục 5.

Nguyên tắc (bài giảng CPS 563, ghi chú phần 1):
* Một tính chất giữ MỘT màu ở mọi hình (B4 tr.29, 42). Bốn màu lấy từ bảng Okabe–Ito, thiết kế cho người mù màu.
* Hình điểm đi kèm là BẮT BUỘC: Tₑ (L* 54,2) và độ tan CO₂ (L* 57,7) gần cùng độ sáng, bản in xám chỉ còn phân biệt bằng hình điểm
  (B4 tr.38–40).
* Nhấn một nhóm, phần còn lại để xám (B4 tr.37, B5 tr.29). Mô hình được chọn: dấu sao hoặc viền đen, không thêm màu thứ năm.
* Thang cho đại lượng một chiều (R², số đếm, trung vị): TUẦN TỰ, độ sáng tăng đều (cividis). Thang phân kỳ chỉ cho đại lượng có
  dấu mà dấu mang nghĩa (hệ số tương quan), khi đó số trong ô mang dấu để bản in xám vẫn đọc được.
* Màu dùng cho nghĩa khác (thuật toán, loại dòng dữ liệu, cấu hình NADES-Agent) không dùng lại bốn màu tính chất.

Mô-đun này không nằm trong `EN.FILE_MA_THEO_DOI` (không vào vân tay kết quả): đổi màu không làm lỗi thời kết quả lưới.
"""
from __future__ import annotations

# ---- Bốn tính chất (khoá nhánh như `cau_hinh.NHANH`) ----
# 20/11/2026 (chọn viridis, áp cả dự án): độ tan CO₂ từ
# lục lam Okabe–Ito #009E73 sang lục lam tươi #00B386 (L* khoảng 65, cách Tₑ 54 xa hơn; gần η 70 nên hình điểm vẫn bắt buộc).
# Poster HNKH15 đã in và slide đề cương đã bảo vệ giữ #009E73 (lưu trữ, không dựng lại).
MAU_TINH_CHAT = {"te": "#D55E00", "visc": "#E69F00", "cond": "#0072B2", "co2": "#00B386"}
TEN_MAU_TINH_CHAT = {"te": "đỏ son", "visc": "cam", "cond": "lam", "co2": "lục lam"}
DIEM_TINH_CHAT = {"te": "^", "visc": "o", "cond": "s", "co2": "D"}          # ký hiệu matplotlib
KY_HIEU_DIEM_TINH_CHAT = {"te": "▲", "visc": "●", "cond": "■", "co2": "◆"}  # để ghi trong chữ, chú giải

# ---- Xám ----
XAM_DAM = "#4D4D4D"        # chữ phụ, đường tham chiếu
XAM = "#9E9E9E"            # ứng viên không được nhấn, dữ liệu nền
XAM_NHAT = "#D0D0D0"       # nhóm phụ (dòng học phụ, nhóm ít dữ liệu)
XAM_RAT_NHAT = "#D4D4D4"   # điểm nền của tán xạ dày (dòng học phụ): nhạt hơn hẳn cam của η khi in xám
MAU_CHU = "#1A1A1A"
MAU_VACH_THAM_CHIEU = "#1A1A1A"   # vạch MAE chung, trần vòng lặp, vạch ngưỡng: đen, phân biệt bằng kiểu nét

# ---- Ô bản đồ nhiệt ----
THANG_TUAN_TU = "viridis"         # 20/11/2026 thay cividis (tác giả: tối quá); viridis cũng tuần tự, độ sáng tăng đều, an toàn mù màu
THANG_PHAN_KY = "coolwarm"        # chỉ cho hệ số tương quan, luôn kèm số có dấu trong ô
MAU_O_GACH, MAU_GACH, MAU_O_TRONG = "#F0F0F0", "#A8A8A8", "#E4E4E4"
MAU_GACH_THUA = "////"            # mẫu gạch cho ô R² âm, ô chỉ tham khảo, nhóm ít dữ liệu

# ---- Ba thuật toán (không trùng bốn màu tính chất; hình điểm và mẫu gạch để đọc được khi in xám) ----
MAU_THUAT_TOAN = {"catboost": "#1A1A1A", "xgb": "#CC79A7", "rf": "#56B4E9"}
DIEM_THUAT_TOAN = {"catboost": "P", "xgb": "X", "rf": "v"}
GACH_THUAT_TOAN = {"catboost": "", "xgb": "///", "rf": "..."}

# ---- Ứng viên khác trên hình nhiều đường hay nhiều chấm: xám khác độ đậm + hình điểm riêng ----
XAM_UNG_VIEN = ("#3C3C3C", "#6E6E6E", "#8F8F8F", "#5A5A5A", "#A3A3A3", "#7C7C7C", "#B4B4B4")
DIEM_UNG_VIEN = ("o", "s", "D", "v", "P", "X", "h")


def mau_tinh_chat(nhanh: str) -> str:
    """Màu của tính chất; nhánh lạ (không thuộc bốn tính chất) trả xám đậm."""
    return MAU_TINH_CHAT.get(nhanh, XAM_DAM)


def diem_tinh_chat(nhanh: str) -> str:
    return DIEM_TINH_CHAT.get(nhanh, "o")


def thang_cham_tren_nen_trang():
    """Thang tuần tự cho CHẤM vẽ trên nền trắng (biểu đồ đàn ong SHAP): cividis cắt bỏ 18 % đầu sáng, vì chấm vàng nhạt gần như
    biến mất trên nền trắng. Còn từ xanh thẫm (thấp) tới vàng sẫm (cao), độ sáng vẫn tăng đều nên bản in xám giữ thứ tự."""
    import numpy as _np
    import matplotlib.pyplot as _plt
    from matplotlib.colors import LinearSegmentedColormap
    # viridis (từ 20/11/2026): giữ tới 0,92, đầu vàng tươi vẫn thấy được trên nền trắng
    return LinearSegmentedColormap.from_list("tuan_tu_cham", _plt.get_cmap(THANG_TUAN_TU)(_np.linspace(0.0, 0.92, 256)))


# 21/10/2026: tông nóng cho hai hình của báo cáo SHAP.
THANG_AM = "YlOrRd"               # vàng → cam → đỏ sẫm, độ sáng giảm đều (tuần tự, không phải cầu vồng)
MAU_AM_CHINH = "#D94801"          # cột mô tả phân tử chính: cam đỏ
MAU_AM_PHU = "#FDE3A7"            # cột khối hỗ trợ: vàng nhạt, đi kèm viền VIEN_AM_PHU để tách khỏi nền trắng
VIEN_AM_PHU = "#A0522D"


def thang_am_cham():
    """Thang tông nóng cho CHẤM trên nền trắng (đàn ong SHAP): YlOrRd cắt bỏ 22 % đầu nhạt nhất, vì chấm vàng rất nhạt gần như biến
    mất trên nền trắng. Còn từ vàng (thấp) qua cam tới đỏ sẫm (cao), độ sáng giảm đều nên bản in xám giữ thứ tự (sáng là thấp)."""
    import numpy as _np
    import matplotlib.pyplot as _plt
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("ylorrd_cham", _plt.get_cmap(THANG_AM)(_np.linspace(0.22, 1.0, 256)))


def phong_hep(co_mac_dinh: float = 6.0):
    """(họ phông, cỡ) cho số trong ô hẹp: Arial cỡ +0,5 nếu máy có (hẹp hơn DejaVu Sans khoảng 15 %, chiều cao chữ thường ngang
    DejaVu Sans nhỏ hơn 0,5 cỡ), không thì DejaVu Sans cỡ mặc định."""
    from matplotlib import font_manager as _fm
    try:
        _fm.findfont(_fm.FontProperties(family="Arial"), fallback_to_default=False)
        return "Arial", co_mac_dinh + 0.5
    except ValueError:
        return "DejaVu Sans", co_mac_dinh
