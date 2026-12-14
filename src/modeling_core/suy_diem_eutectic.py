# -*- coding: utf-8 -*-
"""
suy_diem_eutectic.py  (03/09/2026)
===================================
Suy điểm eutectic từ mô hình nhiệt độ chuyển pha rắn lỏng.

VÌ SAO CẦN FILE NÀY
-------------------
Vòng rà 6 agent (03/09) chỉ ra một nhầm lẫn về bản chất vật lý: bộ dữ liệu
`te_true_*` được gọi là "nhiệt độ eutectic", nhưng 83 phần trăm số dòng mang
cờ giản đồ pha và 249 trên 425 hệ có nhiều giá trị khác nhau ứng với nhiều
thành phần. Điểm eutectic theo định nghĩa là DUY NHẤT cho một cặp chất, gồm
một nhiệt độ và một thành phần. Vậy thứ mô hình học được là ĐƯỜNG LIQUIDUS,
tức nhiệt độ chuyển pha rắn lỏng theo thành phần, còn eutectic chỉ là điểm
cực tiểu của đường cong đó.

CÁCH XỬ LÝ (phương án 3, đã chốt 03/09)
-----------------------------------------
Không đổi mô hình và không cắt dữ liệu. Giữ mô hình học đường liquidus như
hiện nay, rồi suy eutectic ở bước DÙNG mô hình: quét một lưới thành phần,
lấy điểm thấp nhất của đường cong dự đoán. Kết quả trả về là cặp giá trị
(nhiệt độ eutectic, thành phần eutectic), đúng thứ mà bài toán sàng lọc cần.

Ưu điểm so với việc lọc dữ liệu chỉ giữ điểm cực tiểu: giữ nguyên 2.412 dòng
huấn luyện thay vì tụt xuống khoảng 420 dòng, và cho thêm một đại lượng dự
đoán mới là thành phần eutectic.

HẠN CHẾ PHẢI KHAI KHI DÙNG
--------------------------
  1. Mô hình cây cho đường cong không trơn, nên vị trí cực tiểu nhạy hơn giá
     trị cực tiểu. Hàm dưới đây làm trơn bằng trung bình trượt trước khi lấy
     cực tiểu, và trả về cả độ rộng vùng đáy để biết cực tiểu có sắc nét không.
  2. Nếu cực tiểu rơi vào biên lưới thì đó là dấu hiệu đường cong chưa chạm
     đáy trong khoảng xét, kết quả bị đánh cờ và không nên dùng.
  3. Trong dữ liệu huấn luyện, 167 trên 420 hệ chỉ có một điểm đo nên không
     thể kiểm chứng eutectic trên chúng.

Cách dùng:
    from suy_diem_eutectic import suy_eutectic
    kq = suy_eutectic(model, smiles_hba, smiles_hbd, dung_feature)
"""
import numpy as np


def suy_eutectic(ham_du_doan, x_min=0.05, x_max=0.95, buoc=0.01, cua_so_tron=5):
    """Suy điểm eutectic từ một hàm dự đoán nhiệt độ theo thành phần.

    Tham số
    -------
    ham_du_doan : callable
        Nhận mảng x1 (phần mol cấu tử 1), trả mảng nhiệt độ dự đoán cùng độ dài.
        Bên gọi chịu trách nhiệm dựng đúng ma trận đặc trưng theo recipe winner.
    x_min, x_max, buoc : float
        Lưới thành phần để quét.
    cua_so_tron : int
        Số điểm của trung bình trượt làm trơn đường cong. Đặt 1 để tắt.

    Trả về dict
    -----------
    te_eutectic      nhiệt độ tại cực tiểu, đơn vị K
    x1_eutectic      thành phần cấu tử 1 tại cực tiểu
    cuc_tieu_o_bien  True nếu cực tiểu rơi vào hai đầu lưới, kết quả không đáng tin
    do_rong_day      độ rộng vùng có nhiệt độ trong khoảng 1 K quanh cực tiểu,
                     tính theo phần mol. Càng rộng thì vị trí cực tiểu càng ít
                     xác định, dù giá trị nhiệt độ vẫn dùng được.
    duong_cong       (x1, te) đã làm trơn, để vẽ hoặc kiểm tra lại
    """
    x = np.arange(x_min, x_max + 1e-9, buoc)
    te = np.asarray(ham_du_doan(x), dtype=float)
    if len(te) != len(x):
        raise ValueError("ham_du_doan tra ve so phan tu khac voi luoi x1")

    te_tron = te
    if cua_so_tron and cua_so_tron > 1:
        nhan = np.ones(cua_so_tron) / cua_so_tron
        te_tron = np.convolve(te, nhan, mode="same")
        # hai mép bị méo do tích chập, trả về giá trị gốc ở mép
        k = cua_so_tron // 2
        te_tron[:k] = te[:k]
        te_tron[-k:] = te[-k:] if k else te_tron[-k:]

    i = int(np.argmin(te_tron))
    te_min = float(te_tron[i])
    trong_1k = x[te_tron <= te_min + 1.0]
    do_rong = float(trong_1k.max() - trong_1k.min()) if len(trong_1k) else 0.0

    return {
        "te_eutectic": te_min,
        "x1_eutectic": float(x[i]),
        "cuc_tieu_o_bien": bool(i == 0 or i == len(x) - 1),
        "do_rong_day": do_rong,
        "duong_cong": (x, te_tron),
    }


def eutectic_quan_sat(df_he, cot_x1="x1", cot_te="target_value"):
    """Điểm eutectic QUAN SÁT ĐƯỢC của một hệ, dùng làm mốc đối chiếu.

    Trả về None nếu hệ có dưới 5 điểm hoặc cực tiểu rơi vào biên khoảng đo,
    vì khi đó dữ liệu chưa quét đủ để nói đã chạm đáy.
    """
    sub = df_he.dropna(subset=[cot_x1, cot_te]).sort_values(cot_x1)
    if len(sub) < 5:
        return None
    te = sub[cot_te].values
    i = int(np.argmin(te))
    if i == 0 or i == len(sub) - 1:
        return None
    return {"te_eutectic": float(te[i]), "x1_eutectic": float(sub[cot_x1].values[i]),
            "n_diem": len(sub)}
