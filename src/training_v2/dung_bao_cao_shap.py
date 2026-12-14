# -*- coding: utf-8 -*-
"""Dựng báo cáo SHAP cho MÔ HÌNH ĐƯỢC CHỌN của một nhánh (flow mới, 28 ứng viên).

⭐ QUY TẮC VIẾT + QUY TRÌNH SOÁT: `data/training_v2/QUY_TAC_VIET_BAO_CAO_NHANH.md` (mục 4.4).

MÔ HÌNH. Đọc từ `NADES_AGENT/CAU_HINH_WINNER.json` (khoá nhánh → "ten", "loai", "thanh_vien", "hieu_nang"): mô hình
được chọn theo luật HIỆN HÀNH (R² trung bình cao nhất trong 28 ứng viên, đã chốt 12/10/2026, `xuat_goi_winner.de_xuat_theo_luat`;
luật ban đầu `de_xuat_bac_thang_0710` chỉ để khai hậu kiểm). Tệp mô hình ở
`results/modeling_18model_v2/<nhánh>/<cấu hình>/MO_HINH_WINNER/` kèm `ke_khai.json`. Truyền `--thuat-toan/--nen` chỉ để
khẳng định; khác mô hình được chọn thì DỪNG (trang này luôn nói "mô hình được chọn").

MÔ HÌNH GHÉP E1 (từ 12/10/2026: Tₑ E1__morgan_only, η E1__rdkit_only_peoe). Ba thành viên XGBoost, CatBoost, rừng ngẫu nhiên học
trên CÙNG một biểu diễn nên cùng một ma trận X. Dự đoán ghép = trung bình cộng `predict` của ba thành viên (đúng như
`NADES_AGENT/nades_agent/goi_mo_hinh.du_doan`), nên SHAP ghép = trung bình cộng SHAP ba thành viên tính trên CÙNG các dòng, giá trị
cơ sở = trung bình ba giá trị cơ sở, và phép cộng vẫn đúng. Mọi chốt chặn của mô hình đơn áp cho TỪNG thành viên (kê khai, băm tệp,
vân tay, số chiều, best_iteration của XGBoost); thêm phép cộng của mô hình ghép và phép đối chiếu với `goi_mo_hinh.du_doan`.
E2 (18 mô hình đơn trên sáu biểu diễn, ma trận khác nhau) thì DỪNG.

MA TRẬN ĐẶC TRƯNG dựng lại bằng ĐÚNG `dac_trung.dung_dac_trung` (kể cả nền `khoi_ho_tro`: bỏ sáu khối vân tay Morgan và
không có 16 mô tả phân tử RDKit, giữ khối C, D, E, F).

CHỐT CHẶN (sai một cái là DỪNG, không ghi báo cáo):
  * kê khai khớp mô hình được chọn (cấu hình, tên), khớp tệp dữ liệu + băm + số dòng, khớp VÂN TAY hiện hành;
  * số nhãn = số cột X = số chiều kê khai = số đặc trưng mô hình nhận;
  * MỌI cột (không chỉ 25 hạng đầu) thuộc đúng một kiểu tên có nhãn tiếng Việt và có nghĩa; nhãn không trùng nhau;
  * vị trí cột đúng nghĩa: kiểm vài cột có thể tính lại (x1 = cột x1 của dữ liệu, x1·x2 = cột tích, áp suất…);
  * PHÉP CỘNG SHAP: giá trị cơ sở + Σ SHAP = dự đoán của chính mô hình (sai lệch ≤ 0,001 × độ lệch chuẩn mục tiêu), với mô
    hình ghép thì cho từng thành viên VÀ cho trung bình; dự đoán của mô hình phải trùng `goi_mo_hinh.du_doan` của NADES-Agent;
    ⚠ 06/10/2026: XGBoost dừng sớm LƯU cả các cây sau vòng tốt nhất; `predict` chỉ dùng tới vòng tốt nhất, còn
    TreeExplainer đọc MỌI cây. Không cắt thì SHAP giải thích một mô hình KHÁC (Tₑ: 247 cây thay vì 197, lệch tới
    6,9 K) mà hình vẫn vẽ ra bình thường. Nay cắt booster tại `best_iteration` và kiểm phép cộng.

THỜI GIAN. TreeExplainer chính xác trên rừng ngẫu nhiên sâu rất chậm (CO₂ `rf__morgan_rdkit`: ~1,7 giây một dòng). Bộ dựng
đo trên 5 dòng đầu của TỪNG thành viên rồi cộng để ước tổng; vượt `--tran-phut` mà không truyền `--mau` thì DỪNG. Lấy mẫu dòng ngẫu nhiên không lặp
lại, hạt giống cố định; báo cáo khai cỡ mẫu, lý do và kiểm độ vững của thứ hạng (hai nửa mẫu).

Chạy từ thư mục gốc DES_MPL, PYTHONUTF8=1:
    python src/training_v2/dung_bao_cao_shap.py --nhanh cond
    python src/training_v2/dung_bao_cao_shap.py --nhanh co2 --mau 600
    python src/training_v2/dung_bao_cao_shap.py --nhanh te   --mau N --tran-phut 40     # mô hình ghép E1, đo rồi chọn N
    python src/training_v2/dung_bao_cao_shap.py --nhanh visc --mau N --tran-phut 40
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re as _re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.ticker import FuncFormatter   # noqa: E402
import numpy as np                       # noqa: E402

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from src.training_v2 import cau_hinh as CH          # noqa: E402
from src.training_v2 import thuat_ngu_bao_cao as TNBC  # noqa: E402  (01/11/2026: lớp chuẩn thuật ngữ khi ghi HTML)
# Đơn vị HIỂN THỊ (07/10/2026, thống nhất với MUC_TIEU_HIEN của bộ tổng quan): cau_hinh ghi 'log1p(σ, mS/cm)', 'log₁₀(η, cP)'.
# `don_vi` KHÔNG vào vân tay (engine.bam_khai_bao_nhanh bỏ khoá này) nên đổi trong bộ nhớ là an toàn, không sửa cau_hinh.py khi lưới
# chạy. Bản gốc giữ ở DON_VI_GOC (khoá theo nhánh), KHÔNG thêm khoá mới vào CH.NHANH (khoá mới sẽ vào băm khai báo nhánh).
DON_VI_GOC = {_n: CH.NHANH[_n]["don_vi"] for _n in CH.NHANH}
# 15/10/2026 tối (soát hình): CO₂ hiển thị "ln x(CO₂)" thay "ln x_CO₂" (dấu gạch dưới là cách viết của mã).
for _n, _dv in (("cond", "ln(1 + σ)"), ("visc", "log₁₀ η"), ("co2", "ln x(CO₂)")):
    if _n in CH.NHANH and CH.NHANH[_n]["don_vi"] != _dv:
        CH.NHANH[_n] = dict(CH.NHANH[_n], don_vi=_dv)
from src.training_v2 import dac_trung as DT         # noqa: E402
from src.training_v2 import engine as EN            # noqa: E402
from src.training_v2 import mau_hinh as MH          # noqa: E402  (15/10/2026: màu chung của mọi hình)
from src.modeling_core.des_mpl_modeling import (    # noqa: E402
    build_feature_groups, DESCRIPTOR_NAMES, PEOE_FEATURE_NAMES,
)

TOP_N = 25
F_WINNER = GOC / "NADES_AGENT" / "CAU_HINH_WINNER.json"

TEN_THUAT_TOAN = {"catboost": "CatBoost", "xgb": "XGBoost", "rf": "Random Forest"}   # 01/11/2026: như đề cương V15 (trước "Rừng ngẫu nhiên")
TEN_NEN = {"morgan_only": "Morgan", "rdkit_only": "RDKit", "morgan_rdkit": "Morgan+RDKit",
           "khoi_ho_tro": "khối hỗ trợ"}

# Tên tệp THẬT của bốn báo cáo: nguồn duy nhất là `TEN_BAO_CAO` của bộ dựng tổng quan. Tệp đó đang được sửa song song,
# nên import gãy thì dùng bản chép dưới (giống hệt bản trên đĩa lúc viết).
_TEN_BAO_CAO_CHEP = {
    "co2": {"tq": "co2_solubility_18model_report.html", "db": "co2_database_report.html",
            "shap": "shap_report_co2.html", "qt": "co2_solubility_training_pipeline_report.html"},
    "te": {"tq": "te_true_18model_report.html", "db": "te_database_report.html",
           "shap": "shap_report_te_true.html", "qt": "te_training_pipeline_report.html"},
    "visc": {"tq": "viscosity_18model_report.html", "db": "viscosity_database_report.html",
             "shap": "shap_report_viscosity.html", "qt": "viscosity_training_pipeline_report.html"},
    "cond": {"tq": "conductivity_18model_report.html", "db": "conductivity_database_report.html",
             "shap": "shap_report_conductivity.html", "qt": "conductivity_training_pipeline_report.html"},
}
try:
    from src.training_v2.dung_bao_cao_nhanh import TEN_BAO_CAO   # noqa: E402
except Exception as _e:                                          # pragma: no cover
    print("⚠ không import được TEN_BAO_CAO từ dung_bao_cao_nhanh (%s: %s), dùng bản chép" % (type(_e).__name__, _e))
    TEN_BAO_CAO = _TEN_BAO_CAO_CHEP


# --------------------------------------------------------------------------------------------- số kiểu Việt
def vi(x, le=4):
    """Số kiểu Việt: phẩy thập phân, chấm hàng nghìn, dấu trừ U+2212."""
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    t = ("%%.%df" % le) % x
    nguyen, _, le_phan = t.partition(".")
    am = nguyen.startswith("-")
    nguyen = nguyen.lstrip("-")
    nhom = []
    while len(nguyen) > 3:
        nhom.insert(0, nguyen[-3:])
        nguyen = nguyen[:-3]
    nhom.insert(0, nguyen)
    ra = ".".join(nhom) + ("," + le_phan if le_phan else "")
    if am and set(ra) <= set("0.,"):
        am = False                        # không in "−0,0000"
    return ("−" if am else "") + ra


def vi_dau(x, le=4):
    """Số có dấu cộng khi dương (dùng cho hiệu số)."""
    return ("+" if x is not None and x == x and x > 0 else "") + vi(x, le)


def _bo_0(t):
    """08/10/2026 tối: bỏ số 0 thừa sau dấu phẩy (6,0 thành 6, 0,60 thành 0,6), quy tắc không số 0 thừa."""
    return t.rstrip("0").rstrip(",") if "," in t else t


def _so_nho(x) -> str:
    """12/10/2026: số dương có thể rất nhỏ (giây một dòng của thành viên nhanh): hai chữ số có nghĩa, bỏ số 0 thừa
    (0,0035 · 0,36 · 1,2 · 26), không in "0" cho một số khác 0."""
    x = float(x)
    if not x > 0:
        return "0"
    le = max(1, min(6, 1 - int(np.floor(np.log10(x)))))
    return _bo_0(vi(x, le))


def _nhan_so(v) -> str:
    """Nhãn trục qua `vi()` (không `%g`: dấu trừ U+002D, không nhóm hàng nghìn)."""
    if v == int(v):
        return vi(int(v), 0)
    t = ("%.6f" % abs(v)).rstrip("0")
    le = max(1, len(t.split(".")[1]))
    return vi(v, min(le, 4))


def le_theo_do_lon(m) -> int:
    """Số chữ số lẻ theo độ lớn (giống `so_le` của bộ tổng quan): < 10 → 4, < 1.000 → 2, còn lại 1."""
    m = abs(float(m))
    return 4 if m < 10 else (2 if m < 1000 else 1)


def anh_base64(fig) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode("ascii")


# --------------------------------------------------------------------------------------------- tên đặc trưng
def ten_dac_trung(nhanh: str, nen: str, peoe: bool) -> list:
    """Tên cho TỪNG CỘT, đúng thứ tự `dac_trung.dung_dac_trung` ghép.

    [khối mô đun lõi theo nền] + [đối ion và kích thước, 3 × (256 + 2)] + [lập thể, 3 × (32 + 3)]
    + [PEOE nếu bật] + [áp suất nếu nhánh có] + [x3², log1p x3 nếu có] + [Tm/ΔHfus 15 cột nếu có].
    Nền `rdkit_only` và `khoi_ho_tro` bỏ sáu khối vân tay đầu; chỉ `rdkit_only`, `morgan_rdkit` có 16 mô tả phân tử.
    """
    c = CH.NHANH[nhanh]
    co_rdkit = nen in ("rdkit_only", "morgan_rdkit")
    bo_van_tay = nen in ("rdkit_only", "khoi_ho_tro")
    nhom = build_feature_groups(
        n_bits=DT.N_BIT, include_rdkit_descriptors=co_rdkit,
        include_advanced_mixture_features=c["hon_hop_nang_cao"],
        include_role_aware=True)
    ten = [""] * max(int(g["end"]) for g in nhom)
    for g in nhom:
        a, b, n = int(g["start"]), int(g["end"]), str(g["name"])
        if b - a == 1:
            ten[a] = n
        elif n.endswith("_desc"):
            for i in range(a, b):
                ten[i] = "%s:%s" % (n, DESCRIPTOR_NAMES[i - a])
        else:
            for i in range(a, b):
                ten[i] = "%s[%d]" % (n, i - a)
    if bo_van_tay:
        ten = ten[6 * DT.N_BIT:]
    for idx in (1, 2, 3):
        ten += ["doi_ion%d[%d]" % (idx, i) for i in range(DT.N_BIT_DOI_ION)]
        ten += ["cau_tu%d_so_nguyen_tu_nang" % idx, "cau_tu%d_khoi_luong_phan_tu" % idx]
    for idx in (1, 2, 3):
        ten += ["lap_the%d[%d]" % (idx, i) for i in range(DT.N_BIT_LAP_THE)]
        ten += ["cau_tu%d_so_tam_R" % idx, "cau_tu%d_so_tam_S" % idx, "cau_tu%d_so_tam_chua_gan" % idx]
    if peoe:
        ten += list(PEOE_FEATURE_NAMES)
    if c["them_ap_suat"]:
        ten += ["ap_suat_bar"]
    if c["them_x3"]:
        ten += ["x3_binh_phuong", "log1p_x3"]
    if c.get("them_tm_hm"):
        from src.training_v2.khoi_tm_hm import TEN_COT as _TEN_TM
        ten += list(_TEN_TM)
    return ten


MO_TA_VI = {
    # 15/10/2026 tối (soát hình): một đại lượng một tên ở mọi khối: "logP", "TPSA" như DL5 của khối C2 (nghĩa ở mục 7).
    "MolecularWeight": "khối lượng phân tử", "MolLogP": "logP",
    "TPSA": "TPSA", "NumHDonors": "số nhóm cho H",
    "NumHAcceptors": "số nhóm nhận H", "RingCount": "số vòng",
    "NumRotatableBonds": "số liên kết quay tự do", "HeavyAtomCount": "số nguyên tử nặng",
    "NumHeteroatoms": "số dị tố", "C": "số nguyên tử C", "N": "số nguyên tử N",
    "O": "số nguyên tử O", "Cl": "số nguyên tử Cl", "Br": "số nguyên tử Br",
    "FormalCharge": "điện tích hình thức", "FractionCSP3": "tỉ lệ C lai hoá sp³",
}
VAI_TRO_VI = {"water": "nước", "organic_salt": "muối hữu cơ", "zwitterion": "lưỡng tính",
              "neutral": "trung hoà", "metal_complex": "phức kim loại"}
DL5 = {"mw": "khối lượng phân tử", "logp": "logP", "tpsa": "TPSA", "hbd": "số nhóm cho H",
       "hba": "số nhóm nhận H"}
CO_CAU_TU = {"is_ionic": "có thành phần ion", "is_salt_like": "dạng muối", "has_metal": "có kim loại",
             "is_multifragment": "nhiều mảnh", "is_zwitterion": "lưỡng tính",
             "is_quat_ammonium": "là amoni bậc bốn"}
THONG_KE = {"weighted_sum": "TB theo x", "max": "lớn nhất", "min": "nhỏ nhất", "range": "khoảng lớn − nhỏ"}
C2_CO_DINH = {
    "has_water": "Có nước", "water_fraction": "Phần mol nước",
    "ionic_component_count": "Số cấu tử có thành phần ion", "ionic_fraction": "Phần mol cấu tử có thành phần ion",
    "multifragment_component_count": "Số cấu tử nhiều mảnh",
    "multifragment_fraction": "Phần mol cấu tử nhiều mảnh",
    "metal_component_count": "Số cấu tử có kim loại", "metal_fraction": "Phần mol cấu tử có kim loại",
    "mix_any_metal": "Hệ có kim loại", "mix_any_salt_like": "Hệ có cấu tử dạng muối",
    "mix_any_multifragment": "Hệ có cấu tử nhiều mảnh",
    "mix_total_formal_charge_abs": "Tổng |điện tích hình thức|",
    "temp_water_interaction": "Nhiệt độ × phần mol nước",
    "temp_ionic_interaction": "Nhiệt độ × phần mol cấu tử có thành phần ion",
    # 13/10/2026: "cờ" → "chỉ báo" (THUAT_NGU: "cảnh báo"/"biến chỉ báo" thay "cờ")
    "binary_no_water_flag": "Chỉ báo hai cấu tử, không nước",
    "ternary_with_water_flag": "Chỉ báo ba cấu tử, có nước",
    "ternary_no_water_flag": "Chỉ báo ba cấu tử, không nước",
}
TM_VI = {"Tm": "Tm tinh khiết (K)", "co_Tm": "có Tm", "dHfus": "ΔHfus tinh khiết (kJ/mol)",
         "co_dHfus": "có ΔHfus"}

# Khối theo `GHI_CHU_BIEU_DIEN_DAC_TRUNG_LUAN_VAN.md` mục 2 (Bảng 1, "tên trình bày").
TEN_KHOI = {
    "A": "Vân tay Morgan (mô tả phân tử chính)",
    "B": "Mô tả phân tử lý hoá, 16 mô tả phân tử RDKit (mô tả phân tử chính)",
    "C1": "Cấp hỗn hợp: thành phần và vai trò",
    "C2": "Cấp hỗn hợp: tương tác hỗn hợp",
    "D": "Đối ion và kích thước",
    "E": "Lập thể",
    "F": "Riêng tính chất",
    "G": "Điện tích bề mặt PEOE_VSA (mô tả phân tử chính)",
}
TEN_KHOI_NGAN = {"A": "vân tay Morgan", "B": "mô tả phân tử RDKit", "C1": "thành phần và vai trò",
                 "C2": "tương tác hỗn hợp", "D": "đối ion và kích thước", "E": "lập thể", "F": "riêng tính chất",
                 "G": "PEOE_VSA"}
KHOI_PHAN_TU = ("A", "B", "G")

# (biểu thức, kiểu tên hiển thị, khối, nghĩa). Mỗi cột phải khớp ĐÚNG MỘT dòng — chốt chặn ở main().
_D5 = "(mw|logp|tpsa|hbd|hba)"
KIEU = [
    (r"component[123]_fp\[\d+\]$", "component<i>_fp[k]", "A",
     "Bit vân tay Morgan (bán kính 2, 2.048 bit) của mảnh chính cấu tử i. Số thứ tự k không mang nghĩa hoá học. Do "
     "băm, nhiều mảnh cấu trúc khác nhau có thể rơi chung một bit."),
    (r"mixture_fp\[\d+\]$", "mixture_fp[k]", "A",
     "Vân tay hỗn hợp: Σ x<sub>i</sub>·bit<sub>i</sub> trên các cấu tử, tức bit k lấy trọng số phần mol."),
    (r"mixture_fp_or\[\d+\]$", "mixture_fp_or[k]", "A",
     "Phép hợp OR: bằng 1 khi ít nhất một cấu tử có bit k."),
    (r"mixture_fp_count\[\d+\]$", "mixture_fp_count[k]", "A", "Số cấu tử có bit k (0 đến 3)."),
    (r"component[123]_desc:\w+$", "component<i>_desc:&lt;mô tả phân tử&gt;", "B",
     "Mô tả phân tử RDKit của mảnh chính cấu tử i (khối lượng phân tử, logP, TPSA, số nhóm cho và nhận H, số vòng, số nguyên "
     "tử C/N/O…). Với muối, mảnh chính là ion hữu cơ, còn đối ion nằm ở khối D. Cấu tử trống điền 0."),
    (r"mixture_desc:\w+$", "mixture_desc:&lt;mô tả phân tử&gt;", "B",
     "Trung bình theo phần mol Σ x<sub>i</sub>·d<sub>i</sub> của mô tả phân tử đó trên ba cấu tử. Năm đại lượng (khối lượng phân tử, "
     "logP, TPSA, số nhóm cho H, số nhóm nhận H) TRÙNG giá trị với mix_&lt;d&gt;_weighted_sum và &lt;d&gt;_mix."),
    (r"temperature_k$", "temperature_k", "C1", "Nhiệt độ của phép đo (K)."),
    (r"x[123]$", "x<i>", "C1",
     "Phần mol cấu tử i. Tổng các phần mol bằng 1 nên chúng phụ thuộc tuyến tính, không đọc riêng được một cột."),
    (r"is_(binary|ternary)$", "is_binary, is_ternary", "C1", "Biến chỉ báo 0/1: hệ hai cấu tử hay ba cấu tử."),
    (r"component[123]_role_(%s)$" % "|".join(VAI_TRO_VI), "component<i>_role_&lt;vai trò&gt;", "C1",
     "Mã một-nóng vai trò của cấu tử i (nước, muối hữu cơ, lưỡng tính, trung hoà, phức kim loại): 1 khi cấu tử i mang "
     "vai trò ghi trong tên."),
    (r"role_(%s)_fraction$" % "|".join(VAI_TRO_VI), "role_&lt;vai trò&gt;_fraction", "C1",
     "Tổng phần mol của các cấu tử mang vai trò đó."),
    (r"pair_role_(%s)__(%s)$" % ("|".join(VAI_TRO_VI), "|".join(VAI_TRO_VI)), "pair_role_&lt;a&gt;__&lt;b&gt;", "C1",
     "Σ x<sub>i</sub>·x<sub>j</sub> trên các cặp cấu tử có đúng cặp vai trò ghi trong tên (ví dụ muối hữu cơ + trung "
     "hoà). Bằng 0 khi hệ không có cặp vai trò đó, lớn nhất ở tỉ lệ 1:1."),
    (r"(has_water|water_fraction)$", "has_water, water_fraction", "C2", "Biến chỉ báo hệ có nước và phần mol nước."),
    (r"(ionic_component_count|ionic_fraction)$", "ionic_component_count, ionic_fraction", "C2",
     "Số cấu tử có thành phần ion (SMILES có điện tích) và tổng phần mol của chúng."),
    (r"component[123]_(%s)$" % "|".join(CO_CAU_TU), "component<i>_is_…, component<i>_has_metal", "C2",
     "Biến chỉ báo 0/1 loại của cấu tử i: có thành phần ion, dạng muối (nhiều mảnh, tổng điện tích 0), có kim loại, nhiều mảnh, lưỡng "
     "tính, amoni bậc bốn."),
    (r"(multifragment_component_count|multifragment_fraction|metal_component_count|metal_fraction|mix_any_metal|"
     r"mix_any_salt_like|mix_any_multifragment)$", "multifragment_…, metal_…, mix_any_…", "C2",
     "Số cấu tử, phần mol và biến chỉ báo có mặt trong cả hỗn hợp của cấu tử nhiều mảnh, có kim loại, dạng muối. Các cột kim loại "
     "luôn bằng 0 vì luật NP-like loại kim loại."),
    (r"mix_total_formal_charge_abs$", "mix_total_formal_charge_abs", "C2",
     "Tổng trị tuyệt đối điện tích hình thức của các cấu tử."),
    (r"sim_(12|13|23)$", "sim_ij", "C2", "Độ tương đồng Tanimoto vân tay Morgan giữa cấu tử i và cấu tử j."),
    (r"mix_hbond_balance_(12|13|23)$", "mix_hbond_balance_ij", "C2",
     "Cân bằng cho–nhận liên kết hydro giữa cấu tử i và j: nhận<sub>i</sub>·cho<sub>j</sub> + "
     "nhận<sub>j</sub>·cho<sub>i</sub> (số nhóm nhận nhân số nhóm cho, chéo nhau)."),
    (r"mix_%s_(weighted_sum|max|min|range)$" % _D5, "mix_&lt;d&gt;_weighted_sum / _max / _min / _range", "C2",
     "Thống kê hỗn hợp của năm mô tả phân tử chính (khối lượng phân tử, logP, TPSA, số nhóm cho H, số nhóm nhận H): "
     "trung bình theo phần mol, lớn nhất, nhỏ nhất và khoảng lớn − nhỏ. ⚠ Lớn nhất, nhỏ nhất lấy trên CẢ ba vị trí "
     "cấu tử, kể cả vị trí trống (mang 0): ở hệ hai cấu tử, “nhỏ nhất” của đại lượng luôn dương (khối lượng phân tử, "
     "TPSA) bằng 0 và “lớn nhất” của logP không bao giờ âm. Cột trung bình (weighted_sum) TRÙNG giá trị với &lt;d&gt;_mix và, ở nền "
     "có khối B, với mixture_desc:&lt;d&gt;."),
    (r"%s_absdiff_12$" % _D5, "&lt;d&gt;_absdiff_12", "C2",
     "|d<sub>1</sub> − d<sub>2</sub>|: chênh lệch của mô tả phân tử đó giữa cấu tử 1 và cấu tử 2 (vị trí HBA và HBD theo nhập liệu)."),
    (r"mix_logp_gap_(12|13|23)$", "mix_logp_gap_ij", "C2",
     "|logP<sub>i</sub> − logP<sub>j</sub>|·(x<sub>i</sub> + x<sub>j</sub>): chênh tính ưa dầu giữa hai cấu tử, "
     "lấy trọng số phần mol của cặp. Ở hệ hai cấu tử, cấu tử 3 trống có logP bằng 0 nên cột _13, _23 thành "
     "|logP<sub>i</sub>|·x<sub>i</sub>."),
    (r"%s_mix$" % _D5, "&lt;d&gt;_mix", "C2",
     "Trung bình theo phần mol của mô tả phân tử đó. TRÙNG giá trị với cột mix_&lt;d&gt;_weighted_sum và, ở nền có khối B, với "
     "mixture_desc:&lt;d&gt;, nên SHAP có thể chia công giữa các cột trùng."),
    (r"fraction_product_(12|13|23)$", "fraction_product_ij", "C2", "Tích phần mol x<sub>i</sub>·x<sub>j</sub>."),
    (r"temp_(water|ionic)_interaction$", "temp_water_interaction, temp_ionic_interaction", "C2",
     "Nhiệt độ nhân phần mol nước, nhiệt độ nhân phần mol cấu tử có thành phần ion."),
    (r"(binary_no_water|ternary_with_water|ternary_no_water)_flag$", "…_flag (loại hệ)", "C2",
     "Biến chỉ báo 0/1 loại hệ: hai cấu tử không nước, ba cấu tử có nước, ba cấu tử không nước."),
    (r"doi_ion[123]\[\d+\]$", "doi_ion<i>[k]", "D",
     "Bit vân tay Morgan 256 bit (bán kính 2), lấy OR trên các mảnh KHÔNG phải mảnh chính trong SMILES cấu tử i (đối "
     "ion, phân tử kết tinh). Nhờ khối này choline chloride khác choline bromide hay choline acetate."),
    (r"cau_tu[123]_(so_nguyen_tu_nang|khoi_luong_phan_tu)$", "cau_tu<i>_so_nguyen_tu_nang, …_khoi_luong_phan_tu", "D",
     "Số nguyên tử nặng và khối lượng phân tử chia 100 của mảnh chính cấu tử i, giúp phân biệt đồng đẳng mạch thẳng mà "
     "vân tay nhị phân không phân biệt."),
    (r"lap_the[123]\[\d+\]$", "lap_the<i>[k]", "E",
     "Bit vân tay Morgan 32 bit CÓ lập thể của cấu tử i, giúp phân biệt đồng phân lập thể (glucose với mannose) mà vân "
     "tay chính bỏ qua."),
    (r"cau_tu[123]_so_tam_(R|S|chua_gan)$", "cau_tu<i>_so_tam_R / _S / _chua_gan", "E",
     "Số tâm lập thể R, S và chưa gán của cấu tử i."),
    (r"ap_suat_bar$", "ap_suat_bar", "F", "Áp suất của phép đo (bar)."),
    (r"(x3_binh_phuong|log1p_x3)$", "x3_binh_phuong, log1p_x3", "F",
     "x<sub>3</sub>² và ln(1 + x<sub>3</sub>): hai biến đổi của phần mol cấu tử 3 (phần lớn là nước) để cây bắt được "
     "đường cong pha loãng."),
    (r"(Tm|dHfus)_cau_tu[123]$", "Tm_cau_tu<i>, dHfus_cau_tu<i>", "F",
     "Nhiệt độ nóng chảy Tm (K) và nhiệt nóng chảy ΔHfus (kJ/mol) của cấu tử i tinh khiết, tra bảng. Thiếu số thì điền 0 "
     "và biến chỉ báo tương ứng bằng 0."),
    (r"co_(Tm|dHfus)_cau_tu[123]$", "co_Tm_cau_tu<i>, co_dHfus_cau_tu<i>", "F",
     "Biến chỉ báo 0/1: cấu tử i có số Tm (hoặc ΔHfus) trong bảng tra hay không."),
    (r"(Tm|dHfus)_trung_binh_theo_x$", "Tm_trung_binh_theo_x, dHfus_trung_binh_theo_x", "F",
     "Trung bình Tm (hoặc ΔHfus) của các cấu tử, lấy trọng số phần mol. CHỈ tính khi mọi cấu tử có mặt đều có số "
     "(thiếu một là 0)."),
    (r"ty_le_x_co_Tm$", "ty_le_x_co_Tm", "F",
     "Phần của tổng phần mol thuộc các cấu tử đã biết Tm (1 là đủ, 0 là không cấu tử nào)."),
    (r"PEOE_VSA[12]_(HBA|HBD|mix)$", "PEOE_VSA1/2_HBA, _HBD, _mix", "G",
     "PEOE_VSA1 (diện tích bề mặt các nguyên tử có điện tích Gasteiger q &lt; −0,30) và PEOE_VSA2 (−0,30 ≤ q &lt; "
     "−0,25), đơn vị Å², của cấu tử 1 và cấu tử 2 (vị trí HBA và HBD theo nhập liệu) và trung bình theo phần mol trên cả ba cấu tử."),
]
# "<i>" trong tên hiển thị phải thoát thành &lt;i&gt; — để nguyên thì trình duyệt đọc thành thẻ in nghiêng
_KIEU_RE = [(_re.compile(k[0]), k[1].replace("<i>", "&lt;i&gt;")) + tuple(k[2:]) for k in KIEU]


def phan_loai(ten: str):
    """(kiểu tên hiển thị, khối, nghĩa) của một cột; None nếu không kiểu nào khớp; ValueError nếu khớp hơn một."""
    khop = [k for k in _KIEU_RE if k[0].match(ten)]
    if len(khop) > 1:
        raise ValueError("cột %s khớp %d kiểu tên: %s" % (ten, len(khop), [k[1] for k in khop]))
    return tuple(khop[0][1:]) if khop else None


def nhan_viet(ten: str):
    """Nhãn tiếng Việt ngắn cho một cột; None nếu chưa có (chốt chặn ở main())."""
    co_dinh = {"temperature_k": "Nhiệt độ (K)", "ap_suat_bar": "Áp suất (bar)",
               "is_binary": "Chỉ báo hệ hai cấu tử", "is_ternary": "Chỉ báo hệ ba cấu tử",
               "x3_binh_phuong": "Phần mol cấu tử 3, bình phương",
               "log1p_x3": "ln(1 + phần mol cấu tử 3)",
               "Tm_trung_binh_theo_x": "Tm trung bình theo phần mol",
               "dHfus_trung_binh_theo_x": "ΔHfus trung bình theo phần mol",
               "ty_le_x_co_Tm": "Tỉ lệ phần mol đã biết Tm"}
    co_dinh.update(C2_CO_DINH)
    if ten in co_dinh:
        return co_dinh[ten]
    m = _re.match(r"x([123])$", ten)
    if m:
        return "Phần mol cấu tử %s" % m.group(1)
    m = _re.match(r"component(\d)_fp\[(\d+)\]$", ten)
    if m:
        return "Cấu tử %s · bit Morgan %s" % m.groups()
    m = _re.match(r"mixture_fp(_or|_count)?\[(\d+)\]$", ten)
    if m:
        return "Hỗn hợp · bit Morgan %s (%s)" % (m.group(2), {None: "theo x", "_or": "OR",
                                                             "_count": "đếm"}[m.group(1)])
    m = _re.match(r"component(\d)_desc:(\w+)$", ten)
    if m and m.group(2) in MO_TA_VI:
        return "Cấu tử %s · %s" % (m.group(1), MO_TA_VI[m.group(2)])
    m = _re.match(r"mixture_desc:(\w+)$", ten)
    if m and m.group(1) in MO_TA_VI:
        # 15/10/2026 tối: năm đại lượng có ba bản sao (khối B, C2 trung bình, C2 cột lặp) mang CÙNG tên, khác nhau ở khối ghi trong
        # ngoặc, để người đọc thấy ngay đó là một đại lượng (trước: "diện tích bề mặt phân cực … có cột trùng" và "TPSA … cột lặp").
        return "Hỗn hợp · %s (TB theo x%s)" % (MO_TA_VI[m.group(1)], ", khối B" if m.group(1) in (
            "MolecularWeight", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors") else "")
    m = _re.match(r"component(\d)_role_(\w+)$", ten)
    if m and m.group(2) in VAI_TRO_VI:
        return "Cấu tử %s là %s" % (m.group(1), VAI_TRO_VI[m.group(2)])
    m = _re.match(r"role_(\w+)_fraction$", ten)
    if m and m.group(1) in VAI_TRO_VI:
        return "Phần mol vai trò %s" % VAI_TRO_VI[m.group(1)]
    m = _re.match(r"pair_role_(\w+?)__(\w+)$", ten)
    if m and m.group(1) in VAI_TRO_VI and m.group(2) in VAI_TRO_VI:
        return "Cặp vai trò %s + %s" % (VAI_TRO_VI[m.group(1)], VAI_TRO_VI[m.group(2)])
    m = _re.match(r"component(\d)_(%s)$" % "|".join(CO_CAU_TU), ten)
    if m:
        return "Cấu tử %s %s" % (m.group(1), CO_CAU_TU[m.group(2)])
    m = _re.match(r"sim_(\d)(\d)$", ten)
    if m:
        return "Tương đồng Tanimoto cấu tử %s–%s" % m.groups()
    m = _re.match(r"mix_hbond_balance_(\d)(\d)$", ten)
    if m:
        return "Cân bằng cho–nhận H cấu tử %s–%s" % m.groups()
    m = _re.match(r"mix_%s_(weighted_sum|max|min|range)$" % _D5, ten)
    if m:
        return "Hỗn hợp · %s (%s%s)" % (DL5[m.group(1)], THONG_KE[m.group(2)], ", khối C2" if m.group(2) == "weighted_sum" else "")
    m = _re.match(r"%s_absdiff_12$" % _D5, ten)
    if m:
        return "Chênh %s cấu tử 1–2" % DL5[m.group(1)]
    m = _re.match(r"mix_logp_gap_(\d)(\d)$", ten)
    if m:
        # 15/10/2026 tối: bỏ vế định nghĩa khi thiếu cấu tử 3 khỏi nhãn (nhãn dài kéo hẹp khung hình), nghĩa đủ ở mục 7.
        return "Chênh logP cấu tử %s–%s × (x%s + x%s)" % (m.group(1), m.group(2), m.group(1), m.group(2))
    m = _re.match(r"%s_mix$" % _D5, ten)
    if m:
        return "Hỗn hợp · %s (TB theo x, khối C2, cột lặp)" % DL5[m.group(1)]
    m = _re.match(r"fraction_product_(\d)(\d)$", ten)
    if m:
        return "Tích phần mol x%s·x%s" % m.groups()
    m = _re.match(r"doi_ion(\d)\[(\d+)\]$", ten)
    if m:
        return "Đối ion cấu tử %s · bit %s" % m.groups()
    m = _re.match(r"cau_tu(\d)_(so_nguyen_tu_nang|khoi_luong_phan_tu)$", ten)
    if m:
        return "Cấu tử %s · %s (khối D)" % (m.group(1), "số nguyên tử nặng" if m.group(2).startswith("so")
                                            else "khối lượng phân tử / 100")
    m = _re.match(r"lap_the(\d)\[(\d+)\]$", ten)
    if m:
        return "Cấu tử %s · bit lập thể %s" % m.groups()
    m = _re.match(r"cau_tu(\d)_so_tam_(R|S|chua_gan)$", ten)
    if m:
        return "Cấu tử %s · số tâm %s" % (m.group(1), {"R": "R", "S": "S",
                                                     "chua_gan": "lập thể chưa gán"}[m.group(2)])
    m = _re.match(r"(Tm|co_Tm|dHfus|co_dHfus)_cau_tu(\d)$", ten)
    if m:
        return "Cấu tử %s · %s" % (m.group(2), TM_VI[m.group(1)])
    m = _re.match(r"PEOE_VSA([12])_(HBA|HBD|mix)$", ten)
    if m:
        # 15/10/2026 tối: cùng khuôn với nhãn khác ("Cấu tử i · …", "Hỗn hợp · … (TB theo x)")
        return {"HBA": "Cấu tử 1 · PEOE_VSA%s", "HBD": "Cấu tử 2 · PEOE_VSA%s",
                "mix": "Hỗn hợp · PEOE_VSA%s (TB theo x)"}[m.group(2)] % m.group(1)
    return None


def kiem_vi_tri_cot(nhanh, df, X, ten) -> list:
    """Kiểm NGHĨA của vài cột tính lại được — lệch thứ tự cột thì số lượng vẫn khớp mà nhãn sai hết."""
    vt = {t: i for i, t in enumerate(ten)}
    loi = []

    def so(a, b, nhan, tol=1e-4):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape or not np.allclose(a, b, atol=tol, rtol=1e-5):
            loi.append("cột %s không khớp giá trị tính lại (lệch lớn nhất %s)"
                       % (nhan, np.nanmax(np.abs(a - b)) if a.shape == b.shape else "khác kích thước"))
    import pandas as pd
    for t in ("x1", "x2"):
        if t in vt:
            so(X[:, vt[t]], pd.to_numeric(df[t], errors="coerce").fillna(0).values, t)
    if "temperature_k" in vt and "temperature_k" in df.columns:
        so(X[:, vt["temperature_k"]], pd.to_numeric(df["temperature_k"], errors="coerce").values, "temperature_k", 1e-2)
    if "ap_suat_bar" in vt:
        so(X[:, vt["ap_suat_bar"]], pd.to_numeric(df["pressure_bar"], errors="coerce").values, "ap_suat_bar", 1e-3)
    if "x3_binh_phuong" in vt:
        so(X[:, vt["x3_binh_phuong"]], pd.to_numeric(df["x3"], errors="coerce").fillna(0).values ** 2, "x3_binh_phuong")
    if {"fraction_product_12", "x1", "x2"} <= set(vt):
        so(X[:, vt["fraction_product_12"]], X[:, vt["x1"]] * X[:, vt["x2"]], "fraction_product_12")
    if {"temp_water_interaction", "temperature_k", "water_fraction"} <= set(vt):
        so(X[:, vt["temp_water_interaction"]], X[:, vt["temperature_k"]] * X[:, vt["water_fraction"]],
           "temp_water_interaction", 1e-2)
    if {"mw_mix", "mix_mw_weighted_sum"} <= set(vt):
        so(X[:, vt["mw_mix"]], X[:, vt["mix_mw_weighted_sum"]], "mw_mix")
    for i in (1, 2, 3):
        a, b = "cau_tu%d_so_tam_R" % i, "lap_the%d[0]" % i
        if a in vt and b in vt and vt[a] != vt[b] + DT.N_BIT_LAP_THE:
            loi.append("khối lập thể cấu tử %d lệch vị trí" % i)
    return loi


# --------------------------------------------------------------------------------------------- mô hình
def doc_winner(nhanh: str) -> dict:
    """Mô hình được chọn từ CAU_HINH_WINNER.json. Nhận mô hình ĐƠN (một thành viên) hoặc mô hình ghép E1 (ba thuật toán trên CÙNG
    một biểu diễn, nên cùng một ma trận đặc trưng). Mô hình ghép E2 (18 mô hình đơn, ma trận đặc trưng khác nhau) thì DỪNG."""
    if not F_WINNER.exists():
        raise SystemExit("[DỪNG] chưa có %s" % F_WINNER)
    cw = json.loads(F_WINNER.read_text(encoding="utf-8")).get(nhanh)
    if not cw:
        raise SystemExit("[DỪNG] CAU_HINH_WINNER.json chưa có nhánh %s" % nhanh)
    if cw.get("tam"):
        raise SystemExit("[DỪNG] nhánh %s còn mô hình TẠM — không dựng báo cáo SHAP" % nhanh)
    tv = cw.get("thanh_vien") or []
    if cw.get("loai") == "don" and len(tv) == 1:
        return cw
    if cw.get("loai") == "ensemble" and str(cw.get("ten", "")).startswith("E1__"):
        nen_peoe = {(x.get("nen"), bool(x.get("peoe"))) for x in tv}
        tts = sorted(x.get("thuat_toan") for x in tv)
        if len(nen_peoe) == 1 and tts == sorted(CH.THUAT_TOAN):
            return cw
        raise SystemExit("[DỪNG] mô hình ghép %s của %s không đúng dạng E1 (thành viên %s, biểu diễn %s)"
                         % (cw.get("ten"), nhanh, tts, sorted(nen_peoe)))
    raise SystemExit("[DỪNG] mô hình được chọn của %s là %s (%s, %d thành viên). Bộ dựng chỉ giải thích mô hình đơn hoặc mô hình "
                     "ghép E1 (ba thuật toán trên cùng một biểu diễn, cùng ma trận đặc trưng). Mô hình ghép E2 trung bình 18 mô hình đơn "
                     "trên SÁU biểu diễn khác nhau, nên không có một ma trận đặc trưng chung để cộng SHAP: phải viết phần SHAP riêng "
                     "(ví dụ gộp theo khối đặc trưng) trước khi dựng." % (nhanh, cw.get("ten"), cw.get("loai"), len(tv)))


def nap_mo_hinh(kk: dict, thu_muc: Path):
    """(vật cho TreeExplainer, hàm dự đoán của CHÍNH mô hình, số đặc trưng mô hình nhận, mô tả cây)."""
    f = thu_muc / kk["file_mo_hinh"]
    if not f.exists():
        raise SystemExit("[DỪNG] không thấy tệp mô hình %s" % f)
    if EN._bam_file(f) != kk.get("bam_mo_hinh"):
        raise SystemExit("[DỪNG] băm tệp mô hình %s lệch kê khai" % f)
    tt = kk["cau_hinh"]["thuat_toan"]
    gc = kk.get("ghi_chu_huan_luyen") or {}
    if tt == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor()
        m.load_model(str(f))
        bst = m.get_booster()
        n_luu = int(bst.num_boosted_rounds())
        try:
            bi = int(m.best_iteration)
        except (AttributeError, TypeError, ValueError):
            bi = None
        if bi is not None and gc.get("vong_tot_nhat") is not None and bi != int(gc["vong_tot_nhat"]):
            raise SystemExit("[DỪNG] best_iteration %d của tệp ≠ vong_tot_nhat %s của kê khai" % (bi, gc["vong_tot_nhat"]))
        n_dung = bi + 1 if bi is not None else n_luu
        giai = bst[:n_dung] if n_dung < n_luu else bst
        mo_ta = {"n_cay_dung": n_dung, "n_cay_luu": n_luu}
        return giai, m.predict, int(bst.num_features()), mo_ta
    if tt == "catboost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor()
        m.load_model(str(f))
        return m, m.predict, int(len(m.feature_names_)), {"n_cay_dung": int(m.tree_count_), "n_cay_luu": int(m.tree_count_)}
    import joblib
    m = joblib.load(str(f))
    try:
        m.set_params(n_jobs=2)
    except Exception:
        pass
    sau = [e.tree_.max_depth for e in m.estimators_]
    la = [e.tree_.n_leaves for e in m.estimators_]
    return m, m.predict, int(m.n_features_in_), {"n_cay_dung": len(m.estimators_), "n_cay_luu": len(m.estimators_),
                                                 "sau_tb": float(np.mean(sau)), "sau_max": int(np.max(sau)),
                                                 "la_tb": float(np.mean(la))}


def tinh_shap_ghep(tv_ds, Xs, tran_giay, co_mau_tay, tol):
    """SHAP của MỘT hoặc nhiều mô hình cây trên CÙNG các dòng Xs (mô hình đơn: một thành viên; E1: ba thành viên).

    Đo 5 dòng đầu của TỪNG thành viên, cộng giây/dòng để ước tổng; vượt trần mà không có --mau thì DỪNG. Rồi tính từng thành viên theo
    khúc, KIỂM PHÉP CỘNG của chính thành viên đó (giá trị cơ sở + Σ SHAP = dự đoán của nó, ngưỡng `tol`), cộng dồn SHAP và bỏ ma trận
    của thành viên để giữ bộ nhớ. Trả SHAP trung bình cộng các thành viên (= SHAP của mô hình ghép, vì dự đoán ghép là trung bình
    cộng trên cùng ma trận đặc trưng; với một thành viên là chính SHAP của nó) và thông tin từng thành viên."""
    t_dau = time.time()
    n5 = min(5, len(Xs))
    dau = []
    for t in tv_ds:
        t0 = time.time()
        dau.append(np.asarray(t["gt"].shap_values(Xs[:n5], check_additivity=False), float))
        t["g1"] = (time.time() - t0) / n5
        print("  %s: đo trên %d điểm %.3f giây/điểm" % (t["ten"], n5, t["g1"]))
    g1 = sum(t["g1"] for t in tv_ds)
    uoc = g1 * len(Xs)
    print("  cộng %d thành viên: %.3f giây/điểm → ước %.1f phút cho %d điểm" % (len(tv_ds), g1, uoc / 60, len(Xs)))
    if uoc > tran_giay and not co_mau_tay:
        raise SystemExit("[DỪNG] ước %.1f phút > trần %.0f phút. Chạy lại với --mau N (N ≈ %d) và khai trong báo cáo."
                         % (uoc / 60, tran_giay / 60, max(50, int(tran_giay / g1 * 0.8))))
    tong = None
    for t, d in zip(tv_ds, dau):
        t0 = time.time()
        khuc = max(20, min(500, int(60 / max(t["g1"], 1e-4))))
        phan = [d]
        for a in range(n5, len(Xs), khuc):
            phan.append(np.asarray(t["gt"].shap_values(Xs[a:a + khuc], check_additivity=False), float))
            print("    %s %d/%d điểm, %.1f phút" % (t["ten"], min(a + khuc, len(Xs)), len(Xs), (time.time() - t_dau) / 60))
        S_k = np.vstack(phan)
        del phan
        if S_k.shape != Xs.shape:
            raise SystemExit("[DỪNG] ma trận SHAP %s của %s ≠ X %s" % (S_k.shape, t["ten"], Xs.shape))
        t["co_so"] = float(np.ravel(t["gt"].expected_value)[0])
        t["y_hat"] = np.asarray(t["du_doan"](Xs), float)
        t["sai_cong"] = float(np.max(np.abs(t["co_so"] + S_k.sum(axis=1) - t["y_hat"])))
        print("  %s phép cộng SHAP: lệch lớn nhất %.3g (ngưỡng %.3g)" % (t["ten"], t["sai_cong"], tol))
        if not t["sai_cong"] <= tol:
            raise SystemExit("[DỪNG] %s: giá trị cơ sở + Σ SHAP ≠ dự đoán của thành viên (lệch %.4g > %.4g): SHAP đang giải thích "
                             "một mô hình KHÁC" % (t["ten"], t["sai_cong"], tol))
        t["tb_abs"] = np.abs(S_k).mean(axis=0)
        t["giay"] = time.time() - t0 + t["g1"] * n5
        if tong is None:
            tong = S_k
        else:
            tong += S_k
            del S_k
    return tong / float(len(tv_ds)), time.time() - t_dau, g1


def xep_hang_ung_vien(nhanh: str, ten_chon: str):
    """Bảng 28 ứng viên, đề xuất theo luật HIỆN HÀNH (`de_xuat_theo_luat`, R² trung bình cao nhất) và đề xuất của luật ban đầu ưu tiên
    mô hình gọn (`de_xuat_bac_thang_0710`, chỉ để khai hậu kiểm) — DÙNG LẠI `NADES_AGENT/xuat_goi_winner.py`, không viết lại luật."""
    p = str(GOC / "NADES_AGENT")
    if p not in sys.path:
        sys.path.insert(0, p)
    import xuat_goi_winner as XG
    hang = XG.bang_xep_hang(nhanh, EN.KET_QUA)
    de_xuat, _ = XG.de_xuat_theo_luat(hang)
    de_xuat_cu, _ = XG.de_xuat_bac_thang_0710(hang)
    uv = [(t, l, s) for t, l, s in hang if l != "tham chiếu"]
    thieu = [t for t, _, s in uv if not s or s.get("r2_thuc_dung") is None]
    if thieu:
        raise SystemExit("[DỪNG] %d ứng viên chưa có số: %s" % (len(thieu), thieu[:5]))
    if de_xuat != ten_chon:
        raise SystemExit("[DỪNG] luật chọn đề xuất %s nhưng CAU_HINH_WINNER.json ghi %s — hỏi tác giả trước khi dựng"
                         % (de_xuat, ten_chon))
    dau = max(uv, key=lambda z: z[2]["r2_thuc_dung"])[0]
    if dau != de_xuat:
        raise SystemExit("[DỪNG] de_xuat_theo_luat (%s) không phải ứng viên R² trung bình cao nhất (%s) — luật đã đổi? sửa bộ dựng"
                         % (de_xuat, dau))
    return uv, de_xuat_cu, float(XG.NGUONG_BAC)


def doi_chieu_agent(nhanh, df, idx_con, y_ghep_con, X_con, nen, peoe, tol):
    """Dự đoán của mô hình (trung bình cộng các thành viên) phải TRÙNG hàm dự đoán thật của NADES-Agent
    (`NADES_AGENT/nades_agent/goi_mo_hinh.du_doan`, trung bình `predict` các thành viên), trên những dòng mà đặc trưng Agent dựng lại
    trùng X của báo cáo. Dòng có đặc trưng khác (Tₑ: Agent bổ sung Tm của chất ứng viên vào bảng Tm trong bộ nhớ; quy chiều cặp
    hai chiều tính theo tập dòng đưa vào) được đếm và khai, không so. Trả (số dòng so, lệch lớn nhất, số dòng khác đặc trưng)."""
    p = str(GOC / "NADES_AGENT")
    if p not in sys.path:
        sys.path.insert(0, p)
    from nades_agent import goi_mo_hinh as GM
    bang = df.iloc[idx_con].reset_index(drop=True)
    kq = GM.du_doan(nhanh, bang)
    X2, _ = DT.dung_dac_trung(nhanh, bang, nen, peoe)        # SAU du_doan: cùng bảng Tm Agent đã dùng
    GM._GOI.pop(nhanh, None)
    trung = np.all(np.isclose(X2, X_con, rtol=0, atol=1e-9), axis=1) if X2.shape == X_con.shape else np.zeros(len(idx_con), bool)
    if not trung.any():
        raise SystemExit("[DỪNG] không điểm nào có đặc trưng Agent dựng lại trùng X của báo cáo — không đối chiếu được")
    lech = float(np.max(np.abs(np.asarray(kq["y"], float)[trung] - y_ghep_con[trung])))
    if not lech <= tol:
        raise SystemExit("[DỪNG] dự đoán của mô hình trong báo cáo lệch hàm dự đoán của NADES-Agent %.4g > %.4g" % (lech, tol))
    return int(trung.sum()), lech, int((~trung).sum())


# --------------------------------------------------------------------------------------------- dựng
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhanh", required=True, choices=sorted(CH.NHANH))
    ap.add_argument("--thuat-toan", choices=["xgb", "catboost", "rf"],
                    help="chỉ để khẳng định (mô hình đơn); mặc định đọc NADES_AGENT/CAU_HINH_WINNER.json")
    ap.add_argument("--nen", choices=CH.NEN_DAC_TRUNG + ["khoi_ho_tro"])
    ap.add_argument("--peoe", action="store_true")
    ap.add_argument("--mau", type=int, default=0, help="số điểm tính SHAP, lấy ngẫu nhiên; 0 là dùng hết")
    ap.add_argument("--hat-giong", type=int, default=42)
    ap.add_argument("--tran-phut", type=float, default=20.0,
                    help="ước thời gian SHAP (cộng mọi thành viên) vượt trần này mà không truyền --mau thì dừng")
    args = ap.parse_args()
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    nhanh = args.nhanh
    c = CH.NHANH[nhanh]
    cw = doc_winner(nhanh)
    la_ghep = cw.get("loai") == "ensemble"
    ds_ch = [{"thuat_toan": t["thuat_toan"], "nen": t["nen"], "peoe": bool(t.get("peoe"))} for t in cw["thanh_vien"]]
    nen, peoe = ds_ch[0]["nen"], ds_ch[0]["peoe"]
    if la_ghep:
        ten_ch = cw["ten"]
        if ten_ch != "E1__" + nen + ("_peoe" if peoe else ""):
            raise SystemExit("[DỪNG] tên %s ≠ biểu diễn chung của thành viên %s%s" % (ten_ch, nen, "_peoe" if peoe else ""))
        thu_muc_tt = "ENSEMBLE__" + ten_ch
    else:
        ten_ch = CH.ten_cau_hinh(ds_ch[0])
        if ten_ch != cw["ten"]:
            raise SystemExit("[DỪNG] tên %s ≠ cấu hình thành viên %s" % (cw["ten"], ten_ch))
        thu_muc_tt = ten_ch
    if args.thuat_toan or args.nen or args.peoe:
        if la_ghep and args.thuat_toan:
            raise SystemExit("[DỪNG] mô hình được chọn %s là mô hình ghép ba thuật toán; --thuat-toan không áp dụng" % ten_ch)
        tay = {"thuat_toan": args.thuat_toan or ds_ch[0]["thuat_toan"], "nen": args.nen or nen, "peoe": bool(args.peoe)}
        if (tay["nen"], tay["peoe"]) != (nen, peoe) or (not la_ghep and tay != ds_ch[0]):
            raise SystemExit("[DỪNG] cấu hình truyền tay %s khác mô hình được chọn %s; báo cáo SHAP chỉ dựng cho mô "
                             "hình được chọn" % (CH.ten_cau_hinh(tay), ten_ch))
    print("=== BÁO CÁO SHAP | %s | %s ===" % (c["ten_hien"], ten_ch))

    # Kê khai TỪNG thành viên: đúng thư mục, đúng cấu hình
    TV = []
    for ch_, tv_ in zip(ds_ch, cw["thanh_vien"]):
        ten_k = CH.ten_cau_hinh(ch_)
        thu_muc = EN.KET_QUA / nhanh / ten_k / "MO_HINH_WINNER"
        if (GOC / tv_["thu_muc"]).resolve() != thu_muc.resolve():
            raise SystemExit("[DỪNG] thư mục thành viên %s ≠ %s" % (tv_["thu_muc"], thu_muc))
        f_ke_khai = thu_muc / "ke_khai.json"
        if not f_ke_khai.exists():
            raise SystemExit("[DỪNG] %s chưa có mô hình xuất. Chạy NADES_AGENT/xuat_goi_winner.py --nhanh <n> --chon <tên> trước."
                             % ten_k)
        kk_k = json.loads(f_ke_khai.read_text(encoding="utf-8"))
        if kk_k["cau_hinh"] != ch_ or kk_k["ten_cau_hinh"] != ten_k or kk_k["nhanh"] != nhanh:
            raise SystemExit("[DỪNG] kê khai %s/%s không phải thành viên %s của mô hình được chọn"
                             % (kk_k["nhanh"], kk_k["ten_cau_hinh"], ten_k))
        TV.append({"ch": ch_, "ten": ten_k, "tt": ch_["thuat_toan"], "thu_muc": thu_muc, "kk": kk_k, "tv": tv_})
    kk = TV[0]["kk"]            # dữ liệu, dòng học phụ, số hệ: chung cho mọi thành viên (kiểm từng thành viên ở dưới)
    tt = TV[0]["tt"] if not la_ghep else None

    t0 = time.time()
    df = DT.nap_du_lieu(nhanh)
    y = DT.muc_tieu(nhanh, df)
    hop_le = np.isfinite(y)
    df, y = df.loc[hop_le].reset_index(drop=True), y[hop_le]
    X, _meta = DT.dung_dac_trung(nhanh, df, nen, peoe)
    print("  dựng X %d × %d trong %.0f giây (một ma trận cho %d thành viên)" % (X.shape[0], X.shape[1], time.time() - t0, len(TV)))

    # ⭐ Chốt chặn dữ liệu + vân tay + số chiều, TỪNG thành viên
    f_tt = EN.KET_QUA / nhanh / thu_muc_tt / "tom_tat.json"
    tom = json.loads(f_tt.read_text(encoding="utf-8"))
    for t in TV:
        k_ = t["kk"]
        if k_["file_du_lieu"] != c["csv"].name or k_["bam_du_lieu"] != EN._bam_file(c["csv"]):
            raise SystemExit("[DỪNG] %s: tệp/băm dữ liệu LỆCH kê khai mô hình (%s, %s). Xuất lại mô hình trước."
                             % (t["ten"], k_["file_du_lieu"], k_["bam_du_lieu"]))
        if int(k_["n_dong"]) != len(df):
            raise SystemExit("[DỪNG] %s: số điểm %d ≠ kê khai %d" % (t["ten"], len(df), k_["n_dong"]))
        _vt_kk = k_.get("van_tay") or {}
        _vt_nay = json.loads(json.dumps(EN._sach_nan(EN._van_tay(nhanh, t["ch"], len(df), X.shape[1])), default=str))
        _lech = sorted(x for x in set(_vt_nay) | set(_vt_kk) if _vt_nay.get(x) != _vt_kk.get(x))
        if _lech:
            raise SystemExit("[DỪNG] %s: vân tay hiện hành LỆCH kê khai mô hình ở %s. Chạy lại lưới + xuất lại mô hình."
                             % (t["ten"], _lech))
        if la_ghep:
            # vân tay thành viên mà bộ tính mô hình ghép đã dùng khi chấm (tom_tat của mô hình ghép) cũng phải là vân tay hiện hành
            _vt_g = json.loads(json.dumps((((tom.get("chi_so") or {}).get("van_tay") or {}).get("thanh_vien") or {})
                                          .get(t["ten"]) or {}, default=str))
            _lg = sorted(x for x in ("phien_ban_ma", "bam_ma", "bam_khai_bao_chung", "bam_du_lieu", "file_du_lieu",
                                     "sieu_tham_so", "khai_bao_nhanh", "cau_hinh") if _vt_g.get(x) != _vt_nay.get(x))
            if _lg:
                raise SystemExit("[DỪNG] %s: vân tay thành viên ghi trong %s lệch vân tay hiện hành ở %s" % (t["ten"], f_tt, _lg))
        if int(k_["so_chieu_dac_trung"]) != X.shape[1]:
            raise SystemExit("[DỪNG] %s: kê khai %d chiều, X có %d" % (t["ten"], k_["so_chieu_dac_trung"], X.shape[1]))
    print("  ✅ %d thành viên: dữ liệu, băm, số điểm, vân tay, số chiều khớp kê khai" % len(TV))

    # ⭐ Chốt chặn nhãn: số lượng, kiểu, nhãn Việt, không trùng, vị trí
    ten = ten_dac_trung(nhanh, nen, peoe)
    print("  %d điểm, %d cột X, %d nhãn đặc trưng" % (len(df), X.shape[1], len(ten)))
    if len(ten) != X.shape[1]:
        raise SystemExit("[DỪNG] số nhãn %d / số cột X %d không khớp" % (len(ten), X.shape[1]))
    loai = [phan_loai(t) for t in ten]
    chua = [t for t, k in zip(ten, loai) if k is None]
    nhan = [nhan_viet(t) for t in ten]
    chua_nhan = [t for t, n in zip(ten, nhan) if not n]
    if chua or chua_nhan:
        raise SystemExit("[DỪNG] %d cột chưa có kiểu tên + nghĩa (%s), %d cột chưa có nhãn Việt (%s)"
                         % (len(chua), chua[:5], len(chua_nhan), chua_nhan[:5]))
    _trung = [n for n in set(nhan) if nhan.count(n) > 1] if len(set(nhan)) != len(nhan) else []
    if _trung:
        raise SystemExit("[DỪNG] nhãn Việt trùng nhau: %s" % _trung[:5])
    loi_vt = kiem_vi_tri_cot(nhanh, df, X, ten)
    if loi_vt:
        raise SystemExit("[DỪNG] vị trí cột sai nghĩa: %s" % loi_vt)
    khoi = np.array([k[1] for k in loai])
    print("  ✅ nhãn khớp số cột + kê khai; mọi cột có kiểu, nghĩa, nhãn Việt; vị trí cột đúng nghĩa")

    # Hiệu năng + luật chọn (dùng lại luật của NADES_AGENT)
    cs = tom["chi_so"]
    hn = cw.get("hieu_nang") or {}
    for k in ("r2_thuc_dung", "r2_nho_nhat", "n_phep_chia_thuc_dung"):
        if hn.get(k) is None or abs(float(hn[k]) - float(cs[k])) > 1e-12:
            raise SystemExit("[DỪNG] CAU_HINH_WINNER.json %s=%s ≠ tom_tat.json %s" % (k, hn.get(k), cs[k]))
    if hn.get("nguon") and (GOC / hn["nguon"]).resolve() != f_tt.resolve():
        raise SystemExit("[DỪNG] CAU_HINH_WINNER.json lấy hiệu năng từ %s, không phải %s" % (hn["nguon"], f_tt))
    uv, de_xuat_cu, nguong_cu = xep_hang_ung_vien(nhanh, ten_ch)
    n_uv = len(uv)
    # Mẫu số của R² nhỏ nhất: tính lại bằng ĐÚNG hàm của engine rồi đối chiếu tom_tat (lệch là dừng)
    _cs2 = EN.tinh_chi_so(nhanh, tom["theo_phep_chia"])
    if abs(_cs2["r2_thuc_dung"] - cs["r2_thuc_dung"]) > 1e-12 or abs(_cs2["r2_nho_nhat"] - cs["r2_nho_nhat"]) > 1e-12:
        raise SystemExit("[DỪNG] tính lại chỉ số từ theo_phep_chia lệch chi_so của tom_tat.json")
    nhom_cs = CH.nhom_chi_so(nhanh)
    _tq_dung = [p for p in nhom_cs["tong_quat"] if p not in _cs2["phep_chia_bi_loai_hoac_chua_chay"]]
    n_tq_td = sum(1 for p in _tq_dung if p in nhom_cs["thuc_dung"])
    n_tq_tani = sum(1 for p in _tq_dung if p in nhom_cs["tanimoto"])
    phep_nho = [p for p in _tq_dung if abs(tom["theo_phep_chia"][p]["r2_trung_binh"] - cs["r2_nho_nhat"]) < 1e-12]

    # Mô hình: nạp TỪNG thành viên (băm tệp, best_iteration, số đặc trưng)
    import shap
    for t in TV:
        giai, du_doan, n_feat_mh, mo_ta_cay = nap_mo_hinh(t["kk"], t["thu_muc"])
        if n_feat_mh != X.shape[1]:
            raise SystemExit("[DỪNG] %s nhận %d đặc trưng, X có %d" % (t["ten"], n_feat_mh, X.shape[1]))
        t.update(giai=giai, du_doan=du_doan, mo_ta_cay=mo_ta_cay, gt=shap.TreeExplainer(giai))
        print("  nạp %s/%s (%s), %d cây dùng" % (t["ten"], t["kk"]["file_mo_hinh"], TEN_THUAT_TOAN[t["tt"]],
                                                 mo_ta_cay["n_cay_dung"]))

    # Dòng tính SHAP (CÙNG một tập dòng cho mọi thành viên)
    n_dong = len(X)
    if args.mau and args.mau < n_dong:
        idx = np.sort(np.random.default_rng(args.hat_giong).choice(n_dong, args.mau, replace=False))
    else:
        idx = np.arange(n_dong)
    Xs = X[idx]
    la_mau = len(idx) < n_dong
    tol = 1e-3 * float(np.std(y))

    # ⭐ Đối chiếu với hàm dự đoán THẬT của NADES-Agent trước khi tính SHAP (dừng sớm nếu lệch)
    _n_con = min(200, len(idx))
    _y_con = np.mean([np.asarray(t["du_doan"](Xs[:_n_con]), float) for t in TV], axis=0)
    n_agent, lech_agent, n_agent_khac = doi_chieu_agent(nhanh, df, idx[:_n_con], _y_con, Xs[:_n_con], nen, peoe, tol)
    print("  ✅ dự đoán (trung bình %d thành viên) trùng goi_mo_hinh.du_doan của NADES-Agent trên %d điểm, lệch lớn nhất %.3g; "
          "%d điểm Agent dựng đặc trưng khác nên không so" % (len(TV), n_agent, lech_agent, n_agent_khac))

    print("  tính SHAP trên %d điểm, %d thành viên..." % (len(Xs), len(TV)))
    S, giay_shap, giay_dong = tinh_shap_ghep(TV, Xs, args.tran_phut * 60, bool(args.mau), tol)
    if S.shape != Xs.shape:
        raise SystemExit("[DỪNG] ma trận SHAP %s ≠ X %s" % (S.shape, Xs.shape))
    co_so = float(np.mean([t["co_so"] for t in TV]))
    y_ghep = np.mean([t["y_hat"] for t in TV], axis=0)
    sai_cong = float(np.max(np.abs(co_so + S.sum(axis=1) - y_ghep)))
    print("  phép cộng SHAP%s: lệch lớn nhất %.3g (ngưỡng %.3g)" % (" của mô hình ghép" if la_ghep else "", sai_cong, tol))
    if not sai_cong <= tol:
        raise SystemExit("[DỪNG] giá trị cơ sở + Σ SHAP ≠ dự đoán của mô hình (lệch %.4g > %.4g): SHAP đang giải thích "
                         "một mô hình KHÁC mô hình được chọn" % (sai_cong, tol))

    don_vi = c["don_vi"]
    tb = np.abs(S).mean(axis=0)
    thu_tu = np.argsort(-tb)[:TOP_N]
    le_s = 4 if tb[thu_tu[0]] < 1 else (3 if tb[thu_tu[0]] < 10 else 2)
    print("\n  %d đặc trưng mạnh nhất%s:" % (TOP_N, " (mô hình ghép)" if la_ghep else ""))
    for r, i in enumerate(thu_tu[:10], 1):
        print("    %2d. %-42s |SHAP| trung bình %.5f" % (r, ten[i], tb[i]))

    _bd = TEN_NEN.get(nen, nen) + ("+PEOE" if peoe else "")

    def _tt_thuong(t_):
        """Tên thuật toán giữa câu: "rừng ngẫu nhiên" viết thường, CatBoost, XGBoost giữ nguyên (tên riêng)."""
        s_ = TEN_THUAT_TOAN[t_]
        return s_[:1].lower() + s_[1:] if s_.startswith("Rừng") else s_

    if la_ghep:
        ten_dep = "mô hình ghép E1 %s" % _bd
        ten_dep_hinh = "Mô hình ghép E1 %s (%s)" % (_bd, ", ".join(TEN_THUAT_TOAN[t["tt"]] for t in TV))
    else:
        ten_dep = "%s %s" % (TEN_THUAT_TOAN[tt], _bd)
        ten_dep_hinh = ten_dep
    chu_mau = " (%s điểm mẫu)" % vi(len(Xs), 0) if la_mau else ""
    # 15/10/2026 tối (soát hình): hai hình cùng một khuôn tiêu đề. Dòng 1 tính chất, mô hình, cỡ mẫu; dòng 2 thành viên (mô hình
    # ghép); dòng cuối nội dung hình. Sau dấu phẩy viết thường ("mô hình ghép", "rừng ngẫu nhiên").
    _dong_tieu_de = ["%s, %s%s" % (c["ten_hien"], ("mô hình ghép E1 %s" % _bd) if la_ghep
                                    else "%s %s" % (_tt_thuong(tt), _bd), chu_mau)]
    if la_ghep:
        _dong_tieu_de.append("thành viên: " + ", ".join(_tt_thuong(t["tt"]) for t in TV))

    # --- Hình cột
    # 15/10/2026 (TRUC_QUAN_HOA_DATA.md phần 1 mục 4.4, phần 2 mục 4.4): cột ngang theo |SHAP| trung bình, màu theo
    # KHỐI: mô tả phân tử chính (A, B, G) mang màu tính chất, khối hỗ trợ (C1, C2, D, E, F) xám (nhấn một nhóm, còn lại xám).
    # Mã khối ghi cạnh số trên từng cột, nên bản in xám vẫn đọc được khối.
    from matplotlib.patches import Patch
    _tt_nguoc = list(thu_tu)[::-1]
    # 21/10/2026 (tác giả: tông đỏ, cam, vàng cho hình SHAP): mô tả phân tử chính cam đỏ `MH.MAU_AM_CHINH`, khối hỗ trợ vàng nhạt
    # `MH.MAU_AM_PHU` viền nâu `MH.VIEN_AM_PHU`. Hai màu cách xa nhau về độ sáng nên bản in xám vẫn tách được hai nhóm.
    _xam_kh = MH.MAU_AM_PHU
    _mau_cot = [MH.MAU_AM_CHINH if khoi[i] in KHOI_PHAN_TU else _xam_kh for i in _tt_nguoc]
    _vien_cot = [MH.MAU_AM_CHINH if khoi[i] in KHOI_PHAN_TU else MH.VIEN_AM_PHU for i in _tt_nguoc]
    fig, ax = plt.subplots(figsize=(9.7, 8.4))
    ax.barh([nhan[i] for i in _tt_nguoc], tb[_tt_nguoc], color=_mau_cot, edgecolor=_vien_cot, linewidth=0.7)
    # 15/10 tối: cột đầu dài hơn ba lần cột thứ hai (Tₑ 36,85 so với 4,2) thì cắt ở mép phải, có dấu gãy và số thật, để 24 cột
    # còn lại không thành vệt mỏng mất màu khối.
    _i0, _i1 = thu_tu[0], thu_tu[1]
    cot_cat = bool(tb[_i1] > 0 and tb[_i0] > 3 * tb[_i1])
    _ti_cot = float(tb[_i0] / tb[_i1]) if tb[_i1] > 0 else None      # 30/10/2026 (mục H): tỉ lệ thật cho câu chú giải
    _xmax = float(tb[_i1]) * 1.6 if cot_cat else float(tb[thu_tu].max()) * 1.25
    for _y, i in enumerate(_tt_nguoc):
        _s = vi(float(tb[i]), le_s)
        _s = _s.rstrip("0").rstrip(",") if "," in _s else _s
        if cot_cat and i == _i0:
            _xg = _xmax * 0.80
            # dấu gãy: dải trắng chéo viền hai vạch xám đậm, thấy được cả trên cột màu lẫn cột xám nhạt
            _d = 0.012 * _xmax
            ax.plot([_xg - _d, _xg + _d], [_y - 0.5, _y + 0.5], color="white", lw=5, zorder=4, solid_capstyle="butt")
            for _dx in (-0.007 * _xmax, 0.007 * _xmax):
                ax.plot([_xg + _dx - _d, _xg + _dx + _d], [_y - 0.5, _y + 0.5], color=MH.XAM_DAM, lw=1.0, zorder=4)
            ax.text(_xmax * 0.985, _y, "%s · %s, cột bị cắt" % (_s, khoi[i]), va="center", ha="right", fontsize=9,
                    color="#1A1A1A", zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.2))
            continue
        ax.text(tb[i], _y, "  %s · %s" % (_s, khoi[i]), va="center", fontsize=9, color="#333")
    _co_kh = sorted({khoi[i] for i in thu_tu if khoi[i] not in KHOI_PHAN_TU}, key=list(TEN_KHOI).index)
    _co_pt = sorted({khoi[i] for i in thu_tu if khoi[i] in KHOI_PHAN_TU}, key=list(TEN_KHOI).index)
    _tay = ([Patch(facecolor=MH.MAU_AM_CHINH, edgecolor=MH.MAU_AM_CHINH, linewidth=0.7,
                   label="mô tả phân tử chính (khối %s)" % ", ".join(_co_pt))] if _co_pt else []) \
        + ([Patch(facecolor=_xam_kh, edgecolor=MH.VIEN_AM_PHU, linewidth=0.7, label="khối hỗ trợ (khối %s)" % ", ".join(_co_kh))]
           if _co_kh else [])
    ax.legend(handles=_tay, loc="lower right", fontsize=9, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")
    ax.set_xlim(0, _xmax)
    ax.tick_params(axis="y", labelsize=10)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_xlabel("|SHAP| trung bình  (%s)" % don_vi, fontsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _nhan_so(v)))
    ax.set_title("\n".join(_dong_tieu_de + ["%d đặc trưng ảnh hưởng mạnh nhất" % TOP_N]), fontsize=11)
    # Ảnh không rộng quá khung báo cáo (QUY_TAC mục 5: ≤ 1.216 px = 9,7 in × 125 dpi sau khi cắt sát): nhãn dài kéo ảnh rộng ra
    # nên thu chiều ngang, lặp vì vùng cắt sát không co tuyến tính theo khổ hình.
    def _co_hinh():
        for _ in range(6):
            fig.canvas.draw()
            _bb = fig.get_tightbbox(fig.canvas.get_renderer())
            if _bb.width <= 9.48:   # cộng lề 0,1 in mỗi bên khi lưu bbox_inches="tight" → ≤ 9,7 in
                break
            fig.set_size_inches(max(4.0, fig.get_size_inches()[0] - (_bb.width - 9.45)), fig.get_size_inches()[1])
        return _bb.width
    _co_hinh()
    anh_cot = anh_base64(fig)

    # --- Hình đàn ong
    plt.figure()
    # 15/10/2026: thang màu của giá trị đặc trưng đổi từ đỏ, xanh mặc định của thư viện (hai đầu gần cùng độ sáng, in xám mất
    # chiều) sang thang tuần tự. 21/10/2026 (tác giả: tông đỏ, cam, vàng): `MH.thang_am_cham()`, vàng là thấp, đỏ sẫm là cao.
    # 15/10 tối (soát hình): nhãn dài ngắt hai dòng và khung dữ liệu nới rộng theo bề rộng nhãn thật (trước: khung chỉ 15 % bề
    # ngang ảnh, chấm chồng kín).
    import textwrap as _tw

    def _ngat(s_):
        """Nhãn dài hơn 36 ký tự ngắt trước dấu mở ngoặc (giữ cụm trong ngoặc liền nhau), không thì ngắt theo từ."""
        if len(s_) <= 36:
            return s_
        if " (" in s_ and len(s_.split(" (", 1)[0]) <= 40:
            a_, b_ = s_.split(" (", 1)
            return a_ + "\n(" + b_
        return _tw.fill(s_, 36)

    # 02/11/2026 (quyết định của đề tài): summary_plot rắc chấm theo trục dọc và xáo thứ tự vẽ bằng `np.random`
    # toàn cục, không nhận hạt giống, nên mỗi lần dựng hình lệch dưới 1 % điểm ảnh dù giá trị SHAP như nhau. Đặt hạt giống của báo
    # cáo ngay trước khi vẽ để dựng lại ra đúng cùng ảnh (thử ở `results/con_so_bao_cao_0211/thu_hat_giong_dan_ong.py`).
    np.random.seed(args.hat_giong)
    shap.summary_plot(S[:, thu_tu], Xs[:, thu_tu], feature_names=[_ngat(nhan[i]) for i in thu_tu], show=False,
                      max_display=TOP_N, plot_size=(9.7, 11.5), cmap=MH.thang_am_cham())
    _fg = plt.gcf()
    _ax = _fg.axes[0]
    _ax.set_xlabel("Giá trị SHAP  (%s)" % don_vi, fontsize=11)
    _ax.tick_params(axis="y", labelsize=10.5)
    _ax.tick_params(axis="x", labelsize=9.5)
    _ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _nhan_so(v)))
    for _yl in _ax.get_yticklabels():
        _yl.set_linespacing(1.0)
    _fg.suptitle("\n".join(_dong_tieu_de + ["Chiều và độ lớn của %d đặc trưng mạnh nhất" % TOP_N]), fontsize=11, y=1.035)
    for _a in _fg.axes[1:]:          # thanh màu: thư viện vẽ cứng High/Low
        _a.set_ylabel("Giá trị của đặc trưng", fontsize=10.5)
        _a.set_yticklabels(["Thấp", "Cao"], fontsize=10)
    _fg.canvas.draw()
    _w_nhan = max(t_.get_window_extent(_fg.canvas.get_renderer()).width for t_ in _ax.get_yticklabels()) / _fg.dpi
    _W = _fg.get_size_inches()[0]
    _trai = min(0.55, (_w_nhan + 0.3) / _W)
    _p = _ax.get_position()
    _ax.set_position([_trai, _p.y0, 0.83 - _trai, _p.height])
    for _a in _fg.axes[1:]:
        _pc = _a.get_position()
        _a.set_position([0.85, _pc.y0, _pc.width, _pc.height])
    anh_ong = anh_base64(_fg)

    # --- Câu mục 2
    i0, i1 = thu_tu[0], thu_tu[1]
    ty_le = tb[i0] / tb[i1] if tb[i1] else float("nan")
    dem_khoi_top = {}
    for i in thu_tu:
        dem_khoi_top[khoi[i]] = dem_khoi_top.get(khoi[i], 0) + 1
    chia_top = ", ".join("%d thuộc khối %s (%s)" % (dem_khoi_top[k], k, TEN_KHOI_NGAN[k])
                         for k in sorted(dem_khoi_top, key=lambda z: (-dem_khoi_top[z], z)))
    cau_so = ("Đặc trưng mạnh nhất là <b>%s</b> (<code>%s</code>) với |SHAP| trung bình %s %s, %s đặc trưng đứng thứ "
              "hai <b>%s</b> (<code>%s</code>, %s %s). Trong %d đặc trưng dẫn đầu: %s."
              % (nhan[i0], ten[i0], _bo_0(vi(tb[i0], le_s)), don_vi,
                 ("gấp %s lần" % _bo_0(vi(ty_le, 2))) if ty_le >= 1.05 else "xấp xỉ",
                 nhan[i1], ten[i1], _bo_0(vi(tb[i1], le_s)), don_vi, TOP_N, chia_top))
    if la_ghep:
        cau_so += (" Số ở đây là của <b>mô hình ghép</b>: SHAP mỗi điểm là trung bình cộng SHAP của %d thành viên. Độ lớn theo "
                   "từng thành viên ở mục 5." % len(TV))

    # --- Mục 3: theo khối. Đóng góp của cả khối cho một dòng = Σ SHAP các cột của khối (SHAP cộng được);
    #     lấy trị tuyệt đối rồi trung bình trên các dòng.
    hang_khoi = []
    for k in TEN_KHOI:
        mk = khoi == k
        if not mk.any():
            continue
        dong_gop = np.abs(S[:, mk].sum(axis=1)).mean()
        hang_khoi.append((k, int(mk.sum()), int((np.abs(S[:, mk]).max(axis=0) > 0).sum()), float(dong_gop),
                          int(sum(1 for i in thu_tu if khoi[i] == k))))
    tong_k = sum(h[3] for h in hang_khoi) or float("nan")
    hang_khoi.sort(key=lambda h: -h[3])
    bang_khoi = "".join(
        "<tr><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
        % (k, TEN_KHOI[k], vi(n, 0), vi(n_dung, 0), vi(dg, le_s), vi(100 * dg / tong_k, 1), vi(n_top, 0))
        for k, n, n_dung, dg, n_top in hang_khoi)
    co_phan_tu = [h for h in hang_khoi if h[0] in KHOI_PHAN_TU]
    pt_phan_tu = 100 * sum(h[3] for h in co_phan_tu) / tong_k if co_phan_tu else 0.0
    k_dau = hang_khoi[0]
    cau_khoi = ("Khối đóng góp lớn nhất là <b>%s, %s</b>: %s %% tổng đóng góp theo khối, với %s trên %s cột có |SHAP| "
                "khác 0 ở ít nhất một điểm. " % (k_dau[0], TEN_KHOI[k_dau[0]], vi(100 * k_dau[3] / tong_k, 1),
                                                   vi(k_dau[2], 0), vi(k_dau[1], 0)))
    if len(co_phan_tu) == 1:
        cau_khoi += ("Khối mô tả phân tử chính duy nhất của biểu diễn này là %s, chiếm <b>%s %%</b>, còn %s %% "
                     "thuộc khối hỗ trợ." % (co_phan_tu[0][0], vi(pt_phan_tu, 1), vi(100 - pt_phan_tu, 1)))
    elif co_phan_tu:
        cau_khoi += ("Các khối mô tả phân tử chính (%s) gộp lại chiếm <b>%s %%</b>, còn %s %% thuộc khối hỗ trợ."
                     % (", ".join(h[0] for h in co_phan_tu), vi(pt_phan_tu, 1), vi(100 - pt_phan_tu, 1)))
    else:
        cau_khoi += ("Biểu diễn này <b>không có</b> khối mô tả phân tử chính (A vân tay Morgan, B mô tả phân tử RDKit, G "
                     "PEOE_VSA): toàn bộ đóng góp thuộc khối hỗ trợ.")
    # ΔR² ngoài mẫu đặt NGAY cạnh (nguyên tắc 10): SHAP trong mẫu nói mô hình dựa vào đâu, không nói khối đó giúp
    # dự đoán chất chưa gặp bao nhiêu.
    cau_delta = ""
    f_delta = EN.KET_QUA / nhanh / "DELTA_R2_HAI_BAC.json"
    if f_delta.exists():
        _dd = json.loads(f_delta.read_text(encoding="utf-8"))
        if la_ghep:
            # Mô hình ghép không có phép so "cùng thuật toán"; lấy dòng tốt nhất với tốt nhất khi ứng viên tốt nhất có mô tả phân
            # tử chính là chính nó, kèm bậc 2 cùng thuật toán của từng thành viên.
            _tn = _dd.get("tot_nhat_voi_tot_nhat") or {}
            _b = ((_tn.get("theo_nhom") or {}).get("thuc_dung") or {}) if _tn.get("ung_vien") == ten_ch else {}
            _tv_b2 = []
            for t in TV:
                _x = (((((_dd.get("cung_thuat_toan") or {}).get(t["tt"]) or {}).get("bieu_dien") or {}).get(t["ten"]) or {})
                      .get("bac_2") or {}).get("thuc_dung")
                if _x:
                    _tv_b2.append("%s %s (dương ở %s trên %s phép)" % (TEN_THUAT_TOAN[t["tt"]], vi_dau(_x["d_tb"]),
                                                                     vi(_x["hon"], 0), vi(_x["n"], 0)))
            if _b:
                # 30/10/2026 (tác giả, quét lượt 4-6, mục A): mô hình ghép so với một mô hình đơn chỉ dùng khối hỗ trợ, nên ΔR² lên
                # bậc ba gồm cả phần lợi do lấy trung bình. Bỏ cụm “phép đo đúng”, khai như báo cáo quy trình, dẫn phép so cùng
                # thuật toán của từng thành viên ở câu sau.
                _gom = ("%s thuật toán trên cùng một biểu diễn" % {2: "hai", 3: "ba", 4: "bốn"}.get(len(TV), vi(len(TV), 0))
                        if str(ten_ch).startswith("E1__") else "%s mô hình đơn" % vi(len(TV), 0))
                cau_delta = ("Ngoài mẫu, trên <b>%s</b> phép giữ riêng chất theo vai, mô hình ghép này hơn mô hình chỉ dùng khối hỗ trợ có "
                             "R² trung bình cao nhất (<code>%s__khoi_ho_tro</code>) <b>%s</b> R² trung bình (từ %s lên %s, hơn ở %s trên %s phép). "
                             "Đây là ΔR² lên bậc ba (so mô hình có R² trung bình cao nhất của từng bậc), nhưng vì mô hình bậc ba là mô hình ghép "
                             "nên ΔR² này gồm cả phần lợi do lấy trung bình %s, không chỉ phần do mô tả phân tử chính.%s"
                             % (vi(_b["n_phep"], 0), _tn.get("khoi_ho_tro"), vi_dau(_b["bac_2"]),
                                vi(_b["r2_khoi_ho_tro"]), vi(_b["r2_ung_vien"]), vi(_b["bac_2_hon"], 0),
                                vi(_b["n_phep"], 0), _gom,
                                " Phép so cùng thuật toán ở câu sau không chứa phần lợi này." if _tv_b2 else ""))
            if _tv_b2:
                cau_delta += (" Từng thành viên so với mô hình chỉ dùng khối hỗ trợ cùng thuật toán: %s."
                              % (", ".join(_tv_b2[:-1]) + " và " + _tv_b2[-1] if len(_tv_b2) > 1 else _tv_b2[0]))
        else:
            _d = (_dd.get("cung_thuat_toan") or {}).get(tt, {})
            if nen == "khoi_ho_tro":
                _b = (_d.get("bac_1") or {}).get("thuc_dung")
                if _b:
                    cau_delta = ("Ngoài mẫu, trên <b>%s</b> phép giữ riêng chất theo vai, mô hình chỉ dùng khối hỗ trợ này hơn mô hình mốc "
                                 "cùng thuật toán (%s, mốc chỉ dùng phần mol và điều kiện đo nếu có) <b>%s</b> R² trung bình "
                                 "(từ %s lên %s, dương ở %s trên %s phép). Đây là phép đo đóng góp của khối hỗ trợ trên "
                                 "chất chưa gặp (ΔR² lên bậc hai)."
                                 % (vi(_b["n"], 0), TEN_THUAT_TOAN[tt], vi_dau(_b["d_tb"]), vi(_b["r2_duoi_tb"]),
                                    vi(_b["r2_tren_tb"]), vi(_b["hon"], 0), vi(_b["n"], 0)))
            else:
                _b = (((_d.get("bieu_dien") or {}).get(ten_ch) or {}).get("bac_2") or {}).get("thuc_dung")
                if _b:
                    cau_delta = ("Ngoài mẫu, trên <b>%s</b> phép giữ riêng chất theo vai, thêm mô tả phân tử chính vào khối hỗ trợ "
                                 "(cùng thuật toán %s) đổi R² trung bình <b>%s</b> (từ %s lên %s, dương ở %s trên %s phép). "
                                 "Đây là phép đo đóng góp của mô tả phân tử chính trên chất chưa gặp (ΔR² lên bậc ba)."
                                 % (vi(_b["n"], 0), TEN_THUAT_TOAN[tt], vi_dau(_b["d_tb"]), vi(_b["r2_duoi_tb"]),
                                    vi(_b["r2_tren_tb"]), vi(_b["hon"], 0), vi(_b["n"], 0)))

    # --- Mục 4: chiều của hai đặc trưng đầu
    # 13/10/2026 (LUAT_VIET_VAN mục 2.5): hai câu khác cấu trúc cho hai đặc trưng đầu, không lặp khuôn "có tương quan X giữa …"
    _r_hai = []
    for i in (i0, i1):
        xv, sv = Xs[:, i], S[:, i]
        if xv.std() > 0 and sv.std() > 0:
            _r_hai.append((i, float(np.corrcoef(xv, sv)[0, 1])))
    _cau = []
    if _r_hai:
        i_, r_ = _r_hai[0]
        _cau.append('Đặc trưng đầu, <code>%s</code>, có tương quan <span class="so-may"><b>%s</b></span> giữa giá trị của nó và '
                    '<b>phần đóng góp SHAP của chính nó</b>: %s.'
                    % (ten[i_], _bo_0(vi(r_, 3)),
                       "phần đóng góp gần như không theo một chiều tuyến tính nào" if abs(r_) < 0.1 else
                       "khi đặc trưng này tăng, phần nó đóng vào dự đoán %s theo xu hướng chung" % ("tăng" if r_ > 0 else "giảm")))
    if len(_r_hai) > 1:
        i_, r2_ = _r_hai[1]
        r1_ = _r_hai[0][1]
        if abs(r2_) < 0.1:
            _sau = "nên phần đóng góp của nó gần như không theo một chiều tuyến tính nào"
        elif abs(r1_) < 0.1:
            _sau = "tức phần đóng góp %s khi đặc trưng tăng" % ("tăng" if r2_ > 0 else "giảm")
        else:
            _sau = ("%s với đặc trưng đầu: phần đóng góp %s khi đặc trưng tăng"
                    % ("cùng chiều" if (r2_ > 0) == (r1_ > 0) else "ngược chiều", "tăng" if r2_ > 0 else "giảm"))
        _cau.append('Với đặc trưng thứ hai, <code>%s</code>, hệ số ấy là <span class="so-may"><b>%s</b></span>, %s.'
                    % (ten[i_], _bo_0(vi(r2_, 3)), _sau))
    cau_ong = ("" if not _cau else
               "<p>Đọc chiều từ chính số liệu. %s ⚠ Hệ số tương quan chỉ đo quan hệ <b>tuyến tính</b>, còn quan hệ thật có "
               "thể cong, nên hệ số càng xa ±1 thì câu mô tả chiều càng chỉ đúng theo xu hướng chung, không đúng cho "
               "từng điểm.</p>" % " ".join(_cau))
    # 21/10/2026 (tác giả: diễn giải phải có phân tích): đối chiếu chiều SHAP của các đặc trưng điều kiện và Tm với quy luật vật lý
    # đã biết, chỉ cho đặc trưng nằm trong TOP_N hạng đầu; |r| < 0,3 thì nói chưa đủ để kết luận, ngược chiều thì gắn ⚠.
    _ly_tm = "đường lỏng của dung dịch lý tưởng nâng lên khi nhiệt độ nóng chảy của cấu tử tăng"
    KY_VONG = {
        "visc": [("temperature_k", -1, "độ nhớt giảm khi nhiệt độ tăng, theo dạng Arrhenius hay Vogel của chất lỏng")],
        "cond": [("temperature_k", 1, "độ nhớt giảm khi nhiệt độ tăng nên ion linh động hơn và độ dẫn điện tăng")],
        "co2": [("ap_suat_bar", 1, "lượng khí hoà tan tăng theo áp suất riêng phần của khí"),
                ("temperature_k", -1, "quá trình hấp thụ CO₂ toả nhiệt nên độ tan giảm khi nhiệt độ tăng")],
        "te": [("Tm_trung_binh_theo_x", 1, _ly_tm), ("Tm_cau_tu1", 1, _ly_tm), ("Tm_cau_tu2", 1, _ly_tm)],
    }
    _vl = []
    _cung_ly = {}            # các đặc trưng đúng chiều có cùng lý do với một câu đã viết: gộp vào một câu, không lặp lý do
    for _ten_kv, _dau, _ly in KY_VONG.get(nhanh, []):
        _ds = [i for i in thu_tu if ten[i] == _ten_kv]
        if not _ds:
            continue
        i_ = _ds[0]
        xv, sv = Xs[:, i_], S[:, i_]
        if xv.std() == 0 or sv.std() == 0:
            continue
        r_ = float(np.corrcoef(xv, sv)[0, 1])
        _hang = list(thu_tu).index(i_) + 1
        if abs(r_) < 0.3:
            _vl.append("Với <b>%s</b> (hạng %d), hệ số chỉ là %s, chưa đủ để nói chiều ảnh hưởng." % (nhan[i_], _hang, _bo_0(vi(r_, 3))))
        elif (r_ > 0) == (_dau > 0):
            if any(_ly in v_ for v_ in _vl):
                _cung_ly.setdefault(_ly, []).append("%s (hạng %d, hệ số %s)" % (nhan[i_], _hang, _bo_0(vi(r_, 3))))
            elif not any("đúng chiều" in v_ for v_ in _vl):
                _vl.append("Khi <b>%s</b> (hạng %d) tăng, phần đóng góp của nó %s (hệ số %s), đúng chiều vật lý vì %s."
                           % (nhan[i_], _hang, "tăng theo" if r_ > 0 else "giảm theo", _bo_0(vi(r_, 3)), _ly))
            else:
                _vl.append("Với <b>%s</b> (hạng %d), hệ số %s cũng đúng chiều, do %s."
                           % (nhan[i_], _hang, _bo_0(vi(r_, 3)), _ly))
        else:
            _vl.append("⚠ <b>%s</b> (hạng %d, hệ số %s) có chiều NGƯỢC quy luật vật lý (%s), nên cần xem lại trước khi diễn giải."
                       % (nhan[i_], _hang, _bo_0(vi(r_, 3)), _ly))
    def _ghep_vi(ds_):
        return ds_[0] if len(ds_) == 1 else ", ".join(ds_[:-1]) + " và " + ds_[-1]

    for _ly, _ds_t in _cung_ly.items():
        _vl.append("%s cũng đúng chiều, cùng lý do." % (_ds_t[0][:1].upper() + _ds_t[0][1:] if len(_ds_t) == 1 else
                                                        "Các đặc trưng " + _ghep_vi(_ds_t)))
    cau_vat_ly = ("" if not _vl else
                  "<p>Đối chiếu với quy luật vật lý. %s Đây là phép soát hợp lý cho mô hình: chiều khớp quy luật cho thấy mô hình học "
                  "được quan hệ có thật chứ không chỉ khớp nhiễu, nhưng không chứng minh mô hình đúng ở từng điểm.</p>" % " ".join(_vl))
    n_nhi_phan = sum(1 for i in thu_tu if set(np.unique(Xs[:, i]).tolist()) <= {0.0, 1.0})
    # 13/10/2026: số 1 viết chữ, "cờ" → "biến chỉ báo"
    cau_nhi_phan = (("⚠ <b>%s</b> trong <b>%d</b> hàng chỉ nhận hai giá trị 0 và 1 (bit hoặc biến chỉ báo), nên %s chỉ "
                     "có hai màu cực: đỏ sẫm là 1, vàng là 0."
                     % ("Một" if n_nhi_phan == 1 else "Có %s" % vi(n_nhi_phan, 0), TOP_N,
                        "hàng đó" if n_nhi_phan == 1 else "những hàng đó")) if n_nhi_phan else
                    "Không hàng nào trong %d hàng là cột chỉ nhận 0 và 1." % TOP_N)

    # --- Mục 5: độ vững của thứ hạng
    rng2 = np.random.default_rng(args.hat_giong + 1)
    hoan_vi = rng2.permutation(len(Xs))
    nua = len(Xs) // 2
    tb_a = np.abs(S[hoan_vi[:nua]]).mean(axis=0)
    tb_b = np.abs(S[hoan_vi[nua:]]).mean(axis=0)

    def hang_cua(v):
        h = np.empty(len(v), int)
        h[np.argsort(-v)] = np.arange(1, len(v) + 1)
        return h
    h_all, h_a, h_b = hang_cua(tb), hang_cua(tb_a), hang_cua(tb_b)
    top = set(thu_tu.tolist())
    trung_a = len(top & set(np.argsort(-tb_a)[:TOP_N].tolist()))
    trung_b = len(top & set(np.argsort(-tb_b)[:TOP_N].tolist()))
    bang_nua = "".join("<tr><td>%s</td><td><code>%s</code></td><td>%d</td><td>%d</td><td>%d</td></tr>"
                       % (nhan[i], ten[i], h_all[i], h_a[i], h_b[i]) for i in thu_tu[:10])
    cau_nua = ("Chia ngẫu nhiên %s điểm tính SHAP làm hai nửa (%s và %s điểm) rồi xếp hạng lại trên từng nửa: "
               "<b>%d</b> trên %d đặc trưng dẫn đầu của cả %s còn trong %d hạng đầu của nửa thứ nhất, <b>%d</b> trên %d "
               "ở nửa thứ hai. %s"
               % (vi(len(Xs), 0), vi(nua, 0), vi(len(Xs) - nua, 0), trung_a, TOP_N,
                  "mẫu" if la_mau else "bộ", TOP_N, trung_b, TOP_N,
                  ("Hai đặc trưng đầu giữ nguyên hạng ở cả hai nửa." if h_a[i0] == 1 and h_b[i0] == 1 and
                   h_a[i1] == 2 and h_b[i1] == 2 else
                   "Đặc trưng hạng 1 vẫn đứng đầu ở cả hai nửa." if h_a[i0] == 1 and h_b[i0] == 1 else
                   "⚠ Đặc trưng hạng 1 KHÔNG đứng đầu ở cả hai nửa (hạng %d và %d): thứ tự ở đầu bảng không vững."
                   % (h_a[i0], h_b[i0]))))
    la_phu = EN.mat_na_phu(nhanh, df)
    phu_s = la_phu[idx]
    khoi_phu = ""
    if phu_s.any() and (~phu_s).sum() >= 50:
        tb_dg = np.abs(S[~phu_s]).mean(axis=0)
        h_dg = hang_cua(tb_dg)
        top_dg = np.argsort(-tb_dg)[:TOP_N]
        trung_dg = len(top & set(top_dg.tolist()))
        khoi_phu = (
            "<h3>Chỉ trên điểm đánh giá (bỏ điểm huấn luyện bổ trợ)</h3><p>Có %s trong %s điểm tính SHAP là <b>điểm huấn luyện bổ trợ</b> (chất "
            "lỏng ion, nhiệt độ giả định, dung dịch nước một chất): mô hình học trên chúng nhưng không bao giờ chấm điểm "
            "trên chúng. Xếp hạng lại chỉ trên %s điểm còn lại (điểm đánh giá, đúng phần mà R² trung bình đo): <b>%d</b> "
            "trên %d đặc trưng dẫn đầu của cả bộ vẫn trong %d hạng đầu. Bảng dưới là 10 hạng đầu trên điểm đánh giá.</p>"
            "<div class='khung-cuon-bang'><table><tr><th>Hạng trên điểm đánh giá</th><th>Đặc trưng</th><th>Tên trong mã"
            "</th><th>|SHAP| trung bình, điểm đánh giá</th><th>Hạng trên cả bộ</th></tr>%s</table></div>"
            % (vi(int(phu_s.sum()), 0), vi(len(Xs), 0), vi(int((~phu_s).sum()), 0), trung_dg, TOP_N, TOP_N,
               "".join("<tr><td>%d</td><td>%s</td><td><code>%s</code></td><td>%s</td><td>%d</td></tr>"
                       % (h_dg[i], nhan[i], ten[i], vi(tb_dg[i], le_s), h_all[i]) for i in top_dg[:10])))
    # Mô hình ghép: thứ hạng theo TỪNG thành viên (cùng các dòng). Đo xem ba thuật toán có dựa vào cùng các đặc trưng không.
    khoi_tv = ""

    def _v_tv(x):           # |SHAP| của thành viên: số rất nhỏ hay đúng 0 không in "0,00" (12/10/2026)
        if not x > 0:
            return "0"
        return vi(x, le_s) if x >= 10 ** -le_s else "dưới %s" % vi(10 ** -le_s, le_s)
    if la_ghep:
        for t in TV:
            t["hang"] = hang_cua(t["tb_abs"])
            t["trung_top"] = len(top & set(np.argsort(-t["tb_abs"])[:TOP_N].tolist()))
        khoi_tv = (
            "<h3>Theo từng thành viên của mô hình ghép</h3><p>Mỗi thành viên được tính SHAP riêng trên cùng %s điểm rồi lấy "
            "trung bình cộng thành SHAP của mô hình ghép (mục 1). Số đặc trưng trong %d hạng đầu của mô hình ghép cũng nằm trong "
            "%d hạng đầu của từng thành viên: %s. Bảng dưới là 10 hạng đầu của mô hình ghép, kèm |SHAP| trung bình và hạng "
            "trong từng thành viên (đơn vị %s).</p><div class='khung-cuon-bang'><table><tr><th>Hạng ghép</th><th>Đặc trưng</th>"
            "<th>|SHAP| ghép</th>%s</tr>%s</table></div>"
            % (vi(len(Xs), 0), TOP_N, TOP_N,
               (lambda L: ", ".join(L[:-1]) + " và " + L[-1] if len(L) > 1 else "".join(L))(
                   ["%s %d trên %d" % (TEN_THUAT_TOAN[t["tt"]], t["trung_top"], TOP_N) for t in TV]), don_vi,
               "".join("<th>%s: |SHAP| (hạng)</th>" % TEN_THUAT_TOAN[t["tt"]] for t in TV),
               "".join("<tr><td>%d</td><td>%s</td><td>%s</td>%s</tr>"
                       % (h_all[i], nhan[i], vi(tb[i], le_s),
                          "".join("<td>%s (%d)</td>" % (_v_tv(t["tb_abs"][i]), t["hang"][i]) for t in TV))
                       for i in thu_tu[:10])))

    # --- Mục 7: kiểu tên có mặt trong 25 hạng đầu
    _kieu_top = {}
    for i in thu_tu:
        _kieu_top.setdefault(loai[i][0], [loai[i][1], loai[i][2], 0])[2] += 1
    _ghi_te = ""
    if "temperature_k" in [ten[i] for i in thu_tu] and np.ptp(X[:, ten.index("temperature_k")]) == 0:
        _ghi_te = " Ở nhánh này cột là hằng số."
    bang_ten = ("<table><tr><th>Kiểu tên</th><th>Khối</th><th>Số lần trong %d hạng đầu</th><th>Nghĩa</th></tr>%s</table>"
                % (TOP_N, "".join("<tr><td><code>%s</code></td><td>%s</td><td>%d</td><td>%s%s</td></tr>"
                                  % (k, v[0], v[2], v[1], _ghi_te if k == "temperature_k" else "")
                                  for k, v in sorted(_kieu_top.items(), key=lambda z: -z[1][2]))))

    # --- Mục 8: giới hạn
    n_bit_A = sum(1 for i in thu_tu if khoi[i] == "A")
    n_bit_D = sum(1 for i in thu_tu if _re.match(r"doi_ion\d\[", ten[i]))
    n_bit_E = sum(1 for i in thu_tu if _re.match(r"lap_the\d\[", ten[i]))
    n_bit = n_bit_A + n_bit_D + n_bit_E
    if n_bit == 0:
        cau_bit = ("Ở mô hình này không bit vân tay nào (Morgan chính, đối ion hay lập thể) lọt vào %d đặc trưng dẫn đầu."
                   % TOP_N)
    else:
        _p = [("%d bit vân tay Morgan chính" % n_bit_A) if n_bit_A else "",
              ("%d bit vân tay đối ion" % n_bit_D) if n_bit_D else "",
              ("%d bit vân tay lập thể" % n_bit_E) if n_bit_E else ""]
        # 13/10/2026: không mở câu bằng chữ số, không câu ra lệnh cho người viết
        cau_bit = ("%s trong %d đặc trưng dẫn đầu là vị trí vân tay (%s). Vì băm, một vị trí có thể gộp nhiều mảnh cấu "
                   "trúc khác nhau, nên một vị trí đơn lẻ không đủ để kết luận kiểu “nhóm chức X quyết định tính chất”."
                   % ("Một" if n_bit == 1 else "Có %d" % n_bit, TOP_N, ", ".join(x for x in _p if x)))
    _lap = []
    if (khoi == "C2").any():
        _lap.append("năm cột <code>&lt;d&gt;_mix</code> trùng giá trị với <code>mix_&lt;d&gt;_weighted_sum</code>")
    if (khoi == "B").any() and (khoi == "C2").any():
        _cap_bc = [("mixture_desc:MolecularWeight", "mix_mw_weighted_sum"), ("mixture_desc:MolLogP", "mix_logp_weighted_sum"),
                   ("mixture_desc:TPSA", "mix_tpsa_weighted_sum"), ("mixture_desc:NumHDonors", "mix_hbd_weighted_sum"),
                   ("mixture_desc:NumHAcceptors", "mix_hba_weighted_sum")]
        _trung_bc = [bool(np.allclose(X[:, ten.index(a)], X[:, ten.index(b)], atol=1e-4)) for a, b in _cap_bc
                     if a in ten and b in ten]
        _lap.append("<code>mixture_desc:MolecularWeight</code>, <code>…:MolLogP</code>, <code>…:TPSA</code>, "
                    "<code>…:NumHDonors</code>, <code>…:NumHAcceptors</code> (khối B) %s với "
                    "<code>mix_&lt;d&gt;_weighted_sum</code>, tức mỗi đại lượng trung bình này có ba cột như nhau"
                    % ("TRÙNG giá trị, kiểm trên mọi điểm," if _trung_bc and all(_trung_bc) else "gần trùng"))
    if (khoi == "D").any():
        _trung_bd = []
        for _i in (1, 2, 3):
            for _d, _b, _hs in (("cau_tu%d_so_nguyen_tu_nang" % _i, "component%d_desc:HeavyAtomCount" % _i, 1.0),
                                ("cau_tu%d_khoi_luong_phan_tu" % _i, "component%d_desc:MolecularWeight" % _i, 100.0)):
                if _d in ten and _b in ten:
                    _trung_bd.append(bool(np.allclose(X[:, ten.index(_d)] * _hs, X[:, ten.index(_b)], atol=1e-2)))
        if _trung_bd and all(_trung_bd):
            _lap.append("<code>cau_tu&lt;i&gt;_so_nguyen_tu_nang</code> và <code>cau_tu&lt;i&gt;_khoi_luong_phan_tu</code> "
                        "(khối D) TRÙNG giá trị với <code>component&lt;i&gt;_desc:HeavyAtomCount</code> và "
                        "<code>component&lt;i&gt;_desc:MolecularWeight</code> chia 100 (khối B), kiểm trên mọi điểm")
        else:
            _lap.append("<code>cau_tu&lt;i&gt;_so_nguyen_tu_nang</code> và <code>cau_tu&lt;i&gt;_khoi_luong_phan_tu</code> "
                        "đi đôi với nhau")
    cau_lap = ("" if not _lap else " Ở biểu diễn này có các nhóm cột trùng hoặc gần trùng: %s. Vì vậy thứ hạng của từng cột "
               "trong một nhóm như vậy không đọc riêng được."
               % ", ".join("(%d) %s" % (k_ + 1, x_) for k_, x_ in enumerate(_lap)))
    cau_te_hang = ""
    if "temperature_k" in ten and np.ptp(X[:, ten.index("temperature_k")]) == 0:
        cau_te_hang = ("<li><strong>Nhiệt độ là hằng số ở nhánh này</strong> (%s K cho mọi điểm, vì nhiệt độ cộng tinh "
                       "là mục tiêu chứ không phải điều kiện đo): cột nhiệt độ không mang thông tin, và các cột nhiệt độ nhân "
                       "phần mol chỉ mang thông tin của phần mol.</li>" % vi(float(X[0, ten.index("temperature_k")]), 2))

    def _cau_hoc_tv(t):     # phần câu KHÔNG có tên thuật toán, để gộp các thành viên trùng câu
        gc_ = t["kk"].get("ghi_chu_huan_luyen") or {}
        if t["tt"] == "rf":
            return "học trên trọn %s điểm (không dừng sớm)" % vi(int(gc_.get("n_hoc", n_dong)), 0)
        return ("học trên %s điểm, còn %s điểm (%s hệ) được tách ra làm tập theo dõi để dừng sớm và không được học"
                % (vi(int(gc_.get("n_hoc", 0)), 0), vi(int(gc_.get("n_theo_doi", 0)), 0),
                   vi(int(gc_.get("n_nhom_theo_doi", 0)), 0)))
    _nhom_hoc = {}
    for t in TV:
        _nhom_hoc.setdefault(_cau_hoc_tv(t), []).append(TEN_THUAT_TOAN[t["tt"]])
    if not la_ghep and tt == "rf":
        cau_hoc = ("Rừng ngẫu nhiên học trên trọn %s điểm (không dừng sớm), nên mọi số SHAP ở đây là trong mẫu."
                   % vi(int((kk.get("ghi_chu_huan_luyen") or {}).get("n_hoc", n_dong)), 0))
    elif not la_ghep:
        gc = kk.get("ghi_chu_huan_luyen") or {}
        cau_hoc = ("Mô hình học trên %s điểm, còn %s điểm (%s hệ) được tách ra làm tập theo dõi để dừng sớm và không được "
                   "học. SHAP tính trên cả hai phần, nên phần lớn số ở trang này là trong mẫu."
                   % (vi(int(gc.get("n_hoc", 0)), 0), vi(int(gc.get("n_theo_doi", 0)), 0),
                      vi(int(gc.get("n_nhom_theo_doi", 0)), 0)))
    else:
        cau_hoc = ("%s. SHAP tính trên mọi điểm được chọn ở mục 1, nên phần lớn số ở trang này là trong mẫu."
                   % ". ".join("%s %s" % (" và ".join(ten_), cau_) for cau_, ten_ in _nhom_hoc.items()))

    # --- Mục 1: nguồn
    n_he = int(kk.get("n_he", 0))
    n_phu = int(la_phu.sum())
    if n_phu:
        _il = EN.mat_na_il(nhanh, df)
        _nd = EN.mat_na_nhiet_do_gia_dinh(df)
        _nu = EN.mat_na_dung_dich_nuoc(df)
        dong_phu = ("%s điểm (%s %% số điểm), hợp của ba loại: chất lỏng ion %s · nhiệt độ giả định %s · dung dịch nước "
                    "một chất %s (chồng lấn: chất lỏng ion và nhiệt độ giả định %s, chất lỏng ion và dung dịch nước %s). "
                    "Chúng chỉ vào tập học, không vào tập kiểm tra hay tập theo dõi."
                    % (vi(n_phu, 0), vi(100.0 * n_phu / n_dong, 1), vi(int(_il.sum()), 0), vi(int(_nd.sum()), 0),
                       vi(int(_nu.sum()), 0), vi(int((_il & _nd).sum()), 0), vi(int((_il & _nu).sum()), 0)))
    else:
        dong_phu = "Không có (không điểm chất lỏng ion, nhiệt độ giả định hay dung dịch nước một chất nào)."
    for t in TV:
        if int(t["kk"].get("n_dong_hoc_phu", -1 if n_phu else 0)) != n_phu:
            raise SystemExit("[DỪNG] %s: điểm huấn luyện bổ trợ %d ≠ kê khai %s" % (t["ten"], n_phu, t["kk"].get("n_dong_hoc_phu")))
        if int(t["kk"].get("n_he", n_he)) != n_he:
            raise SystemExit("[DỪNG] %s: số hệ kê khai %s ≠ %d" % (t["ten"], t["kk"].get("n_he"), n_he))
    _dem_khoi = {k: int((khoi == k).sum()) for k in TEN_KHOI if (khoi == k).any()}
    chieu_khoi = " · ".join("%s %s" % (k, vi(v, 0)) for k, v in _dem_khoi.items())
    _bo = {"n_jobs", "verbosity", "allow_writing_files", "loss_function", "eval_metric", "tree_method"}

    def _gt(v):
        if isinstance(v, bool):
            return "có" if v else "không"
        if isinstance(v, int):
            return vi(v, 0)
        if isinstance(v, float):
            t_ = vi(v, 4)
            return t_.rstrip("0").rstrip(",") if "," in t_ else t_
        return str(v)

    def _cay(t):
        mo_ta_cay = t["mo_ta_cay"]
        gc_ = t["kk"].get("ghi_chu_huan_luyen") or {}
        if t["tt"] == "rf":
            return ("%s cây, sâu trung bình %s tầng (sâu nhất %s), trung bình %s lá mỗi cây, học trọn %s điểm, không dừng sớm"
                    % (vi(mo_ta_cay["n_cay_dung"], 0), vi(mo_ta_cay["sau_tb"], 1), vi(mo_ta_cay["sau_max"], 0),
                       vi(mo_ta_cay["la_tb"], 0), vi(int(gc_.get("n_hoc", n_dong)), 0)))
        return ("dừng sớm ở vòng tốt nhất, dùng %s cây%s, học %s điểm, còn %s điểm (%s hệ%s) làm tập theo dõi dừng sớm"
                % (vi(mo_ta_cay["n_cay_dung"], 0),
                   (" (tệp lưu %s cây, SHAP và dự đoán chỉ dùng %s cây đầu)" % (vi(mo_ta_cay["n_cay_luu"], 0),
                                                                              vi(mo_ta_cay["n_cay_dung"], 0)))
                   if mo_ta_cay["n_cay_luu"] != mo_ta_cay["n_cay_dung"] else "",
                   vi(int(gc_.get("n_hoc", 0)), 0), vi(int(gc_.get("n_theo_doi", 0)), 0),
                   vi(int(gc_.get("n_nhom_theo_doi", 0)), 0),
                   ", chỉ điểm đánh giá" if gc_.get("tach") == "theo_he_chi_nades" else ""))

    def _ts(t):
        return " · ".join("<code>%s</code> %s" % (k, _gt(v)) for k, v in (t["kk"].get("tham_so") or {}).items() if k not in _bo)
    if la_ghep:
        cay = "<br>".join("<b>%s</b>: %s" % (TEN_THUAT_TOAN[t["tt"]], _cay(t)) for t in TV)
        tham_so = "<br>".join("<b>%s</b>: %s" % (TEN_THUAT_TOAN[t["tt"]], _ts(t)) for t in TV)
        duong_mo_hinh = "<br>".join("%s: <code>%s/%s</code>, băm <code>%s</code>" % (
            TEN_THUAT_TOAN[t["tt"]], t["tv"]["thu_muc"], t["kk"]["file_mo_hinh"], t["kk"].get("bam_mo_hinh", "—")) for t in TV)
    else:
        cay, tham_so = _cay(TV[0]), _ts(TV[0])
        duong_mo_hinh = "<code>%s/%s</code>, băm <code>%s</code>" % (TV[0]["tv"]["thu_muc"], kk["file_mo_hinh"],
                                                                     kk.get("bam_mo_hinh", "—"))
    # Giây một dòng của TỪNG thành viên (12/10/2026: hai chữ số có nghĩa, không in "0 giây" cho thành viên nhanh)
    _giay_tv = " · ".join("%s %s" % (TEN_THUAT_TOAN[t["tt"]], _so_nho(t["giay"] / len(Xs))) for t in TV) + " giây một điểm"
    _tg = ("%s giây" % vi(giay_shap, 0)) if giay_shap < 60 else ("%s phút" % _bo_0(vi(giay_shap / 60, 1)))
    if la_mau:
        _g_tb = giay_shap / len(Xs)
        cach_chon = ("<b>%s trong %s điểm</b> (%s %%), lấy ngẫu nhiên không lặp lại, hạt giống %d%s. Lý do: TreeExplainer "
                     "chính xác trên %s mất %s cho %s điểm mẫu, trung bình %s giây một điểm%s, đo trên máy dựng báo cáo. Cả %s "
                     "điểm sẽ cần khoảng %s phút cho một lần dựng. Mục 5 kiểm thứ hạng có vững với cỡ mẫu này không."
                     % (vi(len(Xs), 0), vi(n_dong, 0), vi(100.0 * len(Xs) / n_dong, 1), args.hat_giong,
                        (", dùng chung cho cả %d thành viên" % len(TV)) if la_ghep else "",
                        "%d thành viên" % len(TV) if la_ghep else "mô hình này", _tg, vi(len(Xs), 0), _so_nho(_g_tb),
                        (" cộng cả %d thành viên (%s)" % (len(TV), _giay_tv)) if la_ghep else "", vi(n_dong, 0),
                        vi(_g_tb * n_dong / 60, 0)))
    elif la_ghep:
        cach_chon = "Toàn bộ %s điểm, không lấy mẫu, tính hết %s cho %d thành viên (%s)." % (vi(n_dong, 0), _tg, len(TV), _giay_tv)
    else:
        cach_chon = "Toàn bộ %s điểm, không lấy mẫu (tính hết %s)." % (vi(n_dong, 0), _tg)
    if la_ghep:
        kiem_cong = ("Từng thành viên: %s. Mô hình ghép (giá trị cơ sở trung bình + Σ SHAP trung bình so với trung bình dự đoán "
                     "của %d thành viên): <b>%s</b> %s. Ngưỡng dừng %s, bằng 0,001 lần độ lệch chuẩn mục tiêu, áp cho mọi phép "
                     "kiểm. Đối chiếu với hàm dự đoán của NADES-Agent (<code>goi_mo_hinh.du_doan</code>, trung bình dự đoán các "
                     "thành viên) trên %s điểm đầu của tập tính SHAP: lệch lớn nhất %s%s."
                     % (", ".join("%s %s" % (TEN_THUAT_TOAN[t["tt"]], _bo_0(vi(t["sai_cong"], 6)) if t["sai_cong"] >= 5e-7
                                             else "dưới 0,000001") for t in TV), len(TV),
                        _bo_0(vi(sai_cong, 6)) if sai_cong >= 5e-7 else "dưới 0,000001", don_vi, _bo_0(vi(tol, 4)),
                        vi(n_agent, 0), _bo_0(vi(lech_agent, 6)) if lech_agent >= 5e-7 else "dưới 0,000001",
                        (". Có %s điểm Agent dựng đặc trưng khác (bảng Tm bổ sung chất ứng viên, quy chiều cặp tính theo tập "
                         "điểm đưa vào) nên không so" % vi(n_agent_khac, 0)) if n_agent_khac else ""))
    else:
        kiem_cong = ("Lệch lớn nhất giữa giá trị cơ sở + Σ SHAP và dự đoán của chính mô hình, trên mọi điểm tính SHAP: %s %s "
                     "(ngưỡng dừng %s, bằng 0,001 lần độ lệch chuẩn mục tiêu). Đối chiếu với hàm dự đoán của NADES-Agent "
                     "(<code>goi_mo_hinh.du_doan</code>) trên %s điểm đầu của tập tính SHAP: lệch lớn nhất %s%s."
                     % (_bo_0(vi(sai_cong, 6)) if sai_cong >= 5e-7 else "dưới 0,000001", don_vi, _bo_0(vi(tol, 4)), vi(n_agent, 0),
                        _bo_0(vi(lech_agent, 6)) if lech_agent >= 5e-7 else "dưới 0,000001",
                        (". Có %s điểm Agent dựng đặc trưng khác nên không so" % vi(n_agent_khac, 0)) if n_agent_khac else ""))

    # Luật chọn HIỆN HÀNH (R² trung bình cao nhất) và đối chiếu luật ban đầu (hậu kiểm) — số của chính bảng xếp hạng.
    try:
        from src.training_v2.dung_bao_cao_nhanh import GHI_THEM_CHOT as _GTC, NGAY_DOI_LUAT as _NGAY_DOI
        from src.training_v2.dung_bao_cao_nhanh import html_bang_hai_luat as _bhl
    except Exception as _e:
        print("  ⚠ không import được từ dung_bao_cao_nhanh (%s): dùng ngày đổi luật chép tay, bỏ bảng hai luật" % _e)
        _GTC, _NGAY_DOI, _bhl = {}, "12/10/2026", None
    TEN_NHOM = {"khối hỗ trợ": "khối hỗ trợ", "đơn": "mô hình đơn"}

    def _nhom(t, l):
        return TEN_NHOM.get(l) or ("E1" if t.startswith("E1__") else "E2")
    xep = sorted(uv, key=lambda z: -z[2]["r2_thuc_dung"])
    dong_top = "".join("<tr%s><td>%d</td><td><code>%s</code>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                       % (' style="font-weight:700"' if t == ten_ch else "", r, t,
                          "", _nhom(t, l),
                          vi(s["r2_thuc_dung"]), vi(s["r2_nho_nhat"]), vi(s["r2_thuc_dung_trung_vi"]),
                          vi(s["r2_thuc_dung_trong_so_n_test"]))
                       for r, (t, l, s) in enumerate(xep, 1) if r <= 5 or t == ten_ch)
    _s_cu = next((s for t, l, s in uv if t == de_xuat_cu), None)
    if de_xuat_cu is None or _s_cu is None:
        cau_cu = "Chưa tính được luật ban đầu sẽ chọn gì ở nhánh này."
    elif de_xuat_cu == ten_ch:
        cau_cu = ("Ở nhánh này luật ban đầu <b>cũng chọn</b> <code>%s</code>, nên việc đổi luật không đổi mô hình được chọn."
                  % ten_ch)
    else:
        cau_cu = ("Ở nhánh này luật ban đầu <b>sẽ chọn</b> <code>%s</code> (R² trung bình %s, R² nhỏ nhất %s), không phải "
                  "<code>%s</code> (R² trung bình %s, R² nhỏ nhất %s): mô hình có R² trung bình cao nhất có R² nhỏ nhất %s."
                  % (de_xuat_cu, vi(_s_cu["r2_thuc_dung"]), vi(_s_cu["r2_nho_nhat"]), ten_ch, vi(cs["r2_thuc_dung"]),
                     vi(cs["r2_nho_nhat"]), "cao hơn" if cs["r2_nho_nhat"] > _s_cu["r2_nho_nhat"] else
                     ("thấp hơn" if cs["r2_nho_nhat"] < _s_cu["r2_nho_nhat"] else "bằng")))
    cau_pd_sau = ""
    _l_chon = next(l for t, l, _ in uv if t == ten_ch)
    if _l_chon == "khối hỗ trợ":
        _thay = next(((t, s) for t, l, s in xep if l != "khối hỗ trợ"), None)
        if _thay:
            cau_pd_sau += (" Ở nhánh này mô hình được chọn thuộc <b>đúng nhóm được thêm sau</b>. Không có nhóm này thì luật "
                           "chọn <code>%s</code> (R² trung bình %s, kém mô hình được chọn %s)."
                           % (_thay[0], vi(_thay[1]["r2_thuc_dung"]), vi(cs["r2_thuc_dung"] - _thay[1]["r2_thuc_dung"])))
    if _GTC.get(nhanh):
        cau_pd_sau += " " + _GTC[nhanh]

    def _hang_uv(k):
        sx = sorted(uv, key=lambda z: -(z[2][k] if z[2].get(k) is not None else -9))
        return [z[0] for z in sx].index(ten_ch) + 1, sx[0]
    _h = []
    for k, ten_k in (("r2_thuc_dung", "R² trung bình"), ("r2_thuc_dung_trung_vi", "trung vị"),
                     ("r2_nho_nhat", "R² nhỏ nhất")):
        h, dau = _hang_uv(k)
        _h.append("hạng <b>%d</b> theo %s%s" % (h, ten_k, "" if h == 1 else " (đầu bảng <code>%s</code> %s)"
                                                    % (dau[0], vi(dau[2][k]))))
    cau_hang = "Trên %d ứng viên, mô hình này xếp %s." % (n_uv, ", ".join(_h[:-1]) + " và " + _h[-1])

    ra = EN.GOC / "TAI_LIEU_NOP" / "BAO_CAO_NHANH" / "report_shap"
    ra.mkdir(parents=True, exist_ok=True)
    _cot_tv = "".join(",shap_%s" % t["tt"] for t in TV) if la_ghep else ""
    (ra / ("top_dac_trung_%s.csv" % nhanh)).write_text(
        "hang,ten_dac_trung,nhan_viet,khoi,shap_tuyet_doi_trung_binh%s\n" % _cot_tv + "\n".join(
            "%d,%s,\"%s\",%s,%.6f%s" % (r, ten[i], nhan[i], khoi[i], tb[i],
                                        "".join(",%.6f" % t["tb_abs"][i] for t in TV) if la_ghep else "")
            for r, i in enumerate(thu_tu, 1)),
        encoding="utf-8-sig")

    f_html = ra / TEN_BAO_CAO[nhanh]["shap"]
    vt_kk = kk.get("van_tay") or {}
    if la_ghep:
        mo_ta_loai = ("mô hình ghép: trung bình cộng dự đoán của %s mô hình cây %s cùng học trên biểu diễn %s%s, tức cùng một "
                      "ma trận đặc trưng" % (vi(len(TV), 0), ", ".join(TEN_THUAT_TOAN[t["tt"]] for t in TV), TEN_NEN[nen],
                                             " có PEOE_VSA" if peoe else ""))
        chu_ghep = ("<br><strong>Mô hình ghép.</strong> Dự đoán của mô hình ghép là trung bình cộng dự đoán của %s thành viên trên "
                    "cùng một ma trận đặc trưng, nên SHAP của mô hình ghép cho một điểm là trung bình cộng SHAP của các thành "
                    "viên ở chính điểm đó (tính trên CÙNG các điểm), và giá trị cơ sở là trung bình cộng giá trị cơ sở của các "
                    "thành viên. Phép cộng vì vậy vẫn đúng cho mô hình ghép. Mục 1 ghi lệch đo được của từng thành viên và của mô "
                    "hình ghép." % vi(len(TV), 0))
        cau_nguon_hn = ("Hiệu năng của chính mô hình ghép này đo ngoài mẫu: chấm lại từ dự đoán ngoài mẫu đã lưu của %s thành viên "
                        "trên lưới (<code>%s/tom_tat.json</code>):" % (vi(len(TV), 0), thu_muc_tt))
        dong_chon = "<code>%s</code>, %s, thành viên %s" % (ten_ch, ten_dep, ", ".join("<code>%s</code>" % t["ten"] for t in TV))
    else:
        mo_ta_loai = ("mô hình chỉ dùng khối hỗ trợ, không có mô tả phân tử chính" if nen == "khoi_ho_tro"
                      else "mô hình đơn, biểu diễn %s%s" % (TEN_NEN[nen], " có PEOE_VSA" if peoe else ""))
        chu_ghep = ""
        cau_nguon_hn = "Hiệu năng của chính cấu hình này đo ngoài mẫu trên lưới:"
        dong_chon = "<code>%s</code>, %s" % (ten_ch, ten_dep)
    f_html.write_text(HTML % {
        "ten_hien": c["ten_hien"], "ten_hien_thuong": c["ten_hien"][:1].lower() + c["ten_hien"][1:],
        "ten_ch": ten_ch, "ten_dep": ten_dep, "dong_chon": dong_chon, "chu_ghep": chu_ghep, "cau_nguon_hn": cau_nguon_hn,
        "mo_ta_loai": mo_ta_loai, "ngay_doi": _NGAY_DOI,
        "n_uv": n_uv, "cau_hang": cau_hang,
        "r2_thuc_dung": vi(cs["r2_thuc_dung"]), "n_thuc_dung": vi(cs["n_phep_chia_thuc_dung"], 0),
        "r2_nho_nhat": vi(cs["r2_nho_nhat"]), "n_tong_quat": vi(len(_tq_dung), 0),
        "n_tq_td": vi(n_tq_td, 0), "n_tq_tani": vi(n_tq_tani, 0),
        "phep_nho_nhat": ", ".join("<code>%s</code>" % p for p in phep_nho) or "—",
        "gia_tri_co_so": vi(co_so, le_theo_do_lon(co_so)), "don_vi": don_vi,
        "co_so_la": ("trung bình cộng <code>expected_value</code> của %s thành viên" % vi(len(TV), 0)) if la_ghep
        else "<code>expected_value</code> của mô hình",
        "f_tq": TEN_BAO_CAO[nhanh]["tq"], "f_db": TEN_BAO_CAO[nhanh]["db"], "f_qt": TEN_BAO_CAO[nhanh]["qt"],
        "file_du_lieu": kk["file_du_lieu"], "bam": kk["bam_du_lieu"], "phien_ban_ma": vt_kk.get("phien_ban_ma", "—"),
        "n_dong": vi(n_dong, 0), "n_he": vi(n_he, 0), "dong_phu": dong_phu,
        "so_chieu": vi(X.shape[1], 0), "chieu_khoi": chieu_khoi,
        "duong_mo_hinh": duong_mo_hinh, "tep_mo_hinh_th": "Tệp mô hình" + (" (từng thành viên)" if la_ghep else ""),
        "tham_so": tham_so, "cay": cay, "cach_chon": cach_chon, "kiem_cong": kiem_cong,
        "nguong_cu": vi(nguong_cu, 2), "cau_cu": cau_cu, "bang_top": dong_top, "cau_pd_sau": cau_pd_sau.strip(),
        "bang_hai_luat": (("<p>Hai luật trên cả bốn tính chất (số đọc từ <code>tom_tat.json</code>):</p>" + _bhl(nhanh))
                          if _bhl else ""),
        "anh_cot": anh_cot, "anh_ong": anh_ong, "cau_so": cau_so, "top_n": TOP_N,
        "cau_cot_cat": (" Cột đầu dài gấp khoảng %s lần cột thứ hai nên bị cắt ở mép phải, có dấu gãy trắng trên cột, số ghi ở mép "
                        "là giá trị thật. Nhờ vậy các cột còn lại đủ dài để đọc màu khối." % vi(_ti_cot, 0) if cot_cat else ""),
        "bang_khoi": bang_khoi, "cau_khoi": cau_khoi, "cau_delta": cau_delta,
        "cau_ong": cau_ong, "cau_vat_ly": cau_vat_ly, "cau_nhi_phan": cau_nhi_phan,
        "cau_nua": cau_nua, "bang_nua": bang_nua, "khoi_phu": khoi_phu, "khoi_tv": khoi_tv,
        "hang": "\n".join("<tr><td>%d</td><td>%s</td><td>%s</td><td><code>%s</code></td><td>%s</td></tr>"
                          % (r, nhan[i], khoi[i], ten[i], _bo_0(vi(tb[i], max(0, 3 - int(np.floor(np.log10(abs(tb[i])))) if tb[i] else 0))))
                          for r, i in enumerate(thu_tu, 1)),
        "bang_ten": bang_ten, "cau_bit": cau_bit, "cau_lap": cau_lap, "cau_te_hang": cau_te_hang,
        "cau_hoc": cau_hoc,
        "cau_mau_gioi_han": ("<li><strong>Tính trên mẫu.</strong> SHAP ở trang này tính trên %s trong %s điểm (mục 1). "
                             "Thứ hạng ở nửa dưới bảng, nơi các |SHAP| trung bình sát nhau, có thể đổi chỗ với mẫu khác "
                             "(mục 5).</li>" % (vi(len(Xs), 0), vi(n_dong, 0))) if la_mau else "",
        "cau_ghep_gioi_han": ("<li><strong>Mô hình ghép.</strong> Thứ hạng ở trang này là của mô hình ghép (trung bình ba "
                              "thành viên). Một đặc trưng có thể mạnh ở một thành viên mà yếu ở thành viên khác (mục 5, bảng "
                              "theo từng thành viên). Vì vậy thứ hạng của mô hình ghép không gán được cho riêng một thuật toán.</li>")
        if la_ghep else "",
        "n_mau": vi(len(Xs), 0),
    }, encoding="utf-8")
    TNBC.chuan_tep(f_html)
    print("\n  ✅ %s" % f_html)
    print("  SHAP %.1f phút trên %d điểm (%.3f giây/điểm cộng các thành viên)" % (giay_shap / 60, len(Xs), giay_dong))
    print("  phép cộng: %s; ghép %.3g; Agent %d điểm lệch %.3g" % (
        ", ".join("%s %.3g" % (t["ten"], t["sai_cong"]) for t in TV), sai_cong, n_agent, lech_agent))
    return 0


HTML = """<!doctype html><html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diễn giải SHAP, %(ten_hien)s, %(ten_ch)s</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:white;color:#1A1A2E;font-family:'Segoe UI',Arial,sans-serif;
     padding:24px 32px;max-width:1280px;margin:0 auto;line-height:1.6}
h1{font-size:28px;font-weight:900;color:#1565C0;margin-bottom:6px}
h2{font-size:19px;font-weight:800;color:#1565C0;margin:30px 0 8px}
h3{font-size:15px;font-weight:700;margin:18px 0 6px}
p{margin:8px 0}
ul{margin:6px 0 6px 22px}
.mucluc a{color:#1565C0;text-decoration:none}
.mucluc{background:#F5F7FA;border:1px solid #DDD;padding:10px 14px;font-size:13px;
        color:#333;margin-bottom:18px}
hr{border:none;border-top:1px solid #CCC;margin:24px 0}
table{border-collapse:collapse;width:100%%;margin:10px 0;font-size:13px}
th,td{border:1px solid #CCC;padding:5px 8px;text-align:left;vertical-align:top}
th{background:#ECEFF1;font-weight:700}
tr:nth-child(even) td{background:#FAFAFA}
img{max-width:100%%;border:1px solid #DDD}
.khung-cuon-bang{overflow-x:auto}
.khung-cuon-bang table{width:auto;min-width:100%%}
code{background:#ECEFF1;padding:1px 4px;font-size:12px}
.canh-bao{background:#FFF6E5;border-left:5px solid #E8830C;padding:12px 16px;margin:14px 0}
.chu-giai{background:#F5F7FA;border-left:4px solid #90A4AE;padding:9px 14px;
          font-size:12.5px;color:#444;margin:10px 0}
</style>
</head>
<body>
<h1>Diễn giải SHAP, %(ten_hien)s</h1>
<p>Trang này diễn giải <strong>mô hình được chọn</strong> cho %(ten_hien_thuong)s: <code>%(ten_ch)s</code>, tức
<strong>%(ten_dep)s</strong> (%(mo_ta_loai)s). Mô hình được chọn là ứng viên có <b>R² trung bình cao nhất</b> trong %(n_uv)s
ứng viên (mục 1).</p>

<div class="mucluc"><strong>Mục lục.</strong>
<a href="#m1">1. Nguồn</a> ·
<a href="#m2">2. Đặc trưng ảnh hưởng mạnh nhất</a> ·
<a href="#m3">3. Đóng góp theo khối đặc trưng</a> ·
<a href="#m4">4. Biểu đồ đàn ong</a> ·
<a href="#m5">5. Độ vững của thứ hạng</a> ·
<a href="#m6">6. Bảng số</a> ·
<a href="#m7">7. Diễn giải tên đặc trưng</a> ·
<a href="#m8">8. Giới hạn của cách diễn giải này</a><br>
<b>Báo cáo liên quan.</b> <a href="../report_18model_overview/%(f_tq)s">Tổng quan các mô hình ứng viên</a> · <a href="../report_pipeline/%(f_qt)s">Quy trình huấn luyện</a> · <a href="../report_database/%(f_db)s">Cơ sở dữ liệu</a></div>

<div class="chu-giai"><strong>Hệ</strong> là một tổ hợp chất đi với nhau, không phân biệt thứ tự vai trò và tỉ lệ, thường có
nhiều điểm vì được đo ở nhiều điều kiện khác nhau (cùng khoá hệ với báo cáo cơ sở dữ liệu và quy trình huấn luyện).
<strong>SHAP là gì.</strong> SHAP gán cho mỗi đặc trưng của mỗi điểm một giá trị SHAP, nói đặc trưng đó
đã kéo dự đoán của chính điểm ấy lệch khỏi <b>giá trị cơ sở</b> bao nhiêu, theo đúng đơn vị của mục tiêu. Giá trị cơ sở là
%(co_so_la)s, xấp xỉ dự đoán trung bình trên dữ liệu học, ở đây bằng
<b>%(gia_tri_co_so)s</b> %(don_vi)s. Cộng giá trị cơ sở với mọi giá trị SHAP của một điểm thì ra đúng dự đoán của điểm ấy
(mục 1 ghi sai lệch đo được của phép cộng này). Lấy trị tuyệt đối rồi trung bình trên các điểm thì được
<code>|SHAP| trung bình</code> dùng để xếp hạng. Vì lấy trị tuyệt đối nên thứ hạng chỉ nói ĐỘ LỚN ảnh hưởng, không nói
chiều. ⚠ Giá trị SHAP ở đây tính bằng <code>TreeExplainer</code> chính xác theo đường rẽ của cây (chế độ
<code>tree_path_dependent</code>). Khi các đặc trưng <b>tương quan mạnh với nhau</b> thì cách chia phần đóng góp giữa
chúng phụ thuộc vào giả định của chính thuật toán, không có một đáp án duy nhất (mục 8).%(chu_ghep)s</div>

<div class="canh-bao">
<strong>⚠ Đọc trước khi dùng hình.</strong> Mô hình ở đây học trên <strong>trọn bộ dữ liệu</strong> (trừ tập theo dõi
dừng sớm nếu có, mục 1), đúng cho việc diễn giải và dự đoán, nhưng mọi đại lượng đo trên chính nó là
<strong>trong mẫu</strong>, không phải hiệu năng. %(cau_nguon_hn)s
<strong>R² trung bình %(r2_thuc_dung)s</strong>, trung bình R² trên %(n_thuc_dung)s phép giữ riêng chất theo vai ổn định thuộc ba họ
<code>giu_hba_*</code>, <code>giu_hbd_*</code>, <code>giu_ca_hai_*</code>. <strong>R² nhỏ nhất %(r2_nho_nhat)s</strong> là giá
trị thấp nhất trên %(n_tong_quat)s phép chia ổn định (%(n_tq_td)s phép giữ riêng chất theo vai và %(n_tq_tani)s phép phân tầng), đạt ở
%(phep_nho_nhat)s.
%(cau_hang)s
</div>

<h2 id="m1">1. Nguồn</h2>
<div class="khung-cuon-bang"><table>
<tr><th>Mô hình được chọn</th><td>%(dong_chon)s</td></tr>
<tr><th>%(tep_mo_hinh_th)s</th><td>%(duong_mo_hinh)s<br>mã <code>%(phien_ban_ma)s</code></td></tr>
<tr><th>Dữ liệu</th><td><code>%(file_du_lieu)s</code>, băm <code>%(bam)s</code></td></tr>
<tr><th>Số điểm</th><td>%(n_dong)s điểm, %(n_he)s hệ</td></tr>
<tr><th>Điểm huấn luyện bổ trợ</th><td>%(dong_phu)s</td></tr>
<tr><th>Số chiều đặc trưng</th><td>%(so_chieu)s cột theo khối: %(chieu_khoi)s (tên khối ở mục 3)</td></tr>
<tr><th>Cây</th><td>%(cay)s</td></tr>
<tr><th>Siêu tham số</th><td>%(tham_so)s</td></tr>
<tr><th>Điểm tính SHAP</th><td>%(cach_chon)s</td></tr>
<tr><th>Kiểm phép cộng</th><td>%(kiem_cong)s</td></tr>
<tr><th>Đơn vị mục tiêu</th><td>%(don_vi)s</td></tr>
</table></div>

<h3>Mô hình được chọn ra sao</h3>
<p>Luật chọn (ghi chú chọn mô hình của luận văn, hàm <code>de_xuat_theo_luat</code> của <code>NADES_AGENT/xuat_goi_winner.py</code>):
xếp %(n_uv)s ứng viên theo R² trung bình và chọn ứng viên có R² trung bình <b>cao nhất</b>. R² nhỏ nhất, trung vị và R² có trọng số
theo cỡ tập kiểm tra chỉ báo cáo kèm để đọc độ bền, không dùng để chọn. Bảng dưới đọc thẳng từ <code>tom_tat.json</code> của từng
ứng viên: năm ứng viên đứng đầu, dòng đậm là mô hình được chọn.</p>
<div class="khung-cuon-bang"><table><tr><th>Hạng</th><th>Ứng viên</th><th>Nhóm</th><th>R² trung bình</th><th>R² nhỏ nhất</th>
<th>Trung vị</th><th>R² trọng số</th></tr>%(bang_top)s</table></div>
<p>Ba mô hình chỉ dùng khối hỗ trợ được đưa vào danh sách ứng viên sau khi phân tích đóng góp của mô tả phân tử (ΔR² giữa ba bậc mô hình). %(cau_pd_sau)s</p>

<h2 id="m2">2. Đặc trưng ảnh hưởng mạnh nhất</h2>
<p>Cột dài hơn nghĩa là đặc trưng đó đẩy dự đoán đi xa hơn, tính trung bình trên các điểm tính SHAP. Nó đo ĐỘ LỚN của
ảnh hưởng, không nói chiều. Cột cam đỏ là đặc trưng thuộc mô tả phân tử chính (khối A, B, G), cột vàng nhạt viền nâu thuộc
khối hỗ trợ, mã khối ghi cạnh số ở đầu mỗi cột.</p>
<p>%(cau_so)s</p>
<img src="data:image/png;base64,%(anh_cot)s" alt="Biểu đồ cột SHAP">
<div class="chu-giai">Nhãn trên hình là tên tiếng Việt của đặc trưng. Bảng mục 6 là bản chữ đầy đủ của cùng bộ số, kèm
khối và tên trong mã. Mục 7 giải nghĩa từng kiểu tên. Không số liệu nào của mục này chỉ nằm trong ảnh.%(cau_cot_cat)s</div>

<h2 id="m3">3. Đóng góp theo khối đặc trưng</h2>
<p>SHAP cộng được: phần đóng góp của <b>cả một khối</b> cho một điểm là tổng SHAP các cột của khối đó. Cột “Đóng góp” là
trung bình trên các điểm của trị tuyệt đối tổng ấy, đơn vị %(don_vi)s. Cột “Tỉ lệ” chia cho tổng các khối. Tên khối theo ghi
chú biểu diễn đặc trưng của luận văn.</p>
<div class="khung-cuon-bang"><table><tr><th>Khối</th><th>Tên</th><th>Số cột</th><th>Số cột có |SHAP| khác 0</th>
<th>Đóng góp</th><th>Tỉ lệ (%%)</th><th>Số cột trong %(top_n)s hạng đầu</th></tr>%(bang_khoi)s</table></div>
<p>%(cau_khoi)s</p>
<div class="canh-bao">⚠ Đây là phân chia <b>trong mẫu</b>: nó nói mô hình đã DỰA vào khối nào, không nói khối đó giúp dự
đoán chất chưa gặp bao nhiêu. %(cau_delta)s</div>

<h2 id="m4">4. Biểu đồ đàn ong</h2>
<p>Mỗi chấm là một điểm dữ liệu. Chấm nằm bên phải nghĩa là đặc trưng đó <em>làm tăng</em> dự đoán ở điểm ấy, bên trái
là làm giảm. Chấm đỏ sẫm là giá trị đặc trưng cao, chấm vàng là thấp, cam ở giữa, nên hình này đọc được cả chiều lẫn độ
lớn. Độ sáng của thang giảm đều từ vàng sang đỏ sẫm, nên bản in đen trắng vẫn giữ nghĩa: chấm tối là giá trị cao, chấm sáng là
giá trị thấp.
%(cau_nhi_phan)s</p>
%(cau_ong)s
%(cau_vat_ly)s
<img src="data:image/png;base64,%(anh_ong)s" alt="Biểu đồ đàn ong SHAP">
<div class="chu-giai">Trục hoành tính bằng %(don_vi)s. Tên đặc trưng trên hình là nhãn tiếng Việt, còn tên trong mã tương
ứng ở bảng mục 6.</div>

<h2 id="m5">5. Độ vững của thứ hạng</h2>
<p>%(cau_nua)s</p>
<div class="khung-cuon-bang"><table><tr><th>Đặc trưng</th><th>Tên trong mã</th><th>Hạng trên %(n_mau)s điểm</th>
<th>Hạng ở nửa thứ nhất</th><th>Hạng ở nửa thứ hai</th></tr>%(bang_nua)s</table></div>
%(khoi_phu)s
%(khoi_tv)s

<h2 id="m6">6. Bảng số</h2>
<p>Cùng bộ số với hình mục 2, dạng chữ, đơn vị %(don_vi)s.</p>
<div class="khung-cuon-bang">
<table><tr><th>Hạng</th><th>Đặc trưng</th><th>Khối</th><th>Tên trong mã</th><th>|SHAP| trung bình</th></tr>
%(hang)s
</table></div>

<hr>
<h2 id="m7">7. Diễn giải tên đặc trưng</h2>
<p>Bảng sinh từ chính bộ tên có mặt ở mục 6. Bộ dựng kiểm trước khi ghi rằng <b>mọi</b> cột của ma trận đặc trưng (không
chỉ %(top_n)s hạng đầu) đều thuộc một kiểu tên có nghĩa và có nhãn tiếng Việt.</p>
<div class="khung-cuon-bang">%(bang_ten)s</div>

<hr>
<h2 id="m8">8. Giới hạn của cách diễn giải này</h2>
<div class="canh-bao">
<ul>
<li><strong>Vân tay gần như không diễn giải trực tiếp được.</strong> %(cau_bit)s</li>
<li><strong>SHAP nói mô hình, không nói tự nhiên.</strong> Nó mô tả mô hình này đã dựa vào cái gì, không chứng minh quan
hệ nhân quả hoá lý.</li>
<li><strong>Đặc trưng tương quan chia nhau công.</strong> Khi hai đặc trưng đi đôi, SHAP chia phần đóng góp giữa chúng,
nên thứ hạng của từng cái riêng lẻ không ổn định.%(cau_lap)s</li>
%(cau_te_hang)s
<li><strong>Trong mẫu.</strong> %(cau_hoc)s</li>
%(cau_mau_gioi_han)s
%(cau_ghep_gioi_han)s
</ul>
</div>
</body>
</html>"""


if __name__ == "__main__":
    sys.exit(main())
