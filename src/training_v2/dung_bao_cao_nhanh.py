# -*- coding: utf-8 -*-
"""Dựng báo cáo TỔNG QUAN so sánh 28 mô hình ứng viên cho MỘT nhánh (flow mới, viết lại 06/10/2026).

⭐ QUY TẮC VIẾT + QUY TRÌNH SOÁT: `data/training_v2/QUY_TAC_VIET_BAO_CAO_NHANH.md` (mục 4.1).
   Sửa bộ dựng này thì sửa luôn tệp đó (mục 7 và mục 10).

THIẾT KẾ ĐANG DÙNG (đọc từ MÃ và tệp kết quả, không gõ số)
-----------------------------------------------------------
* 28 ỨNG VIÊN mỗi nhánh: 18 mô hình đơn `<tt>__<nền>[_peoe]` · 7 mô hình ghép `ENSEMBLE__E1__<nền>[_peoe]`, `ENSEMBLE__E2`
  (`tinh_ensemble.py`) · 3 mô hình chỉ dùng khối hỗ trợ `<tt>__khoi_ho_tro`. Thêm 3 mốc `<tt>__chi_dieu_kien` để so, KHÔNG phải
  ứng viên. Danh sách và chỉ số lấy từ `NADES_AGENT/xuat_goi_winner.bang_xep_hang` (một nguồn với bảng tác giả dùng để chốt).
* Đề xuất theo luật chọn HIỆN HÀNH (R² trung bình cao nhất trong 28 ứng viên, đã chốt 12/10/2026): `xuat_goi_winner.de_xuat_theo_luat`.
  Luật ban đầu "ưu tiên mô hình gọn" (bậc thang 0,01) chỉ để khai hậu kiểm: `xuat_goi_winner.de_xuat_bac_thang_0710`, chuỗi lý do
  của nó được tách số và viết lại cho tự nhiên. KHÔNG viết lại luật nào. Mô hình được chọn: `NADES_AGENT/CAU_HINH_WINNER.json`
  (đã chốt). Khác đề xuất theo luật thì báo đỏ.
* ΔR² hai bậc: `<nhánh>/DELTA_R2_HAI_BAC.json` (`tinh_delta_r2_hai_bac.py`), đối chiếu lại với `tom_tat.json` hiện hành.
* 27 phép chia (`CH.danh_sach_phep_chia`), phép không ổn định ghi "chỉ tham khảo" hoặc "trống", không vào chỉ số.

⚠⚠ BA ĐIỀU BẮT BUỘC, đều là án lệ đã trả giá
--------------------------------------------
1. **Chỉ đọc kết quả CÒN HIỆU LỰC.** Mô hình đơn, khối hỗ trợ, mốc: so vân tay với mã, dữ liệu và bộ siêu tham số đang sống.
   Mô hình ghép: mọi thành viên phải hợp lệ và vân tay thành viên ghi trong tệp ghép phải trùng vân tay hiện hành của thành viên.
   Lệch thì loại và KHAI, không lặng lẽ trộn số.
2. **Không viết "cấu hình dẫn đầu bền vững"** khi thứ hạng đổi theo tiêu chí. Báo cáo tự tính và tự chèn cảnh báo.
3. **Không có số gõ tay.** Mọi số đọc từ đĩa; mọi câu nhận định sinh từ số và có nhánh điều kiện.

Chạy từ thư mục gốc DES_MPL:
    python src/training_v2/dung_bao_cao_nhanh.py --nhanh co2
"""
from __future__ import annotations

import argparse
import base64
import importlib
import io
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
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
from src.training_v2 import chia_du_lieu as CD      # noqa: E402
from src.training_v2 import dac_trung as DT         # noqa: E402
from src.training_v2 import engine as EN            # noqa: E402

# Ten file theo quy uoc cay ket qua (giu "18model" trong ten tep de lien ket cheo khong gay).
TEN_FILE = {"te": "te_true", "co2": "co2_solubility",
            "visc": "viscosity", "cond": "conductivity"}

# Ten tep THAT cua bon bao cao, mot nguon su that duy nhat.
TEN_BAO_CAO = {
    "co2": {"tq": "co2_solubility_18model_report.html",
            "db": "co2_database_report.html",
            "shap": "shap_report_co2.html",
            "qt": "co2_solubility_training_pipeline_report.html"},
    "te": {"tq": "te_true_18model_report.html",
           "db": "te_database_report.html",
           "shap": "shap_report_te_true.html",
           "qt": "te_training_pipeline_report.html"},
    "visc": {"tq": "viscosity_18model_report.html",
             "db": "viscosity_database_report.html",
             "shap": "shap_report_viscosity.html",
             "qt": "viscosity_training_pipeline_report.html"},
    "cond": {"tq": "conductivity_18model_report.html",
             "db": "conductivity_database_report.html",
             "shap": "shap_report_conductivity.html",
             "qt": "conductivity_training_pipeline_report.html"},
}

TEN_THUAT_TOAN = {"catboost": "CatBoost", "xgb": "XGBoost", "rf": "Random Forest"}   # 01/11/2026: như đề cương V15 (trước "Rừng ngẫu nhiên")
TEN_NEN = {"morgan_only": "Morgan", "rdkit_only": "RDKit", "morgan_rdkit": "Morgan+RDKit"}

# Nhóm ứng viên (từ gọn đến phức tạp; cũng là bốn bậc của luật ban đầu `de_xuat_bac_thang_0710`); 0 = mốc, không phải ứng viên.
# Từ 12/10/2026 luật chọn KHÔNG còn dùng nhóm: chọn R² trung bình cao nhất trên cả 28 ứng viên; nhóm chỉ để tô màu, đếm, mô tả.
TEN_BAC = {0: "mốc", 1: "khối hỗ trợ", 2: "đơn", 3: "E1", 4: "E2"}
TEN_BAC_DAI = {1: "mô hình chỉ dùng khối hỗ trợ", 2: "mô hình đơn có mô tả phân tử",
               3: "E1, ghép 3 thuật toán trên cùng biểu diễn", 4: "E2, ghép cả 18 mô hình đơn"}
MO_TA_BAC = {1: "mỗi ứng viên 1 mô hình, không mô tả phân tử", 2: "mỗi ứng viên 1 mô hình",
             3: "mỗi ứng viên ghép 3 mô hình", 4: "ghép 18 mô hình"}
# 15/10/2026 tối (soát hình): E1 lam #1565C0 và E2 lục lam #00838F gần màu σ, CO₂ (mau_hinh) nên đổi sang nâu và hồng sẫm.
MAU_BAC = {1: "#6A1B9A", 2: "#1A1A2E", 3: "#8C510A", 4: "#AD1457", 0: "#777777"}
# Quyết định của tác giả NGOÀI luật chọn sau ngày chốt (in thêm ở tổng quan, quy trình, SHAP). Hiện KHÔNG có: cả bốn tính chất dùng
# đúng đề xuất của luật hiện hành. (12/10/2026, soát lượt 10: bỏ bản chép logic bậc thang `_cau_ghi_them`, vốn chỉ chạy khi có
# quyết định ngoài luật; luật nay chỉ lấy từ `xuat_goi_winner`.) Quy trình và SHAP import tên này.
GHI_THEM_CHOT = {}

# Luật chọn HIỆN HÀNH (GHI_CHU_CHON_WINNER_LUAN_VAN.md mục 3): R² trung bình CAO NHẤT trong 28 ứng viên, đổi SAU khi có kết quả cả bốn
# tính chất (hậu kiểm, phải khai). Ngày đổi là sự kiện, không phải số kết quả.
NGAY_DOI_LUAT = "12/10/2026"
NHANH_THU_TU = ("cond", "co2", "te", "visc")
KY_HIEU = {"cond": "σ", "co2": "CO₂", "te": "Tₑ", "visc": "η"}
# 15/10/2026 (TRUC_QUAN_HOA_DATA.md mục 2, phần 1 mục 4.1): màu, hình điểm, thang màu dùng chung ở MỘT mô-đun
# `mau_hinh.py` (bốn bộ dựng, slide, ứng dụng web cùng dùng). Màu của tính chất là màu chính của mọi hình trong báo cáo của tính
# chất đó; nhóm không được nhấn để xám.
from src.training_v2 import mau_hinh as MH          # noqa: E402
MAU_TINH_CHAT, DIEM_TINH_CHAT = MH.MAU_TINH_CHAT, MH.DIEM_TINH_CHAT

# 13/10/2026 (LUAT_VIET_VAN.md): nhãn nhóm hoá học của `src/common/chem_family.py` (mô đun dùng chung với mô hình, KHÔNG sửa) đổi
# cách viết khi HIỂN THỊ trong câu văn, bảng, hình của báo cáo: bỏ "/" và "&", tên viết thường giữa câu. Logic (so nhóm, đếm,
# HO_HAP_THU_HOA_HOC) vẫn dùng nhãn gốc. Bộ dựng dữ liệu, quy trình import `ho_hien` từ đây.
NHAN_HO_HIEN = {
    "Choline & dẫn xuất": "choline và dẫn xuất", "Betaine/Zwitterion": "betaine (ion lưỡng cực)",
    "Amoni bậc 4": "amoni bậc 4", "Amoni proton hoá": "amoni proton hoá", "Imidazolium": "imidazolium",
    "Pyridinium": "pyridinium", "Phosphonium": "phosphonium", "Sulfonium": "sulfonium", "Onium khác": "onium khác",
    "Azole": "azole", "Amino acid": "amino acid", "Acid sulfonic": "acid sulfonic", "Đường/Polyol": "đường, polyol",
    "Acid carboxylic mạch dài": "acid carboxylic mạch dài", "Acid carboxylic": "acid carboxylic", "Amide/Urea": "amide, urê",
    "Phenol": "phenol", "Diol": "diol", "Amine": "amine", "Ester": "ester", "Ether": "ether", "Nitrile": "nitrile",
    "Ketone": "ketone", "Aldehyde": "aldehyde", "Phosphine oxide": "phosphine oxide", "Alcohol": "alcohol", "Nước": "nước",
    "Muối vô cơ/halide": "muối vô cơ, halide", "Khác": "khác", "Không xác định": "không xác định"}


def ho_hien(h, dau_cau=False):
    """Nhãn nhóm hoá học để hiển thị; `dau_cau=True` viết hoa chữ đầu (ô bảng, nhãn hình, đầu câu)."""
    s = NHAN_HO_HIEN.get(h) or str(h).replace("/", ", ").replace(" & ", " và ")
    return s[:1].upper() + s[1:] if dau_cau else s


def hai_luat(nhanh, hang=None):
    """(đề xuất luật hiện hành, đề xuất luật ban đầu, chuỗi lý do của luật ban đầu) — gọi THẲNG hai hàm của `xuat_goi_winner`
    (`de_xuat_theo_luat`, `de_xuat_bac_thang_0710`), không viết lại luật."""
    XG = _xgw()
    if hang is None:
        hang = XG.bang_xep_hang(nhanh, EN.KET_QUA)
    moi, _ = XG.de_xuat_theo_luat(hang)
    cu, ly_do_cu = XG.de_xuat_bac_thang_0710(hang)
    return moi, cu, ly_do_cu


def bang_hai_luat():
    """Bốn tính chất: [(nhánh, đề xuất luật hiện hành, chỉ số, luật ban đầu sẽ chọn, chỉ số)], chỉ số đọc từ `tom_tat.json` qua
    `bang_xep_hang`. Nhánh chưa đủ 28 ứng viên có số thì ghi None (không nhận định)."""
    XG = _xgw()
    ra = []
    for n in NHANH_THU_TU:
        if n not in CH.NHANH:
            continue
        hang = XG.bang_xep_hang(n, EN.KET_QUA)
        uv = [(t, s_) for t, l, s_ in hang if l != "tham chiếu"]
        so = {t: s_ for t, s_ in uv if s_ and s_.get("r2_thuc_dung") is not None}
        if len(so) < len(uv):
            ra.append((n, None, None, None, None))
            continue
        moi, cu, _ = hai_luat(n, hang)
        ra.append((n, moi, so.get(moi), cu, so.get(cu)))
    return ra


def html_bang_hai_luat(nhanh_nay=None):
    """Bảng HTML đối chiếu hai luật trên bốn tính chất (cùng nguồn cho tổng quan, quy trình, SHAP)."""
    dong = []
    for n, moi, sm, cu, sc in bang_hai_luat():
        ten_n = KY_HIEU.get(n, n) + (" (nhánh này)" if n == nhanh_nay else "")
        if moi is None:
            dong.append("<tr><td>%s</td><td colspan='3'>chưa đủ kết quả của 28 ứng viên</td></tr>" % ten_n)
            continue
        dong.append("<tr><td>%s</td><td><code>%s</code> · %s · %s</td><td>%s</td><td>%s</td></tr>"
                    % (ten_n, moi, vi(sm["r2_thuc_dung"]), vi(sm["r2_nho_nhat"]),
                       "cùng mô hình" if cu == moi else "<code>%s</code> · %s · %s" % (cu, vi(sc["r2_thuc_dung"]),
                                                                                       vi(sc["r2_nho_nhat"])),
                       "không" if cu == moi else "có"))
    return ("<div class='khung-cuon-bang'><table><tr><th>Tính chất</th><th>Luật hiện hành chọn (R² trung bình · R² nhỏ nhất)"
            "</th><th>Luật ban đầu (ưu tiên mô hình gọn) sẽ chọn</th><th>Đổi luật có đổi mô hình</th></tr>%s</table></div>"
            % "".join(dong))


def _ly_do_hien(s):
    """Lý do của engine ghi 'có tập kiểm tra từ 30 dòng' nhưng luật thật là đủ N_TEST dòng VÀ đủ N_HE hệ (engine loại hạt giống
    dưới 3 hệ). Engine nằm trong vân tay nên sửa chữ ở đây, không sửa engine (soát lượt 5, 07/10/2026)."""
    import re as _re_
    s = (s or "").replace("chỉ 0 hạt giống", "không hạt giống nào")
    return _re_.sub(r"có tập kiểm tra từ (\d+) dòng", r"có tập kiểm tra đủ \1 điểm và %d hệ" % CH.N_HE_MOI_HAT_GIONG, s)


# Mục tiêu viết cho người đọc: tên tính chất, đơn vị đo, thang mô hình học và chấm (khớp `dac_trung.muc_tieu`).
MUC_TIEU_HIEN = {
    # 13/10/2026: bỏ dấu chấm phẩy (chuỗi này chèn giữa câu ở cả bốn báo cáo nên nối bằng ", còn")
    "co2": "Độ tan CO₂, đo bằng phần mol x(CO₂), còn mô hình học và chấm trên ln x(CO₂)",
    # 22/10/2026 (tác giả): Tₑ chỉ gọi "nhiệt độ cộng tinh", ở một thành phần ghi "đo tại từng thành phần trên đường lỏng"
    # 30/10/2026 (tác giả, quét lượt 4-6, mục I): theo đề cương Mục 3, “nhiệt độ đo ở từng tỉ lệ phối trộn, tức các điểm trên
    # đường lỏng”. Chỉ đổi lớp hiển thị, cau_hinh.py không đụng.
    "te": "Nhiệt độ cộng tinh Tₑ (K), dữ liệu là nhiệt độ đo ở từng tỉ lệ phối trộn, tức các điểm trên đường lỏng "
          "(không chỉ điểm cộng tinh), "
          "mô hình học và chấm trên chính giá trị này, không biến đổi",
    "visc": "Độ nhớt η (cP, tức mPa·s), còn mô hình học và chấm trên log₁₀ η",
    "cond": "Độ dẫn điện σ (mS/cm), còn mô hình học và chấm trên ln(1 + σ)",
}
NGUONG_LUAT = 0.01          # cỡ chênh để VIẾT câu (ΔR², luật ban đầu); bằng xuat_goi_winner.NGUONG_BAC của luật ban đầu (kiểm trùng trong main)

# ⚠ So ca bo sieu tham so va khai bao nhanh, khong chi nam khoa (doi bo sieu tham so ma luoi con tren dia thi phai bi loai).
KHOA_VAN_TAY = ("phien_ban_ma", "bam_ma", "bam_khai_bao_chung", "bam_du_lieu",
                "file_du_lieu", "sieu_tham_so", "khai_bao_nhanh")

# Nhan hien thi cho phep chia KHONG on dinh (tác giả 26/09: danh gia DU cac phep chia khai bao o moi nhanh).
NHAN_TRANG_THAI = {"on_dinh": "ổn định", "tham_khao": "chỉ tham khảo",
                   "trong": "trống", "loi_thoi": "lỗi thời", "chua_chay": "chưa chạy"}

# Số mục, một chỗ: câu dẫn chiếu "xem mục N" sinh từ đây để không trôi khi thêm mục.
# 15/10/2026: mục 8 đổi từ radar sang hình chấm (khoá "ra" thành "cham").
M = {"dl": 1, "xh": 2, "dt": 3, "nh": 4, "dc": 5, "tn": 6, "pe": 7, "cham": 8, "bs": 9, "nhom": 10}

# 15/10/2026 (TRUC_QUAN_HOA_DATA.md mục 1, 5; phần 1 mục 4.3, 4.8): thang của bản đồ nhiệt R² là thang TUẦN TỰ có độ
# sáng tăng đều (cividis: xanh thẫm ở R² 0, vàng ở R² 1), giữ thứ tự khi in xám và đọc được với người mù màu. Ô ổn định có R² âm
# và ô "chỉ tham khảo": nền xám nhạt gạch chéo, vẫn ghi số. Ô "trống": nền xám.
THANG_R2 = MH.THANG_TUAN_TU
MAU_O_GACH, MAU_GACH, MAU_O_TRONG = MH.MAU_O_GACH, MH.MAU_GACH, MH.MAU_O_TRONG
# Họ phép chia để nhóm cột (bản đồ nhiệt) và nhóm hàng (hình chấm PEOE), nguyên lý gần nhau (B4 tr.45). Khoá là tiền tố tên phép chia
# của `CH.danh_sach_phep_chia`; họ xếp theo lần xuất hiện đầu tiên trong khai báo, trong họ giữ thứ tự khai báo.
HO_PHEP_CHIA = (("ngau_nhien", "ngẫu nhiên"), ("giu_hba_", "giữ chất nhận"), ("giu_hbd_", "giữ chất cho"),
                ("giu_ca_hai_", "giữ cả hai"), ("giu_mot_trong_hai_", "giữ ít nhất một"),
                ("tanimoto_hba_", "phân tầng chất nhận"), ("tanimoto_hbd_", "phân tầng chất cho"),
                ("ion_hba_", "giữ ion"), ("x3_exact_", "x3 cố định"))


def _xgw():
    """`NADES_AGENT/xuat_goi_winner.py` — chỉ IMPORT hàm (bang_xep_hang, de_xuat_theo_luat), không sửa."""
    p = str(GOC / "NADES_AGENT")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module("xuat_goi_winner")


def _tach_nen(s):
    return (s[:-5], True) if s.endswith("_peoe") else (s, False)


def ung_vien_tu_ten(ten: str, loai: str) -> dict:
    """Một dòng của `bang_xep_hang` -> mô tả ứng viên: thư mục, bậc, cấu hình, tên hiển thị."""
    if loai == "ensemble":
        if ten == "E2":
            return {"ten_ch": ten, "thu_muc": "ENSEMBLE__E2", "loai": loai, "bac": 4, "cau_hinh": None,
                    "ten": "E2 toàn lưới"}
        nen, peoe = _tach_nen(ten[len("E1__"):])
        return {"ten_ch": ten, "thu_muc": "ENSEMBLE__" + ten, "loai": loai, "bac": 3,
                "cau_hinh": {"nen": nen, "peoe": peoe},
                "ten": "E1 %s%s" % (TEN_NEN[nen], "+PEOE" if peoe else "")}
    tt, nen_p = ten.split("__", 1)
    nen, peoe = _tach_nen(nen_p)
    ch = {"thuat_toan": tt, "nen": nen, "peoe": peoe}
    if loai == "khối hỗ trợ":
        return {"ten_ch": ten, "thu_muc": ten, "loai": loai, "bac": 1, "cau_hinh": ch,
                "ten": "%s khối hỗ trợ" % TEN_THUAT_TOAN[tt]}
    if loai == "tham chiếu":
        return {"ten_ch": ten, "thu_muc": ten, "loai": loai, "bac": 0, "cau_hinh": ch,
                "ten": "%s mốc" % TEN_THUAT_TOAN[tt]}
    return {"ten_ch": ten, "thu_muc": ten, "loai": loai, "bac": 2, "cau_hinh": ch,
            "ten": "%s %s%s" % (TEN_THUAT_TOAN[tt], TEN_NEN[nen], "+PEOE" if peoe else "")}


def _o_khong_on_dinh(nhanh, thu_muc, pc, v, moi):
    """Ô không ổn định, tách RIÊNG khỏi `theo` để không lọt vào chỉ số nào.

    `tham_khao`: có hạt giống đủ dòng kiểm tra nhưng chưa đủ ngưỡng ổn định; engine vẫn huấn luyện và ghi R² kèm cờ
    `chi_tham_khao`. `trong`: không hạt giống nào đủ dòng, không có số. `loi_thoi`: vân tay của ô lệch mã/dữ liệu.
    """
    o = {"ly_do": v.get("ly_do", ""), "n_hat_giong": v.get("n_hat_giong_tham_khao", 0)}
    vt = v.get("van_tay")
    if vt and moi and any(vt.get(k) != moi.get(k) for k in KHOA_VAN_TAY):
        o["trang_thai"] = "loi_thoi"
        return o
    if not (v.get("chi_tham_khao") and v.get("r2_tham_khao_trung_binh") is not None):
        o["trang_thai"] = "trong"
        return o
    o.update(trang_thai="tham_khao", r2=v["r2_tham_khao_trung_binh"],
             n_test=statistics.mean(v.get("n_test_tham_khao") or [0]))
    # RMSE, MAE lấy đúng các hạt giống engine đã giữ cho ô tham khảo
    bo = {x.get("seed") for x in (v.get("hat_giong_bi_loai") or [])}
    rr, mm = [], []
    for sd in sorted((EN.KET_QUA / nhanh / thu_muc / pc).glob("seed_*/ket_qua.json")):
        try:
            if int(sd.parent.name.split("_")[1]) in bo:
                continue
            k = json.loads(sd.read_text(encoding="utf-8"))
            rr.append(k["test"]["rmse"])
            mm.append(k["test"]["mae"])
        except Exception:
            pass
    if rr:
        o["rmse"], o["mae"] = statistics.mean(rr), statistics.mean(mm)
    return o


def _theo_phep_chia(nhanh, thu_muc, d, tat_ca_pc, moi):
    """Tách `theo` (chỉ phép chia ỔN ĐỊNH, dùng cho mọi chỉ số và hình) và `khac` (không ổn định, chỉ để hiển thị)."""
    theo, khac = {}, {}
    tpc = d.get("theo_phep_chia") or {}
    for pc in tat_ca_pc:
        if pc not in tpc:
            khac[pc] = {"trang_thai": "chua_chay", "ly_do": "không có trong tom_tat.json", "n_hat_giong": 0}
    for pc, v in tpc.items():
        if v.get("trang_thai") != "on_dinh":
            khac[pc] = _o_khong_on_dinh(nhanh, thu_muc, pc, v, moi)
            continue
        m = {"r2": v.get("r2_trung_binh"), "sd": v.get("r2_do_lech_chuan"),
             "n_test": v.get("n_test_trung_binh"), "rmse": None, "mae": None,
             "n_hat_giong": v.get("n_hat_giong")}
        # ⚠⚠ PHAI loai dung nhung hat giong ma engine da loai, neu khong RMSE/MAE gop ca hat giong BI LOAI trong khi o R2 ben
        # canh thi khong (vd xgb__rdkit_only/giu_hba_5: seed_123 bi loai co R2 -1,2312 keo RMSE len 0,8820 thay vi 0,8130).
        # Mo hinh ghep chi co thu muc seed cho hat giong ma MOI thanh vien deu co, nen khong can danh sach loai.
        bo = {x.get("seed") for x in (v.get("hat_giong_bi_loai") or [])}
        rr, mm = [], []
        for sd in sorted((EN.KET_QUA / nhanh / thu_muc / pc).glob("seed_*/ket_qua.json")):
            try:
                if int(sd.parent.name.split("_")[1]) in bo:
                    continue
                k = json.loads(sd.read_text(encoding="utf-8"))
                rr.append(k["test"]["rmse"])
                mm.append(k["test"]["mae"])
            except Exception:
                pass
        if rr:
            m["rmse"], m["mae"] = statistics.mean(rr), statistics.mean(mm)
        theo[pc] = m
    return theo, khac


def nap(nhanh):
    """Đọc 28 ứng viên + 3 mốc theo đúng danh sách `bang_xep_hang`. Trả về (ứng viên, mốc, bị loại, bảng gốc)."""
    hang = _xgw().bang_xep_hang(nhanh, EN.KET_QUA)
    tat_ca_pc = [t[0] for t in CH.danh_sach_phep_chia(nhanh)]
    ung, moc, loai = [], [], []
    for ten, loai_, t in hang:
        u = ung_vien_tu_ten(ten, loai_)
        f = EN.KET_QUA / nhanh / u["thu_muc"] / "tom_tat.json"
        if t is None or not f.exists():
            loai.append((ten, "chưa chạy"))
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        cs = d.get("chi_so") or {}
        if cs.get("r2_thuc_dung") is None:
            loai.append((ten, "thiếu chỉ số"))
            continue
        vt = cs.get("van_tay", {})
        moi = {}
        if u["bac"] != 3 and u["bac"] != 4:
            moi = EN._van_tay(nhanh, u["cau_hinh"], vt.get("n_dong", -1), vt.get("so_chieu", -1))
            lech = [k for k in KHOA_VAN_TAY if vt.get(k) != moi.get(k)]
            if lech:
                loai.append((ten, "vân tay lệch ở " + ", ".join(lech)))
                continue
        theo, khac = _theo_phep_chia(nhanh, u["thu_muc"], d, tat_ca_pc, moi)
        u.update(chi_so=cs, xh=t, theo=theo, khac=khac, van_tay=vt)
        (moc if u["bac"] == 0 else ung).append(u)
    # Mô hình ghép: mọi thành viên phải hợp lệ, và vân tay thành viên GHI trong tệp ghép phải trùng vân tay hiện hành.
    don = {u["ten_ch"]: u for u in ung if u["bac"] == 2}
    giu = []
    for u in ung:
        if u["bac"] in (3, 4):
            tv = u["chi_so"].get("thanh_vien") or []
            ghi = (u["van_tay"] or {}).get("thanh_vien") or {}
            lech = [x for x in tv if x not in don or ghi.get(x) != don[x]["van_tay"]]
            if not tv or lech:
                loai.append((u["ten_ch"], "thành viên lỗi thời hoặc thiếu: %s" % ", ".join(lech[:4])))
                continue
        giu.append(u)
    return giu, moc, loai, hang


def anh(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode("ascii")


def _mau_chu(rgba) -> str:
    """Màu chữ đọc được trên nền đã cho: trắng nếu nền tối, đen nếu nền sáng (trọng số độ sáng cảm nhận)."""
    r, g, b = rgba[0], rgba[1], rgba[2]
    # 15/10/2026 tối: ngưỡng 0,45 (trước 0,55): nền xám vừa (R² khoảng 0,5 trên cividis) đọc rõ hơn với chữ đen
    return "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.45 else "black"


def _nhan_so(v) -> str:
    """Nhãn trục theo ĐÚNG quy ước số kiểu Việt, dùng chung hàm `vi()`.

    ⚠⚠ Đừng dùng `("%g" % v).replace(".", ",")`: nó cho dấu trừ U+002D và không nhóm hàng nghìn, và lỗi chỉ lộ khi NHÌN ảnh.
    """
    if v == int(v):
        return vi(int(v), 0)
    t = ("%.6f" % abs(v)).rstrip("0")
    le = max(1, len(t.split(".")[1]))
    return vi(v, min(le, 4))


def _dinh_dang_truc_viet(ax, truc="y"):
    """Bat moi vach so tren truc hien dau phay thap phan, dung kieu Viet."""
    from matplotlib.ticker import FuncFormatter
    ham = FuncFormatter(lambda v, _: _nhan_so(v))
    if "x" in truc:
        ax.xaxis.set_major_formatter(ham)
    if "y" in truc:
        ax.yaxis.set_major_formatter(ham)


def so_le(*gia_tri):
    """Số chữ số thập phân theo ĐỘ LỚN của đại lượng: < 10 giữ 4, < 1.000 giữ 2, còn lại 1; cả bảng dùng chung một số lẻ."""
    import math
    m = 0.0
    for g in gia_tri:
        for x in (g if isinstance(g, (list, tuple)) else [g]):
            if x is not None and isinstance(x, (int, float)) and math.isfinite(x):
                m = max(m, abs(float(x)))
    return 4 if m < 10 else (2 if m < 1000 else 1)



def _so_che_tm():
    """08/10/2026: tóm tắt thí nghiệm che Tm, đọc khối 'mọi phép Thực dụng ổn định' của
    results/thi_nghiem_che_tm_te/tong_hop_0810.txt (do thi_nghiem_che_tm_te_0710.py ghi). Thiếu tệp thì trả None (câu chung vẫn đúng).
    13/10/2026: trả các phần đã định dạng (dict) để `cau_che_tm` tách thành ba câu: kết quả, mẫu số, hệ quả."""
    p = GOC / "results" / "thi_nghiem_che_tm_te" / "tong_hop_0810.txt"
    if not p.exists():
        return None
    dong = p.read_text(encoding="utf-8-sig").splitlines()
    m = re.search(r"trên (\d+)", dong[0]) if dong else None
    du, che, khoi, ten_mh = [], [], False, []
    for d in dong:
        if d.startswith("== "):
            if khoi:
                break
            khoi = "mọi phép Thực dụng ổn định" in d
            continue
        so = re.findall(r"R²\s+(-?[\d.]+)\s+MAE\s+([\d.]+)", d) if khoi else []
        if len(so) == 4:
            du.append(tuple(float(x) for x in so[0]))
            che += [tuple(float(x) for x in s) for s in so[1:3]]
            ten_mh.append(d.split()[0])          # 21/10/2026: tên mô hình đã thử, cột đầu của dòng
    if not du:
        return None
    r_du, m_du = [a for a, _ in du], [b for _, b in du]
    r_che, m_che = [a for a, _ in che], [b for _, b in che]
    # 08/10/2026 tối (soát lượt 2 #6): thí nghiệm học LẠI trên ít lượt hơn bảng sai số theo độ phủ Tm (mọi lượt của lưới), nói rõ
    # mẫu số để hai MAE "đủ Tm" không bị đọc là mâu thuẫn; hạt giống đọc từ ket_qua.jsonl, không gõ cứng.
    hg = set()
    f_kq = p.parent / "ket_qua.jsonl"
    if f_kq.exists():
        for d in f_kq.read_text(encoding="utf-8").splitlines():
            if d.strip():
                hg.add(json.loads(d).get("seed"))
    hg.discard(None)
    mau = ""
    if m:
        mau = "mỗi mô hình học lại trên %s cặp phép chia và hạt giống" % m.group(1)
        if hg:
            mau += " (%s hạt giống %s)" % (vi(len(hg), 0), ", ".join(str(x) for x in sorted(hg)))
    return {"mau": mau, "mo_hinh": ten_mh,
            "du": "R² từ %s đến %s, MAE từ %s đến %s K" % (vi(min(r_du), 3), vi(max(r_du), 3), vi(min(m_du), 1), vi(max(m_du), 1)),
            "che": "R² từ %s đến %s, MAE từ %s đến %s K" % (vi(max(r_che), 2), vi(min(r_che), 2), vi(min(m_che), 1),
                                                         vi(max(m_che), 1))}


# Câu hệ quả đã chốt 08/10 (QUY_TAC 4.1 mục 10, 4.3 mục 20): tổng quan và quy trình dùng CHUNG chữ này.
HE_QUA_THIEU_TM = ("nhiệt độ cộng tinh của cặp có cấu tử thiếu Tm nằm ngoài miền áp dụng (vùng dữ liệu vào mà mô hình được coi là "
                   "dự đoán đáng tin): công cụ Sàng lọc không xếp hạng các cặp này, công cụ Tính chất không báo số nhiệt độ cộng "
                   "tinh dự đoán")


SO_DEM = {1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm", 6: "sáu", 7: "bảy", 8: "tám", 9: "chín", 10: "mười"}


def _ghep_va(ds_):
    """["a", "b", "c"] -> "a, b và c" (không dùng dấu chấm phẩy)."""
    ds_ = [x for x in ds_ if x]
    return ds_[0] if len(ds_) == 1 else (", ".join(ds_[:-1]) + " và " + ds_[-1]) if ds_ else ""


def _mo_ta_mo_hinh_che_tm(ten_mh):
    """21/10/2026: nhóm các mô hình của thí nghiệm che Tm theo loại. Tên đọc từ `tong_hop_0810.txt` (cột đầu), mô hình được chọn
    của Tₑ đọc từ `NADES_AGENT/CAU_HINH_WINNER.json`; tên hiển thị qua `ung_vien_tu_ten`. Không gõ cứng tên mô hình."""
    try:
        f = GOC / "NADES_AGENT" / "CAU_HINH_WINNER.json"
        w = (json.loads(f.read_text(encoding="utf-8")).get("te") or {}).get("ten") if f.exists() else None
    except Exception:
        w = None
    nhom = {"khoi": [], "don": [], "ghep": [], "chon": []}
    for t in ten_mh:
        loai = ("ensemble" if (t.startswith("E1__") or t == "E2") else
                "khối hỗ trợ" if t.endswith("__khoi_ho_tro") else "đơn")
        try:
            hien = ung_vien_tu_ten(t, loai)["ten"]
        except Exception:
            hien = t
        nhom["chon" if t == w else {"ensemble": "ghep", "khối hỗ trợ": "khoi", "đơn": "don"}[loai]].append(hien)
    phan = []
    for k, nhan in (("khoi", "mô hình chỉ dùng khối hỗ trợ"), ("don", "mô hình đơn"), ("ghep", "mô hình ghép")):
        if nhom[k]:
            phan.append("%s %s (%s)" % (SO_DEM.get(len(nhom[k]), str(len(nhom[k]))), nhan, ", ".join(nhom[k])))
    if nhom["chon"]:
        phan.append("mô hình được chọn (%s)" % nhom["chon"][0])
    return _ghep_va(phan)


def cau_che_tm():
    """13/10/2026 (LUAT_VIET_VAN mục 2.3, không dồn điều kiện): câu thí nghiệm che Tm tách ba câu: kết quả, mẫu số, hệ quả cho hai
    công cụ. Tổng quan mục 10 và quy trình mục 20 cùng gọi hàm này.
    21/10/2026: nêu tên các mô hình đã thử (đọc từ tệp kết quả của thí nghiệm) và nói đúng phép che của thí nghiệm: kịch bản
    `che_hbd`, `che_hba` của `thi_nghiem_che_tm_te_0710.py` bỏ Tm của chất cho, hoặc của chất nhận, ở mọi dòng kiểm tra."""
    s = _so_che_tm()
    ten = (s or {}).get("mo_hinh") or []
    so_dem = SO_DEM.get(len(ten), str(len(ten)))
    kq = ("Thí nghiệm che Tm thử %s mô hình nhiệt độ cộng tinh: %s. " % (so_dem, _mo_ta_mo_hinh_che_tm(ten))) if ten else ""
    kq += ("Khi bỏ Tm của chất cho, hoặc của chất nhận, ở mọi điểm kiểm tra, %s đều cho R² âm"
           % ("cả %s mô hình" % so_dem if ten else "các mô hình nhiệt độ cộng tinh đã thử"))
    if s:
        kq += " (%s), trong khi lúc đủ Tm thì %s." % (s["che"], s["du"])
    else:
        kq += "."
    mau = (" Các số này lấy từ một thí nghiệm riêng, %s, nên mẫu số khác bảng sai số theo độ phủ Tm." % s["mau"]
           if s and s["mau"] else "")
    return kq + mau + " Vì vậy " + HE_QUA_THIEU_TM + "."


def vi(x, le=4):
    """Số kiểu Việt: dấu PHẨY thập phân, dấu CHẤM hàng nghìn, dấu trừ U+2212."""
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
    if am and float(t) == 0:
        am = False
    return ("−" if am else "") + ra


def dau(x, le=4):
    """Hiệu có dấu: +0,0136 hoặc −0,0204."""
    if x is None:
        return "—"
    s = vi(x, le)
    return s if s.startswith("−") else "+" + s


def _ten_hang(u, chon):
    return u["ten"] + (" ★" if chon is not None and u is chon else "")


def _to_mau_nhan(nhan_ds, ds):
    for nh, u in zip(nhan_ds, ds):
        nh.set_color(MAU_BAC[u["bac"]])
        if u["bac"] != 2:
            nh.set_fontweight("bold")


def ho_phep_chia(p):
    """Tên họ (kiểu) của một phép chia theo `HO_PHEP_CHIA`; tên lạ thì lấy phần trước số hạng cuối."""
    for tien_to, ten in HO_PHEP_CHIA:
        if p == tien_to or (tien_to.endswith("_") and p.startswith(tien_to)):
            return ten
    return p.rsplit("_", 1)[0]


def nhom_theo_ho(pcs_):
    """[(tên họ, [phép chia…])] theo lần xuất hiện đầu tiên của họ trong `pcs_`, trong họ giữ thứ tự của `pcs_`.
    15/10/2026 tối: họ Tanimoto xếp dễ → vừa → khó (cùng chiều với 5 → 20 % ở họ giữ chất và với câu chữ “dễ · vừa · khó”)."""
    _muc = {"de": 0, "vua": 1, "kho": 2}
    ra = {}
    for p in pcs_:
        ra.setdefault(ho_phep_chia(p), []).append(p)
    for k, v in ra.items():
        if all(x.startswith("tanimoto_") and x.rsplit("_", 1)[1] in _muc for x in v):
            v.sort(key=lambda x: _muc[x.rsplit("_", 1)[1]])
    return list(ra.items())


def _hai_dong(s):
    """Ngắt nhãn thành hai dòng ở khoảng trắng gần giữa nhất (nhãn nhóm hẹp hơn chữ)."""
    cach = [k for k, ch in enumerate(s) if ch == " "]
    if not cach:
        return s
    k = min(cach, key=lambda z: abs(z - len(s) / 2.0))
    return s[:k] + "\n" + s[k + 1:]


def _vi_tri_theo_nhom(nhom, khe):
    """Toạ độ của từng phép chia khi xếp theo nhóm, mỗi phép một đơn vị, giữa hai nhóm chèn thêm `khe` đơn vị trống."""
    vt, x = {}, 0.0
    for k, (_, ds_p) in enumerate(nhom):
        if k:
            x += khe
        for p in ds_p:
            vt[p] = x
            x += 1.0
    return vt


def ban_do_nhiet(ds, pcs, pcs_du, chon):
    """Bản đồ nhiệt 28 ứng viên × ĐỦ các phép chia khai báo (viết lại 15/10/2026 theo TRUC_QUAN_HOA_DATA.md mục 1, 5 và
    phần 1 mục 4.3).

    * Thang TUẦN TỰ `THANG_R2` (cividis) cố định từ 0 đến 1, độ sáng tăng đều theo R², nên bản in xám giữ đúng thứ tự (B4 tr.38–39)
      và mọi nhánh cùng một thang (B4 tr.27). Thang cũ `RdYlGn` (−0,2 đến 1) có hai đầu gần cùng độ sáng (L* 34,3 và 38,2), in xám
      không phân biệt R² −0,2 với 1, cặp đỏ, lục còn khó với người mù màu.
    * Ô ổn định có R² âm và ô "chỉ tham khảo": nền xám nhạt gạch chéo, VẪN ghi số, nên R² âm không bị cắt và thang không phải kéo
      xuống dưới 0 (B4 tr.40). Ô tham khảo ghi số in nghiêng, không ngoặc (07/10). Ô "trống": nền trắng viền xám, gạch ngang (15/10 tối).
    * Số R² trong mọi ô vì độ sáng là kênh kém chính xác nhất (B4 tr.21); màu chữ theo độ sáng ô (`_mau_chu`, B4 tr.31).
    * Cột nhóm theo kiểu phép chia (`nhom_theo_ho`), giữa các nhóm có khoảng trắng và nhãn nhóm phía trên (B4 tr.45). Thứ tự cột vì
      vậy khác bảng số mục 9 (bảng giữ thứ tự khai báo).
    * Thanh thang màu ghi "R²", hai đầu 0 và 1 (B6 tr.27).
    Trả về (ảnh, R² thấp nhất trên ô ỔN ĐỊNH, số ô ổn định có R² âm). Tên hàng tô màu theo nhóm ứng viên.
    """
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch, Rectangle
    ds = sorted(ds, key=lambda c: -c["chi_so"]["r2_thuc_dung"])
    nhom = nhom_theo_ho(pcs_du)
    xp = _vi_tri_theo_nhom(nhom, 0.3)
    # Số trong ô in bằng phông hẹp (Arial cỡ 6,5, có sẵn trên máy dựng; thiếu thì về DejaVu Sans cỡ 6): 27 cột cộng khoảng trắng
    # giữa nhóm chỉ còn khoảng 0,245 inch mỗi cột, “−1,19” cỡ 6 bằng DejaVu Sans rộng 0,241 inch nên hai số âm năm ký tự cạnh nhau
    # dính vào nhau (σ, 15/10); Arial cỡ 6,5 rộng 0,22 inch, chiều cao chữ thường ngang DejaVu Sans cỡ 6.
    phong_so, co_so = MH.phong_hep(6)
    # Số trong ô gạch chéo có nền đặc cùng màu ô để vạch gạch không cắt qua chữ số.
    nen_so_gach = dict(facecolor=MAU_O_GACH, edgecolor="none", pad=0.15)
    M_ = np.full((len(ds), len(pcs_du)), np.nan)
    for i, c in enumerate(ds):
        for j, p in enumerate(pcs_du):
            v = c["theo"].get(p, {}).get("r2")
            if v is not None:
                M_[i, j] = v
    cmap = plt.get_cmap(THANG_R2)
    norm = Normalize(vmin=0.0, vmax=1.0)
    cao = len(ds) * 0.36 + 2.6
    with plt.rc_context({"hatch.linewidth": 0.7}):
        fig, ax = plt.subplots(figsize=(9.7, cao))

        co_trong = False

        def _so_o(v):
            """Số trong ô: số âm làm tròn về 0 vẫn giữ dấu (ô gạch chéo báo âm), số năm ký tự in nhỏ hơn nửa cỡ để không
            chạm ô bên (15/10 tối).
            21/10/2026 (soát hình): |R²| từ 1 trở lên làm tròn một chữ số thập phân (“−1,2” thay “−1,19”), vì R² âm sâu
            chỉ cần đọc độ lớn, và số dài từ năm ký tự còn lại thu thêm một cỡ để không dính sang ô bên."""
            t = vi(v, 1 if abs(v) >= 1 else 2)
            if v < 0 and not t.startswith("−"):
                t = "−" + t
            return t, (co_so - 1.0 if len(t) >= 6 else co_so - 0.5 if len(t) >= 5 else co_so)

        # 21/10/2026: ô ổn định R² âm gạch chéo “////”, ô chỉ tham khảo gạch chéo ngược chiều để hai loại ô không đọc như một.
        def _o_gach(x, y, hatch="////"):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=MAU_O_GACH, edgecolor=MAU_GACH, hatch=hatch,
                                   linewidth=0, zorder=1))
        GACH_TK = "\\\\\\\\"

        for i, c in enumerate(ds):
            for j, p in enumerate(pcs_du):
                x, v = xp[p], M_[i, j]
                if v == v:
                    if v < 0:
                        _o_gach(x, i)
                        _t, _c = _so_o(v)
                        ax.text(x, i, _t, ha="center", va="center", fontsize=_c, family=phong_so, color="#1A1A1A",
                                bbox=nen_so_gach, zorder=3)
                        continue
                    nen = cmap(norm(min(v, 1.0)))
                    ax.add_patch(Rectangle((x - 0.5, i - 0.5), 1, 1, facecolor=nen, edgecolor="none", zorder=1))
                    _t, _c = _so_o(v)
                    ax.text(x, i, _t, ha="center", va="center", fontsize=_c, family=phong_so, color=_mau_chu(nen),
                            zorder=3)
                    continue
                o = c.get("khac", {}).get(p, {})
                if o.get("trang_thai") == "tham_khao":
                    _o_gach(x, i, GACH_TK)
                    _t, _c = _so_o(o["r2"])
                    ax.text(x, i, _t, ha="center", va="center", fontsize=_c, family=phong_so,
                            color="#3A3A3A", style="italic", bbox=nen_so_gach, zorder=3)
                else:
                    # 15/10 tối: ô trống nền trắng viền xám (nền xám nhạt in xám lẫn với ô R² cao, đầu sáng của thang)
                    co_trong = True
                    ax.add_patch(Rectangle((x - 0.46, i - 0.46), 0.92, 0.92, facecolor="white", edgecolor="#B0B0B0",
                                           linewidth=0.6, zorder=1))
                    ax.text(x, i, "-", ha="center", va="center", fontsize=7, color="#8A8A8A", zorder=3)
        x_max = max(xp.values())
        ax.set_xlim(-0.5, x_max + 0.5)
        ax.set_ylim(len(ds) - 0.5, -0.5)            # hàng 1 ở trên, như bảng mục 2
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([xp[p] for p in pcs_du])
        ax.set_xticklabels([p if p in pcs else p + " *" for p in pcs_du], rotation=60, ha="right", fontsize=9)
        for nh, p in zip(ax.get_xticklabels(), pcs_du):
            if p not in pcs:
                nh.set_color("#777777")
                nh.set_style("italic")
        ax.set_yticks(range(len(ds)))
        ax.set_yticklabels([_ten_hang(c, chon) for c in ds], fontsize=9)
        _to_mau_nhan(ax.get_yticklabels(), ds)
        # Nhãn nhóm phía trên: một vạch ngang trùm các cột của nhóm, tên nhóm (hai dòng nếu dài) ngay trên vạch.
        for ten_nhom, ds_p in nhom:
            x0, x1 = xp[ds_p[0]], xp[ds_p[-1]]
            ax.plot([x0 - 0.42, x1 + 0.42], [-0.78, -0.78], color="#555555", lw=0.9, clip_on=False, zorder=4)
            ax.text((x0 + x1) / 2.0, -0.95, _hai_dong(ten_nhom) if len(ten_nhom) > 4 * len(ds_p) else ten_nhom,
                    ha="center", va="bottom", fontsize=8.5, color="#333333", clip_on=False, linespacing=1.0)
        # Lề trái cho tên ứng viên: ảnh lưu chặt không vượt khung nội dung 9,7 inch. Thanh thang màu nằm NGANG phía trên, bên phải
        # chú giải, để trả bề ngang cho 27 cột (thanh dọc bên phải lấy khoảng 0,6 inch).
        trai, phai = 0.27, 0.985
        fig.subplots_adjust(left=trai, right=phai, top=1.0 - 1.5 / cao, bottom=1.25 / cao)
        _rong_tm = 2.2 / 9.7
        cax = fig.add_axes([phai - _rong_tm, 1.0 - 0.66 / cao, _rong_tm, 0.13 / cao])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                          ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.ax.tick_params(labelsize=9)
        cb.outline.set_visible(False)
        _dinh_dang_truc_viet(cb.ax, "x")
        cax.text(-0.04, 0.5, "R²", transform=cax.transAxes, ha="right", va="center", fontsize=10)
        # 21/10/2026: hai mẫu gạch riêng cho R² âm và cho ô chỉ tham khảo; mục chú giải chỉ có khi hình có loại ô đó.
        _co_am = bool(np.any(M_[np.isfinite(M_)] < 0))
        _co_tk = any(c.get("khac", {}).get(p, {}).get("trang_thai") == "tham_khao" for c in ds for p in pcs_du)
        tay = []
        if _co_am:
            tay.append(Patch(facecolor=MAU_O_GACH, edgecolor=MAU_GACH, hatch="////", linewidth=0,
                             label="R² âm, số đứng"))
        if _co_tk:
            tay.append(Patch(facecolor=MAU_O_GACH, edgecolor=MAU_GACH, hatch=GACH_TK, linewidth=0,
                             label="chỉ tham khảo (cột *), số nghiêng"))
        if co_trong:          # 15/10 tối: chỉ ghi mục “trống” khi hình có ô trống
            tay.append(Patch(facecolor="white", edgecolor="#B0B0B0", linewidth=0.6, label="trống (-)"))
        if tay:               # tối đa hai hàng như bản trước: ba mục thì hai cột
            fig.legend(handles=tay, loc="upper left", bbox_to_anchor=(trai, 1.0 - 0.4 / cao), ncol=1 if len(tay) < 3 else 2,
                       frameon=False, fontsize=8.5, handlelength=2.2, handleheight=1.2, borderaxespad=0)
        fig.suptitle("R² theo mô hình và phép chia, cột nhóm theo kiểu phép chia (* = không ổn định)", fontsize=10.5,
                     x=(trai + phai) / 2.0, y=1.0 - 0.06 / cao)
        _anh = anh(fig)
    _on = [M_[i, j] for i in range(len(ds)) for j in range(len(pcs_du)) if M_[i, j] == M_[i, j]]
    thap = float(min(_on)) if _on else float("nan")
    return _anh, thap, sum(1 for v in _on if v < 0), co_trong


def hinh_bon_chi_so(ds, chon, nhanh=None):
    """Bốn chỉ số của 28 ứng viên, một hàng một ứng viên, xếp theo R² trung bình.

    Khung trái: R² trung bình, trung vị, R² có trọng số theo cỡ tập kiểm tra. Khung phải: R² nhỏ nhất (thang riêng, vì R² nhỏ
    nhất có thể âm sâu và đè bẹp ba chỉ số kia nếu chung trục).
    15/10/2026 (TRUC_QUAN_HOA_DATA.md mục 1): R² trung bình là tiêu chí của luật chọn nên NHẤN (chấm đặc màu tính chất),
    trung vị và trọng số là chỉ số đọc kèm nên xám, rỗng; mỗi chỉ số một hình điểm để bản in xám vẫn đọc được.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ds = sorted(ds, key=lambda c: -c["chi_so"]["r2_thuc_dung"])
    y = np.arange(len(ds))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.7, 0.30 * len(ds) + 2.2), sharey=True,
                                 gridspec_kw={"width_ratios": [1.7, 1.0], "wspace": 0.10})
    for a in (a1, a2):
        if chon is not None and chon in ds:
            i = ds.index(chon)
            a.axhspan(i - 0.5, i + 0.5, color="#FFF0B3", zorder=0)
        a.grid(axis="x", alpha=0.3)
        a.set_axisbelow(True)
        a.tick_params(axis="x", labelsize=9)
        _dinh_dang_truc_viet(a, "x")
    _mau = MH.mau_tinh_chat(nhanh)
    # (khoá, nhãn, màu mặt, màu viền, hình điểm, cỡ, lớp): chỉ số chính đặc và vẽ trên cùng, hai chỉ số đọc kèm rỗng, xám.
    # 15/10 tối: ô vuông to, thoi nhỏ để hai dấu rỗng gần trùng vẫn đọc ra cả hai
    tc = (("r2_thuc_dung_trung_vi", "Trung vị", "none", MH.XAM_DAM, "s", 46, 3),
          ("r2_thuc_dung_trong_so_n_test", "Trọng số theo cỡ tập kiểm tra", "none", MH.XAM, "D", 16, 3),
          ("r2_thuc_dung", "R² trung bình (tiêu chí chọn)", _mau, MH.MAU_CHU, "o", 34, 4))
    for khoa, _nh, mat, vien, mk, co, lop in tc:
        a1.scatter([c["chi_so"][khoa] for c in ds], y, facecolors=mat, edgecolors=vien, marker=mk, s=co,
                   linewidths=1.1 if mat == "none" else 0.6, zorder=lop)
    a2.scatter([c["chi_so"]["r2_nho_nhat"] for c in ds], y, color=MH.XAM_DAM, marker="v", s=30, zorder=3)
    # Vạch 0 chỉ vẽ khi có giá trị âm: vẽ cố định thì trục bị kéo về 0 và nhánh có R² cao (Tₑ) dồn mọi điểm vào một dải hẹp.
    for a, khoa in ((a1, [z[0] for z in tc]), (a2, ["r2_nho_nhat"])):
        if min(c["chi_so"][k] for c in ds for k in khoa) < 0:
            a.axvline(0, color="#444", lw=0.8, zorder=1)
    a1.set_yticks(y)
    a1.set_yticklabels([_ten_hang(c, chon) for c in ds], fontsize=9)
    _to_mau_nhan(a1.get_yticklabels(), ds)
    a1.set_ylim(len(ds) - 0.5, -0.5)          # đảo trục: hạng 1 ở trên, không chừa lề trống
    a1.set_xlabel("R²", fontsize=10)
    a2.set_xlabel("R² nhỏ nhất", fontsize=10)
    tay = [Line2D([], [], marker=k, ls="none", ms=co ** 0.5, mfc=mat, mec=vien, mew=1.1 if mat == "none" else 0.6, label=n)
           for _, n, mat, vien, k, co, _ in tc[::-1]]
    tay.append(Line2D([], [], color=MH.XAM_DAM, marker="v", ls="none", ms=6, label="R² nhỏ nhất"))
    tay += [Patch(color=MAU_BAC[b], label="tên %s" % ("mô hình đơn" if b == 2 else TEN_BAC[b])) for b in (1, 2, 3, 4)]
    # Lề trái dành cho tên ứng viên để ảnh không vượt 9,7 inch khi lưu chặt; chú giải ngay trên khung, ngoài vùng dữ liệu.
    fig.subplots_adjust(left=0.285, right=0.985, top=0.93, bottom=0.6 / (0.30 * len(ds) + 2.2))
    fig.legend(handles=tay, loc="lower center", bbox_to_anchor=(0.63, 0.935), ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Bốn chỉ số của %d ứng viên, xếp theo R² trung bình (★ = mô hình được chọn)" % len(ds),
                 fontsize=11, y=0.995)
    return anh(fig)


def bang(ds, pcs, khoa, tieu_de, pcs_du, tt_pc, moc=()):
    """Bảng số trên ĐỦ phép chia. Cột không ổn định ghi nhãn trạng thái ở tiêu đề; ô tham khảo để số trong NGOẶC, nền xám;
    ô trống ghi rõ chữ. Mốc chỉ điều kiện (nếu truyền) xếp cuối, ghi rõ không phải ứng viên."""
    _gt = [c["theo"][p].get(khoa) for c in list(ds) + list(moc) for p in c["theo"]]
    _gt += [o.get(khoa) for c in list(ds) + list(moc) for o in c.get("khac", {}).values()]
    _le = 4 if khoa == "r2" else so_le(_gt)
    h = ["<h3>%s</h3><div class='khung-cuon-bang'><table><tr><th>Mô hình</th><th>Loại</th>" % tieu_de]
    for p in pcs_du:
        if p in pcs:
            h.append("<th>%s</th>" % p)
        else:
            h.append("<th class='o-tk'>%s<br>%s</th>" % (p, NHAN_TRANG_THAI.get(tt_pc.get(p), "không ổn định")))
    h.append("</tr>")
    for c in sorted(ds, key=lambda c: -c["chi_so"]["r2_thuc_dung"]) + list(moc):
        h.append("<tr><td>%s</td><td>%s</td>" % (c["ten"], "mốc, không phải ứng viên" if c["bac"] == 0
                                                 else TEN_BAC[c["bac"]]))
        for p in pcs_du:
            if p in c["theo"]:
                h.append("<td>%s</td>" % vi(c["theo"][p].get(khoa), _le))
                continue
            o = c.get("khac", {}).get(p, {})
            if o.get("trang_thai") == "tham_khao" and o.get(khoa) is not None:
                h.append("<td class='o-tk' title='%s'>(%s)</td>" % (_ly_do_hien(o.get("ly_do", "")), vi(o[khoa], _le)))
            else:
                h.append("<td class='o-trong' title='%s'>%s</td>"
                         % (o.get("ly_do", ""), NHAN_TRANG_THAI.get(o.get("trang_thai"), "—")))
        h.append("</tr>")
    h.append("</table></div>")
    return "".join(h)


def _kieu_ung_vien(ve, d, nhanh):
    """Kiểu vẽ cho nhóm ứng viên trên một hình (15/10/2026, TRUC_QUAN_HOA_DATA.md mục 1 ý 4): mô hình được chọn NHẤN
    bằng màu tính chất, nét đậm, dấu sao; ứng viên khác xám khác độ đậm, mỗi ứng viên một hình điểm (đọc được khi in xám)."""
    ra, k = {}, 0
    for c in ve:
        if c is d:
            ra[id(c)] = dict(mau=MH.mau_tinh_chat(nhanh), diem="*", co=11, net=2.6, lop=5)
        else:
            ra[id(c)] = dict(mau=MH.XAM_UNG_VIEN[k % len(MH.XAM_UNG_VIEN)],
                             diem=MH.DIEM_UNG_VIEN[k % len(MH.DIEM_UNG_VIEN)], co=5, net=1.1, lop=3)
            k += 1
    return ra


def duong_cong_tong_quat(ve, pcs, d, nhanh=None):
    """R² theo TỈ LỆ CHẤT GIỮ RA, mỗi đường một mô hình (sáu ứng viên dẫn đầu + mô hình được chọn); câu đọc trên `d`.
    15/10/2026: mô hình được chọn tô màu tính chất, ứng viên khác xám với hình điểm riêng (`_kieu_ung_vien`)."""
    kieu = _kieu_ung_vien(ve, d, nhanh)
    nhom = {}
    for p in pcs:
        m = re.match(r"(giu_[a-z_]+)_(\d+)$", p)
        if m:
            nhom.setdefault(m.group(1), []).append((int(m.group(2)), p))
    if not nhom:
        return None, [], {}
    ten_d = "%s, mô hình được chọn" % d["ten"]
    # ⚠ 4 khung trên một hàng trái QUY_TAC mục 5 -> lưới 2 cột khi có từ 3 họ; ép vừa khung 1.216 px.
    # 15/10/2026 tối (soát hình): trục tung chung chỉ khi khoảng R² của các họ cùng cỡ. Một họ có R² âm sâu (σ, CO₂ giu_ca_hai)
    # kéo trục chung xuống −1,9 và ép ba khung kia thành đường phẳng; khi đó mỗi khung một thang, tiêu đề hình nói rõ.
    _kh = []
    for _ten, _ds in nhom.items():
        _v = [c["theo"][p]["r2"] for c in ve for _, p in _ds if c["theo"].get(p, {}).get("r2") is not None]
        if _v:
            _kh.append(max(_v) - min(_v))
    _chung_truc = not _kh or max(_kh) <= 2.5 * max(min(_kh), 0.05)
    _cot = 2 if len(nhom) >= 3 else len(nhom)
    _hang = -(-len(nhom) // _cot)
    fig, axs = plt.subplots(_hang, _cot, figsize=(min(9.7, 4.2 * _cot + 0.8), 3.0 * _hang + 1.1),
                            sharey=_chung_truc, squeeze=False)
    for _a in axs.ravel()[len(nhom):]:
        _a.set_visible(False)
    axs = axs.ravel()
    cau = []
    for k, (ten_nhom, ds_pc) in enumerate(sorted(nhom.items())):
        ds_pc.sort()
        for c in ve:
            xs = [n for n, p in ds_pc if c["theo"].get(p, {}).get("r2") is not None]
            ys = [c["theo"][p]["r2"] for n, p in ds_pc if c["theo"].get(p, {}).get("r2") is not None]
            if xs:
                _k = kieu[id(c)]
                axs[k].plot(xs, ys, marker=_k["diem"], ms=_k["co"], lw=_k["net"], color=_k["mau"],
                            mec=MH.MAU_CHU if c is d else _k["mau"], mew=0.6,
                            label=c["ten"] + (" ★" if c is d else ""), zorder=_k["lop"])
        axs[k].set_title(ten_nhom, fontsize=11)
        axs[k].set_xlabel("% chất giữ ra", fontsize=10)
        axs[k].tick_params(labelsize=9.5)
        if k % _cot == 0:
            axs[k].set_ylabel("R²", fontsize=10)
        axs[k].set_xticks([n for n, _ in ds_pc])
        _dinh_dang_truc_viet(axs[k], "y")
        axs[k].grid(alpha=0.3)
    h, nh = axs[0].get_legend_handles_labels()
    fig.legend(h, nh, fontsize=9, ncol=min(3, len(nh)), loc="lower center", bbox_to_anchor=(0.5, 0.0),
               frameon=False)
    for _a in axs[:len(nhom)]:
        if _a.get_ylim()[0] < 0 < _a.get_ylim()[1]:
            _a.axhline(0, color="#444444", lw=0.8, zorder=1)      # vạch 0 chỉ khi có số âm (QUY_TAC mục 5)
    fig.suptitle("R² theo phần trăm chất giữ ra, %s (★ = mô hình được chọn)%s"
                 % ("sáu ứng viên dẫn đầu" if len(ve) <= 6 else "sáu ứng viên dẫn đầu và mô hình được chọn",
                    "" if _chung_truc else "\nmỗi khung một thang trục tung"), fontsize=11)
    fig.tight_layout(rect=(0, 0.09 if _hang > 1 else 0.2, 1, 1), h_pad=1.6, w_pad=1.6)
    # 21/10/2026 (soát diễn giải): bốn câu cùng khuôn (một câu mỗi họ) thay bằng MỘT bảng nhỏ (họ × tỉ lệ giữ ra, tỉ lệ cho R²
    # thấp nhất, đổi từ tỉ lệ đầu đến tỉ lệ cuối) và MỘT câu đọc sinh từ số. Chiều của từng họ xét mọi bước liền nhau, bước chênh
    # không quá 0,005 coi như không đổi (không gắn ⚠ cho mức giảm nhỏ hơn thế); họ chỉ còn hai tỉ lệ ổn định thì không đọc chiều.
    # Vẫn xét đủ quỹ đạo, không chỉ hai đầu mút (07/10, soát lượt 5: Tₑ giu_ca_hai có đáy ở 15 %).
    # Trả (ảnh, [HTML bảng + câu đọc], {họ: kiểu}) với kiểu ∈ giam, tang, phang, khong_don_dieu, hai_muc, mot_muc.
    _NG = 0.005
    muc_all = sorted({n_ for ds_pc in nhom.values() for n_, _ in ds_pc})
    hang, kieu_ho, thap_ho = [], {}, {}
    for ten_nhom, ds_pc in sorted(nhom.items()):
        ds_pc.sort()
        _q = [(z, d["theo"][p]["r2"]) for z, p in ds_pc if d["theo"].get(p, {}).get("r2") is not None]
        _hieu = [b_[1] - a_[1] for a_, b_ in zip(_q, _q[1:])]
        if len(_q) <= 1:
            k_ = "mot_muc"
        elif len(_q) == 2:
            k_ = "hai_muc"
        elif all(abs(x) <= _NG for x in _hieu):
            k_ = "phang"
        elif all(x <= _NG for x in _hieu):
            k_ = "giam"
        elif all(x >= -_NG for x in _hieu):
            k_ = "tang"
        else:
            k_ = "khong_don_dieu"
        kieu_ho[ten_nhom] = k_
        _r = dict(_q)
        _thap = min(_q, key=lambda w: w[1])[0] if len(_q) > 1 else None
        if _thap is not None:
            thap_ho[ten_nhom] = _thap
        hang.append("<tr><td><code>%s</code> (%s)</td>%s<td>%s</td><td>%s</td></tr>"
                    % (ten_nhom, ho_phep_chia(ten_nhom + "_"),
                       "".join("<td>%s</td>" % (vi(_r[m_]) if m_ in _r else "-") for m_ in muc_all),
                       "%d %%" % _thap if _thap is not None else "-",
                       dau(_q[-1][1] - _q[0][1]) if len(_q) > 1 else "-"))
    if hang:
        cau.append("<div class='khung-cuon-bang'><table><tr><th>Họ phép chia</th>%s<th>Tỉ lệ cho R² thấp nhất</th>"
                   "<th>Đổi từ tỉ lệ đầu đến tỉ lệ cuối</th></tr>%s</table></div>"
                   % ("".join("<th>R² khi giữ ra %d %%</th>" % m_ for m_ in muc_all), "".join(hang)))
        _ten = lambda k: ["<code>%s</code>" % h for h, v in sorted(kieu_ho.items()) if v == k]
        phan = []
        if _ten("giam"):
            phan.append("R² giảm dần khi giữ ra nhiều chất hơn ở %s" % _ghep_va(_ten("giam")))
        if _ten("tang"):
            phan.append("R² tăng khi giữ ra nhiều chất hơn ở %s, ngược với kỳ vọng giữ ra càng nhiều càng khó"
                        % _ghep_va(_ten("tang")))
        if _ten("phang"):
            phan.append("R² gần như không đổi ở %s (mọi bước chênh không quá 0,005)" % _ghep_va(_ten("phang")))
        if _ten("khong_don_dieu"):
            phan.append("R² lên xuống không đơn điệu ở %s"
                        % _ghep_va(["<code>%s</code> (thấp nhất khi giữ ra %d %%)" % (h, thap_ho[h])
                                    for h, v in sorted(kieu_ho.items()) if v == "khong_don_dieu"]))
        cau_doc = ("Trên mô hình được chọn (%s), %s." % (d["ten"], _ghep_va(phan))) if phan else ""
        if _ten("hai_muc"):
            cau_doc += (" %s chỉ còn hai tỉ lệ giữ ra ổn định, nên không đọc được chiều của đường cong."
                        % _ghep_va(_ten("hai_muc")))
        if _ten("mot_muc"):
            cau_doc += (" %s chỉ còn một tỉ lệ giữ ra ổn định, các tỉ lệ khác không ổn định (xem mục %d)."
                        % (_ghep_va(_ten("mot_muc")), M["bs"]))
        if cau_doc.strip():
            cau.append("<p>%s</p>" % cau_doc.strip())
    return anh(fig), cau, kieu_ho


def _r2_hoac_nan(c, p):
    v = c["theo"].get(p, {}).get("r2")
    return float("nan") if v is None else v


def bieu_do_tanimoto(ve, pcs, d, nhanh=None):
    """Các kiểu chia phân tầng theo độ giống Tanimoto, sáu ứng viên dẫn đầu + mô hình được chọn.

    15/10/2026 (TRUC_QUAN_HOA_DATA.md phần 1 mục 4.3 ý 4): cột nhóm 7 × 6 đổi thành hình chấm. Mỗi kiểu chia một hàng
    (nhóm theo họ như bản đồ nhiệt), mỗi ứng viên một chấm trên trục R² chung, các ứng viên lệch nhẹ theo chiều dọc để không che
    nhau; mô hình được chọn là dấu sao màu tính chất, ứng viên khác xám với hình điểm riêng (`_kieu_ung_vien`)."""
    from matplotlib.lines import Line2D
    tn = [p for p in pcs if p.startswith("tanimoto")]
    if not tn:
        return None, ""
    nhom = nhom_theo_ho(tn)
    tn = [p for _, ds_p in nhom for p in ds_p]
    yp = _vi_tri_theo_nhom(nhom, 0.6)
    kieu = _kieu_ung_vien(ve, d, nhanh)
    y_max = max(yp.values())
    fig, ax = plt.subplots(figsize=(9.7, 0.62 * (y_max + 1) + 1.5))
    lech = np.linspace(-0.3, 0.3, len(ve)) if len(ve) > 1 else np.zeros(1)
    for p in tn:
        ax.axhspan(yp[p] - 0.42, yp[p] + 0.42, color="#F4F4F4", zorder=0)
    for i, c in enumerate(ve):
        _k = kieu[id(c)]
        # V6: ô không có số thì bỏ trống, không vẽ thành 0.
        xs = [_r2_hoac_nan(c, p) for p in tn]
        ax.scatter(xs, [yp[p] + lech[i] for p in tn], marker=_k["diem"], s=(150 if c is d else 30),
                   color=_k["mau"], edgecolors=MH.MAU_CHU if c is d else _k["mau"], linewidths=0.7, zorder=_k["lop"])
    _gt = [v for c in ve for v in (_r2_hoac_nan(c, p) for p in tn) if v == v]
    if _gt and min(_gt) < 0:        # vạch 0 chỉ khi có số âm (QUY_TAC mục 5)
        ax.axvline(0, color="#444444", lw=0.8, zorder=1)
    ax.set_yticks([yp[p] for p in tn])
    # 21/10/2026: cạnh tên mã ghi nghĩa tiếng Việt (vị trí chất theo `HO_PHEP_CHIA`, mức dễ, vừa, khó)
    _muc_hien = {"de": "dễ", "vua": "vừa", "kho": "khó"}
    ax.set_yticklabels(["%s (%s, %s)" % (p, ho_phep_chia(p).replace("Tanimoto ", ""), _muc_hien[p.rsplit("_", 1)[1]])
                        if p.rsplit("_", 1)[1] in _muc_hien else p for p in tn], fontsize=9)
    ax.set_ylim(y_max + 0.6, -0.6)
    ax.set_xlabel("R²", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _dinh_dang_truc_viet(ax, "x")
    ax.set_title("R² theo mức độ tương đồng Tanimoto, sáu ứng viên dẫn đầu%s (★ = mô hình được chọn)"
                 % ("" if len(ve) <= 6 else " và mô hình được chọn"), fontsize=10.5)
    tay = [Line2D([], [], ls="none", marker=kieu[id(c)]["diem"], ms=(11 if c is d else 6), color=kieu[id(c)]["mau"],
                  mec=MH.MAU_CHU if c is d else kieu[id(c)]["mau"], mew=0.7, label=c["ten"] + (" ★" if c is d else ""))
           for c in ve]
    ax.legend(handles=tay, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, frameon=False,
              title="Từ trên xuống trong mỗi hàng", title_fontsize=8.5)
    fig.tight_layout()
    bang_ = ('<div class="khung-cuon-bang"><table><tr><th>Mô hình</th>'
             + "".join("<th>%s</th>" % p for p in tn) + "</tr>")
    for c in ve:
        bang_ += "<tr><td>%s</td>" % (c["ten"] + (" ★" if c is d else "")) + "".join(
            "<td>%s</td>" % vi(c["theo"].get(p, {}).get("r2")) for p in tn) + "</tr>"
    return anh(fig), bang_ + "</table></div>"


def hinh_cham_peoe(don, pcs, truc_hop_le, nhanh=None):
    """Hình chấm so một cặp mô hình đơn cùng thuật toán, cùng nền, có và không có PEOE (15/10/2026 thay radar, theo
    TRUC_QUAN_HOA_DATA.md mục 5 và phần 1 mục 4.8).

    Mỗi kiểu chia một hàng, hai chấm trên MỘT trục R² chung, nối bằng một đoạn ngắn. Hình mã hoá bằng vị trí (B3 tr.6, B4 tr.21)
    nên R² âm vẽ đúng chỗ, không cắt về 0 như radar, và hiện ĐỦ các kiểu chia ổn định của nhóm giữ chất theo vai và Tanimoto thay vì 8 nan đầu. Radar
    tô diện tích, diện tích còn đổi theo thứ tự nan (B5 tr.20). Chấm rỗng là không PEOE, chấm đặc là có PEOE: hai chấm khác nhau
    đúng MỘT đặc tính (B4 tr.7–9) và còn đọc được khi in xám. Hàng nhóm theo kiểu phép chia như bản đồ nhiệt (`nhom_theo_ho`).

    Cặp được vẽ là cặp có thành viên xếp hạng R² trung bình cao nhất (không gõ cứng cặp).
    Trả về (ảnh, các kiểu chia đã vẽ, tên cặp, bảng HTML số của từng chấm) hoặc None."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    _cap = {}
    for c in don:
        cc = c["cau_hinh"]
        _cap.setdefault((cc["thuat_toan"], cc["nen"]), {})[bool(cc["peoe"])] = c
    _du = [(k, v) for k, v in _cap.items() if False in v and True in v]
    if not _du:
        return None
    _k, lay = min(_du, key=lambda kv: min(c["hang_r2_thuc_dung"] for c in kv[1].values()))
    # ⚠ V5: chỉ lấy nhóm giữ chất theo vai và Tanimoto (giữ chất theo vai cộng Tanimoto); nhóm Mở rộng `giu_mot_trong_hai_*` không vào chỉ số nào.
    truc = [p for p in pcs if p in truc_hop_le]
    if not truc:
        return None
    nhom = nhom_theo_ho(truc)
    truc = [p for _, ds_p in nhom for p in ds_p]          # hình, bảng và câu cùng một thứ tự (theo nhóm)
    yp = _vi_tri_theo_nhom(nhom, 0.7)
    _r2 = lambda co, p: lay[co]["theo"].get(p, {}).get("r2")
    _nen = TEN_NEN[_k[1]]
    _ten_cap = "%s %s" % (TEN_THUAT_TOAN[_k[0]], _nen)
    y_max = max(yp.values())
    fig, ax = plt.subplots(figsize=(8.6, 0.30 * (y_max + 1) + 1.7))
    for p in truc:
        a, b = _r2(False, p), _r2(True, p)
        if a is not None and b is not None:
            ax.plot([a, b], [yp[p], yp[p]], color="#A0A0A0", lw=2.2, solid_capstyle="round", zorder=2)
        if a is not None:
            ax.plot([a], [yp[p]], ls="none", marker="o", ms=10, mfc="white", mec="#4A4A4A", mew=1.6, zorder=3)
        if b is not None:
            ax.plot([b], [yp[p]], ls="none", marker="o", ms=6, mfc=MH.mau_tinh_chat(nhanh), mec=MH.MAU_CHU, mew=0.8, zorder=4)
    # Vòng rỗng to hơn chấm đặc: hai mô hình trùng R² thì hiện thành chấm đặc nằm giữa vòng, không chấm nào bị che mất.
    _gt = [v for p in truc for v in (_r2(False, p), _r2(True, p)) if v is not None]
    # Vạch 0 chỉ vẽ khi có giá trị âm (QUY_TAC mục 5), để trục không bị kéo về 0.
    if _gt and min(_gt) < 0:
        ax.axvline(0, color="#444444", lw=0.8, zorder=1)
    ax.set_yticks([yp[p] for p in truc])
    ax.set_yticklabels(truc, fontsize=9)
    ax.set_ylim(y_max + 0.7, -0.7)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("R² trung bình trên các hạt giống giữ lại", fontsize=10)
    _dinh_dang_truc_viet(ax, "x")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # Tên nhóm ở lề phải, ngang giữa các hàng của nhóm.
    _tf = blended_transform_factory(ax.transAxes, ax.transData)
    for ten_nhom, ds_p in nhom:
        ax.text(1.01, (yp[ds_p[0]] + yp[ds_p[-1]]) / 2.0, ten_nhom, transform=_tf, ha="left", va="center", fontsize=8.5,
                color="#555555", style="italic")
    tay = [Line2D([], [], ls="none", marker="o", ms=10, mfc="white", mec="#4A4A4A", mew=1.6,
                  label="%s, không PEOE" % _ten_cap),
           Line2D([], [], ls="none", marker="o", ms=6, mfc=MH.mau_tinh_chat(nhanh), mec=MH.MAU_CHU, mew=0.8,
                  label="%s+PEOE" % _ten_cap)]
    fig.subplots_adjust(left=0.2, right=0.8, top=1.0 - 0.95 / fig.get_figheight(), bottom=0.6 / fig.get_figheight())
    fig.legend(handles=tay, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.38 / fig.get_figheight()), ncol=2,
               frameon=False, fontsize=9)
    fig.suptitle("%s, có và không có PEOE, trên %d phép chia ổn định của các phép giữ riêng chất theo vai và các phép phân tầng" % (_ten_cap, len(truc)),
                 fontsize=11, y=1.0 - 0.06 / fig.get_figheight())
    def _hieu(p):
        # Hiệu làm tròn về 0 thì ghi "dưới 0,0001", không in "+0,0000" (QUY_TAC mục 6, số 0 giả).
        if None in (_r2(False, p), _r2(True, p)):
            return "—"
        d = _r2(True, p) - _r2(False, p)
        return "dưới 0,0001" if abs(d) < 0.00005 else dau(d)

    bang_ = ("<div class='khung-cuon-bang'><table><tr><th>Phép chia</th><th>R² %s, không PEOE (chấm rỗng)</th>"
             "<th>R² %s+PEOE (chấm đặc)</th><th>ΔR² (có PEOE − không PEOE)</th></tr>" % (_ten_cap, _ten_cap)
             + "".join("<tr><td><code>%s</code></td><td>%s</td><td>%s</td><td>%s</td></tr>"
                       % (p, vi(_r2(False, p)), vi(_r2(True, p)), _hieu(p)) for p in truc) + "</table></div>")
    # 21/10/2026: câu đọc sau bảng, sinh từ số: kiểu chia nào hai mô hình chênh quá 0,01 (NGUONG_LUAT) và theo chiều nào.
    _cap = [(p, _r2(True, p) - _r2(False, p)) for p in truc if None not in (_r2(False, p), _r2(True, p))]
    _len = [p for p, x in _cap if x > NGUONG_LUAT]
    _xuong = [p for p, x in _cap if x < -NGUONG_LUAT]
    if _cap and not (_len or _xuong):
        bang_ += ("<p>Không phép chia nào có hai mô hình chênh quá %s, nên với cặp này bật PEOE gần như không đổi R² ở từng "
                  "phép chia.</p>" % vi(NGUONG_LUAT, 2))
    elif _cap:
        _ds = lambda ds_: ", ".join("<code>%s</code> (%s)" % (p, dau(dict(_cap)[p])) for p in ds_)
        _con = len(_cap) - len(_len) - len(_xuong)
        bang_ += ("<p>Hai mô hình chênh quá %s ở %s trên %s phép chia. %s%s%s</p>"
                  % (vi(NGUONG_LUAT, 2), vi(len(_len) + len(_xuong), 0), vi(len(_cap), 0),
                     ("PEOE nâng R² ở %s. " % _ds(_len)) if _len else "",
                     ("PEOE hạ R² ở %s. " % _ds(_xuong)) if _xuong else "",
                     ("Ở các phép chia còn lại (%s phép), chênh lệch không quá %s." % (vi(_con, 0), vi(NGUONG_LUAT, 2)))
                     if _con else ""))
    return anh(fig), truc, _ten_cap, bang_


def nhom_phep_chia(nhanh, pcs):
    """Lấy nhóm chỉ số TỪ CHÍNH `cau_hinh.nhom_chi_so`, không tự định nghĩa.

    ⚠⚠ Nhóm giữ chất theo vai CHỈ gồm `giu_hba_*`, `giu_hbd_*`, `giu_ca_hai_*`; bốn phép `giu_mot_trong_hai_*` thuộc nhóm MỞ RỘNG,
    không vào chỉ số nào.
    """
    nh = CH.nhom_chi_so(nhanh)
    tdung = [p for p in pcs if p in nh["thuc_dung"]]
    tquat = [p for p in pcs if p in nh["tong_quat"]]
    tani = [p for p in pcs if p.startswith("tanimoto")]
    kho = [p for p in tani if p.endswith("_kho")]
    mo_rong = [p for p in pcs if p in nh.get("mo_rong", [])]
    return tdung, tquat, tani, kho, mo_rong


def tac_dong_peoe(don, pcs, nguong=0.005):
    """Với từng thuật toán và từng nền (mô hình đơn): PEOE làm tốt hơn hay tệ hơn ở mấy phép chia."""
    theo = {}
    for c in don:
        cc = c["cau_hinh"]
        theo.setdefault((cc["thuat_toan"], cc["nen"]), {})[bool(cc["peoe"])] = c
    ra = []
    for (tt, nen), v in sorted(theo.items()):
        if False not in v or True not in v:
            continue
        tot = te = hoa = 0
        d = []
        for p in pcs:
            a = v[False]["theo"].get(p, {}).get("r2")
            b = v[True]["theo"].get(p, {}).get("r2")
            if a is None or b is None:
                continue
            d.append(b - a)
            if abs(b - a) <= nguong:
                hoa += 1
            elif b > a:
                tot += 1
            else:
                te += 1
        if d:
            # 30/10/2026 (mục C): thêm hiệu theo tiêu chí chọn mô hình (R² trung bình trên các phép giữ riêng chất theo vai,
            # `chi_so.r2_thuc_dung` của tom_tat.json), chỉ để in câu, không đổi phép đếm trên các phép chia ổn định.
            _td_t, _td_f = (v[True]["chi_so"].get("r2_thuc_dung"), v[False]["chi_so"].get("r2_thuc_dung"))
            ra.append({"tt": tt, "nen_ma": nen, "thuat_toan": TEN_THUAT_TOAN[tt], "nen": TEN_NEN[nen],
                       "tot": tot, "te": te, "hoa": hoa, "n": len(d), "d_tb": sum(d) / len(d),
                       "d_td": (_td_t - _td_f) if _td_t is not None and _td_f is not None else None})
    return ra


def mo_hinh_duoc_chon(nhanh, ung):
    """Mô hình được chọn (đã chốt) đọc từ `NADES_AGENT/CAU_HINH_WINNER.json`; kèm kiểm gói đã xuất và số khai."""
    f = GOC / "NADES_AGENT" / "CAU_HINH_WINNER.json"
    cw = (json.loads(f.read_text(encoding="utf-8")).get(nhanh) if f.exists() else None) or {}
    if not cw.get("ten") or cw.get("tam"):
        return None, cw, [], []
    u = next((x for x in ung if x["ten_ch"] == cw["ten"]), None)
    if u is None:
        raise SystemExit("[%s] mô hình được chọn %s không nằm trong các ứng viên còn hiệu lực — dừng" % (nhanh, cw["ten"]))
    thieu = [tv["thu_muc"] for tv in cw.get("thanh_vien") or []
             if not (GOC / tv["thu_muc"] / "ke_khai.json").exists()]
    lech = []
    for k, v in (cw.get("hieu_nang") or {}).items():
        if isinstance(v, (int, float)) and u["chi_so"].get(k) is not None and abs(v - u["chi_so"][k]) > 1e-9:
            lech.append(k)
    return u, cw, thieu, lech


RE_BAC = re.compile(r"bậc (\d) tốt nhất (\S+) (-?\d+\.\d+) (>|≤) bậc gọn hơn (-?\d+\.\d+) \+ 0,01$")
RE_TRONG = re.compile(r"trong bậc (\d) chọn R² TD cao nhất; (\d+) ứng viên cách đầu bậc dưới 0,01 \(chỉ để đọc\): (.*)$")
RE_UV = re.compile(r"(\S+) \((-?\d+\.\d+); nhỏ nhất (-?\d+\.\d+)\)")


def dien_giai_luat(de_xuat, ung):
    """Áp luật HIỆN HÀNH cho người đọc: đề xuất lấy từ `de_xuat_theo_luat` (không tự chọn); bảng chỉ được XẾP để in hai ứng viên kế
    tiếp, và đối chiếu: đề xuất phải là ứng viên đứng đầu theo R² trung bình của chính bảng này, lệch thì cảnh báo (luật đã đổi)."""
    li, canh = [], []
    xep = sorted(ung, key=lambda u: -u["chi_so"]["r2_thuc_dung"])
    if not xep or de_xuat is None:
        return li, canh
    if xep[0]["ten_ch"] != de_xuat:
        canh.append("đề xuất của luật (%s) không phải ứng viên R² trung bình cao nhất của bảng (%s)" % (de_xuat, xep[0]["ten_ch"]))
    d = next((u for u in ung if u["ten_ch"] == de_xuat), xep[0])
    li.append("Xếp %d ứng viên theo R² trung bình. Cao nhất là <b>%s</b> (<code>%s</code>, nhóm %s): R² trung bình <b>%s</b> trên %d phép "
              "chia, R² nhỏ nhất %s." % (len(xep), d["ten"], d["ten_ch"], TEN_BAC_DAI[d["bac"]], vi(d["chi_so"]["r2_thuc_dung"]),
                                         d["chi_so"].get("n_phep_chia_thuc_dung") or 0, vi(d["chi_so"]["r2_nho_nhat"])))
    ke = [u for u in xep if u is not d][:2]
    if ke:
        _ch = d["chi_so"]["r2_thuc_dung"] - ke[0]["chi_so"]["r2_thuc_dung"]
        # 21/10/2026: so khoảng cách với ứng viên nhì với độ lệch chuẩn giữa các hạt giống của hai mô hình (`sd_tb`, cùng số với
        # cột cuối Phụ lục A); chiều so sinh từ số. Câu "Luật chọn ứng viên đứng đầu" bỏ vì hộp ngay dưới đã nêu đề xuất.
        _sd = [x for x in (d.get("sd_tb"), ke[0].get("sd_tb")) if x is not None]
        _so_sd = ""
        if len(_sd) == 2:
            _so_sd = (", %s độ lệch chuẩn giữa các hạt giống của hai mô hình (%s và %s, cột cuối Phụ lục A)%s"
                      % ("nhỏ hơn" if _ch < min(_sd) else "lớn hơn" if _ch >= max(_sd) else "chỉ vượt một trong hai",
                         vi(_sd[0]), vi(_sd[1]),
                         ", nên thứ tự giữa hai ứng viên này có thể đổi nếu chạy lại với hạt giống khác" if _ch < max(_sd)
                         else ""))
        li.append("Kế tiếp là %s. Ứng viên đứng nhì kém ứng viên đầu %s R² trung bình%s."
                  % (" và ".join("<b>%s</b> (<code>%s</code>, R² trung bình %s, R² nhỏ nhất %s)"
                                 % (u["ten"], u["ten_ch"], vi(u["chi_so"]["r2_thuc_dung"]), vi(u["chi_so"]["r2_nho_nhat"]))
                                 for u in ke), vi(_ch), _so_sd))
    return li, canh


def dien_giai_luat_cu(ly_do, ung):
    """Viết lại chuỗi lý do của `de_xuat_bac_thang_0710` (luật ban đầu "ưu tiên mô hình gọn", nay chỉ để khai hậu kiểm) thành câu
    tự nhiên.

    Tên và chiều so sánh TÁCH từ chính chuỗi lý do (một nguồn với luật); số in lại từ `tom_tat.json` ở độ chính xác đầy đủ và
    kiểm trùng với số làm tròn trong chuỗi. Chuỗi nào không tách được thì in nguyên văn (đổi sang số kiểu Việt) và báo.
    """
    theo_ten = {u["ten_ch"]: u for u in ung}
    tot = {}
    for u in ung:
        if u["bac"] not in tot or u["chi_so"]["r2_thuc_dung"] > tot[u["bac"]]["chi_so"]["r2_thuc_dung"]:
            tot[u["bac"]] = u
    li, canh = [], []
    b0 = min(tot)
    li.append("Bậc gọn nhất có ứng viên là <b>%s</b>: tốt nhất là <b>%s</b> (<code>%s</code>), R² trung bình <b>%s</b>."
              % (TEN_BAC_DAI[b0], tot[b0]["ten"], tot[b0]["ten_ch"], vi(tot[b0]["chi_so"]["r2_thuc_dung"])))
    # 21/10/2026 (soát diễn giải): các bước "So bậc …" gom thành MỘT bảng (bậc, tốt nhất, mức phải vượt, chênh, kết quả), chèn
    # đúng chỗ bước so đầu tiên trong danh sách.
    hang_bac, vi_tri_bang = [], None
    for s in ly_do:
        m = RE_BAC.match(s)
        if m and m.group(2) in theo_ten:
            b, u, len_bac = int(m.group(1)), theo_ten[m.group(2)], m.group(4) == ">"
            duoi = [tot[x] for x in tot if x < b]
            tran_u = max(duoi, key=lambda z: z["chi_so"]["r2_thuc_dung"])
            tran = tran_u["chi_so"]["r2_thuc_dung"]
            if abs(tran - float(m.group(5))) > 6e-5 or abs(u["chi_so"]["r2_thuc_dung"] - float(m.group(3))) > 6e-5:
                canh.append("số trong lý do lệch tom_tat.json: " + s)
            if vi_tri_bang is None:
                vi_tri_bang = len(li)
                li.append("")
            hang_bac.append("<tr><td>%s</td><td>%s (<code>%s</code>), %s</td><td>%s, tức %s (%s) cộng 0,01</td>"
                            "<td>%s</td><td>%s</td></tr>"
                            % (TEN_BAC_DAI[b], u["ten"], u["ten_ch"], vi(u["chi_so"]["r2_thuc_dung"]),
                               vi(tran + NGUONG_LUAT), vi(tran), tran_u["ten"], dau(u["chi_so"]["r2_thuc_dung"] - tran),
                               "<b>vượt</b>, lên bậc này" if len_bac else "<b>không vượt</b>, giữ bậc gọn hơn"))
            continue
        m = RE_TRONG.match(s)
        uv = RE_UV.findall(m.group(3)) if m else []
        if m and uv and all(n in theo_ten for n, _, _ in uv):
            b, ds = int(m.group(1)), [theo_ten[n] for n, _, _ in uv]
            for (n, a_, c_), u in zip(uv, ds):
                if abs(u["chi_so"]["r2_thuc_dung"] - float(a_)) > 6e-5 or abs(u["chi_so"]["r2_nho_nhat"] - float(c_)) > 6e-4:
                    canh.append("số trong lý do lệch tom_tat.json: " + n)
            ds.sort(key=lambda x: x["chi_so"]["r2_thuc_dung"], reverse=True)
            if len(ds) == 1:
                li.append("Trong bậc được chọn (<b>%s</b>), luật ban đầu chọn ứng viên có R² trung bình cao nhất: <b>%s</b> "
                          "(<code>%s</code>)." % (TEN_BAC_DAI[b], ds[0]["ten"], ds[0]["ten_ch"]))
            else:
                # 13/10/2026: không mở câu bằng chữ số (QUY_TAC nguyên tắc 3), không nối danh sách bằng dấu chấm phẩy
                # 21/10/2026: "cách đầu bậc" (chữ của mã) viết thành câu rõ
                li.append("Trong bậc được chọn (<b>%s</b>), luật ban đầu chọn ứng viên có R² trung bình cao nhất: <b>%s</b> "
                          "(<code>%s</code>, %s). %s có R² trung bình thấp hơn ứng viên này chưa tới 0,01, ghi để đọc độ bền, "
                          "không dùng để chọn: %s."
                          % (TEN_BAC_DAI[b], ds[0]["ten"], ds[0]["ten_ch"], vi(ds[0]["chi_so"]["r2_thuc_dung"]),
                             "Một ứng viên khác trong bậc" if len(ds) == 2 else "Còn %d ứng viên khác trong bậc" % (len(ds) - 1),
                             ", ".join("%s (R² trung bình %s, R² nhỏ nhất %s)"
                                       % (x["ten"], vi(x["chi_so"]["r2_thuc_dung"]), vi(x["chi_so"]["r2_nho_nhat"]))
                                       for x in ds[1:])))
            continue
        canh.append("không tách được lý do: " + s)
        li.append(re.sub(r"(-?\d+)\.(\d+)", lambda z: vi(float(z.group(0)), len(z.group(2))), s))
    if vi_tri_bang is not None:
        li[vi_tri_bang] = ("So từng bậc phức tạp hơn với các bậc gọn hơn. Một bậc chỉ được chọn khi R² trung bình tốt nhất của nó "
                           "vượt mức phải vượt, tức R² trung bình tốt nhất của các bậc gọn hơn cộng 0,01."
                           "<div class='khung-cuon-bang'><table><tr><th>Bậc</th><th>Tốt nhất của bậc, R² trung bình</th>"
                           "<th>Mức phải vượt</th><th>Chênh với tốt nhất các bậc gọn hơn</th><th>Kết quả</th></tr>%s"
                           "</table></div>" % "".join(hang_bac))
    return li, canh


def _dk_moc(nhanh, df):
    """Đầu vào của mốc chỉ điều kiện, sinh từ khai báo nhánh (đúng nhánh `chi_dieu_kien` của dac_trung.dung_dac_trung)."""
    c0 = CH.NHANH[nhanh]
    pm = "phần mol x1, x2" + (", x3 (cấu tử thứ ba, phần lớn là nước)" if c0.get("them_x3") else "")
    t_bien = "temperature_k" in df.columns and df["temperature_k"].nunique() > 1
    them = ([] if not t_bien else ["nhiệt độ"]) + (["áp suất"] if c0.get("them_ap_suat") else [])
    s = pm + ("" if not them else ", " + ", ".join(them))
    if not t_bien:
        s += " (nhiệt độ là mục tiêu của nhánh này nên cột nhiệt độ đầu vào là hằng số, không mang thông tin)"
    return s


def khoi_delta_r2(nhanh, ung, moc, chon, df):
    """Mục MỚI: ΔR² hai bậc, đọc `DELTA_R2_HAI_BAC.json`, đối chiếu với tom_tat.json hiện hành, câu sinh từ số."""
    c0 = CH.NHANH[nhanh]
    f = EN.KET_QUA / nhanh / "DELTA_R2_HAI_BAC.json"
    tieu = '<h2 id="m%d">%d. Thông tin cấu trúc phân tử đóng góp bao nhiêu</h2>' % (M["dt"], M["dt"])
    if not f.exists():
        return tieu + ("<div class='canh-bao-do'>⚠⚠ Chưa có <code>DELTA_R2_HAI_BAC.json</code>: chạy "
                       "<code>src/training_v2/tinh_delta_r2_hai_bac.py --nhanh %s --ghi</code>.</div>" % nhanh), \
            ["thiếu DELTA_R2_HAI_BAC.json"]
    dd = json.loads(f.read_text(encoding="utf-8"))
    b, a = dd.get("tot_nhat_voi_tot_nhat") or {}, dd.get("cung_thuat_toan") or {}
    canh = []
    theo_ten = {u["ten_ch"]: u for u in list(ung) + list(moc)}
    # --- đối chiếu với kết quả hiện hành: ba lựa chọn "tốt nhất" và số R² gộp
    def _tot(ds):
        return max(ds, key=lambda u: u["chi_so"]["r2_thuc_dung"])["ten_ch"] if ds else None
    phai = {"moc": _tot(moc), "khoi_ho_tro": _tot([u for u in ung if u["bac"] == 1]),
            "ung_vien": _tot([u for u in ung if u["bac"] >= 2])}
    ghi = {"moc": (b.get("moc") or "") + "__chi_dieu_kien", "khoi_ho_tro": (b.get("khoi_ho_tro") or "") + "__khoi_ho_tro",
           "ung_vien": b.get("ung_vien")}
    for k in phai:
        if phai[k] != ghi[k]:
            canh.append("tệp ΔR² chọn %s = %s, kết quả hiện hành cho %s" % (k, ghi[k], phai[k]))
    td = (b.get("theo_nhom") or {}).get("thuc_dung") or {}
    for k, ten in (("r2_moc", ghi["moc"]), ("r2_khoi_ho_tro", ghi["khoi_ho_tro"]), ("r2_ung_vien", ghi["ung_vien"])):
        u = theo_ten.get(ten)
        if u and td and td.get("n_phep") == u["chi_so"].get("n_phep_chia_thuc_dung") \
                and abs(td[k] - u["chi_so"]["r2_thuc_dung"]) > 1e-9:
            canh.append("tệp ΔR² ghi %s = %.6f, tom_tat.json hiện hành %.6f" % (k, td[k], u["chi_so"]["r2_thuc_dung"]))
    if dd.get("bi_loai_vi_lech_van_tay"):
        canh.append("tệp ΔR² đã loại vì lệch vân tay: %s" % dd["bi_loai_vi_lech_van_tay"])
    if dd.get("chua_co"):
        canh.append("tệp ΔR² ghi chưa có kết quả: %s" % dd["chua_co"])
    if "thieu" in b or not td:
        return tieu + "<div class='canh-bao-do'>⚠⚠ Tệp ΔR² chưa đủ ba mức để so.</div>", canh + ["ΔR² thiếu mức"]

    u_moc, u_khoi, u_uv = theo_ten.get(ghi["moc"]), theo_ten.get(ghi["khoi_ho_tro"]), theo_ten.get(ghi["ung_vien"])
    ten_ = (lambda u, x: u["ten"] if u else x)
    tm = c0.get("them_tm_hm")
    gioi_thieu = (
        "<p>Mười tám mô hình đơn dùng chung một bộ <b>khối hỗ trợ</b> và chỉ khác nhau ở <b>mô tả phân tử chính</b> (vân tay "
        "Morgan, mô tả RDKit, có hoặc không PEOE). Hai nền dưới đây được huấn luyện và chấm theo đúng quy trình của %d ứng "
        "viên (cùng %d phép chia, cùng hạt giống, cùng luật ổn định), nên mọi hiệu dưới đây là hiệu giữa các R² <b>ngoài "
        "mẫu</b>, so được với nhau:</p><ul>"
        "<li><b>Mô hình mốc</b>, bậc một (3 mô hình, một mô hình mỗi thuật toán, <b>không</b> phải ứng viên): chỉ %s. Không một "
        "thông tin nào về cấu trúc chất.</li>"
        "<li><b>Khối hỗ trợ</b>, bậc hai (3 mô hình, đồng thời là 3 trong các ứng viên ở mục %d): mọi đầu vào của mốc, cộng thông "
        "tin cấp hỗn hợp (vai trò cấu tử, nước, tương tác, các đại lượng trung bình, lớn nhất, nhỏ nhất theo thành phần), vân "
        "tay đối ion và kích thước, đặc trưng lập thể%s. Không vân tay Morgan, không mô tả RDKit, không PEOE.</li></ul>"
        "<p>Bậc ba là mô hình có mô tả phân tử. <b>ΔR² từ bậc một (mốc) lên bậc hai (khối hỗ trợ)</b>, gọi tắt là ΔR² lên bậc hai, bằng R²(khối hỗ trợ) − R²(mô hình mốc): phần do khối hỗ trợ (thông tin cấp hỗn hợp, đối ion, lập thể%s). "
        "<b>ΔR² từ bậc hai lên bậc ba (thêm mô tả phân tử)</b>, gọi tắt là ΔR² lên bậc ba, bằng R²(mô hình có mô tả phân tử) − R²(khối hỗ trợ): phần do mô tả phân tử chính. Mỗi hiệu chỉ tính trên các phép chia ổn định ở "
        "<b>mọi</b> bên của phép so. Mẫu số (số phép chia dùng chung) và số phép mà bên trên hơn bên dưới in kèm từng số.</p>"
        % (len(ung), len(CH.danh_sach_phep_chia(nhanh)), _dk_moc(nhanh, df), M["xh"],
           ", nhiệt độ nóng chảy và nhiệt nóng chảy của từng cấu tử" if tm else "",
           ", nhiệt độ nóng chảy và nhiệt nóng chảy tra bảng" if tm else ""))     # 09/10/2026 soát lượt 3 #2

    # --- Bảng B: tốt nhất với tốt nhất
    ten_nhom = [("thuc_dung", "<b>Giữ riêng chất theo vai</b> (vào chỉ số)"), ("giu_hba", "giu_hba_*"), ("giu_hbd", "giu_hbd_*"),
                ("giu_ca_hai", "giu_ca_hai_*"), ("tanimoto", "tanimoto_* (chỉ đọc)")]
    hang_b = []
    for k, nhan in ten_nhom:
        v = (b.get("theo_nhom") or {}).get(k)
        if not v:
            hang_b.append("<tr><td>%s</td><td colspan='7'>không có phép chia ổn định chung</td></tr>" % nhan)
            continue
        hang_b.append("<tr><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s (%d/%d)</td><td>%s (%d/%d)</td>"
                      "<td>%s</td></tr>"
                      % (nhan, v["n_phep"], vi(v["r2_moc"]), vi(v["r2_khoi_ho_tro"]), vi(v["r2_ung_vien"]),
                         dau(v["bac_1"]), v["bac_1_hon"], v["n_phep"], dau(v["bac_2"]), v["bac_2_hon"], v["n_phep"],
                         dau(v["tong"])))
    bang_b = ("<div class='khung-cuon-bang'><table><tr><th>Nhóm phép chia</th><th>Số phép chung</th>"
              "<th>R² mốc<br>%s</th><th>R² khối hỗ trợ<br>%s</th><th>R² ứng viên<br>%s</th>"
              "<th>ΔR² lên bậc hai (phép hơn)</th><th>ΔR² lên bậc ba (phép hơn)</th><th>Tổng</th></tr>%s</table></div>"
              % (ten_(u_moc, ghi["moc"]), ten_(u_khoi, ghi["khoi_ho_tro"]), ten_(u_uv, ghi["ung_vien"]),
                 "".join(hang_b)))
    v = td
    n = v["n_phep"]
    c = ["Trên <b>%d</b> phép giữ riêng chất theo vai ổn định ở cả ba mô hình, mô hình mốc có R² trung bình cao nhất (%s) đạt R² <b>%s</b>. "
         "Mô hình khối hỗ trợ có R² trung bình cao nhất (%s) đạt <b>%s</b>, tức ΔR² lên bậc hai <b>%s</b>, hơn mốc ở %d trên %d phép. Ứng viên có mô tả phân "
         "tử có R² trung bình cao nhất (%s) đạt <b>%s</b>, tức ΔR² lên bậc ba <b>%s</b>, hơn khối hỗ trợ ở %d trên %d phép."
         % (n, ten_(u_moc, ghi["moc"]), vi(v["r2_moc"]), ten_(u_khoi, ghi["khoi_ho_tro"]), vi(v["r2_khoi_ho_tro"]),
            dau(v["bac_1"]), v["bac_1_hon"], n, ten_(u_uv, ghi["ung_vien"]), vi(v["r2_ung_vien"]), dau(v["bac_2"]),
            v["bac_2_hon"], n)]
    d1, d2 = v["bac_1"], v["bac_2"]
    # 30/10/2026 (tác giả, quét lượt 4-6, mục A): ứng viên bậc ba là mô hình ghép thì ΔR² lên bậc ba gồm cả phần lợi do lấy trung
    # bình, so với một mô hình đơn chỉ dùng khối hỗ trợ. Khai ngay sau câu số, dẫn phép so cùng thuật toán (bảng dưới) bằng
    # đúng số mà đoạn dưới bảng in (ΔR² lên bậc ba trung bình trên các biểu diễn của thuật toán cao nhất, số biểu diễn dương).
    _ten_uv = ghi["ung_vien"] or ""
    _uv_ghep = _ten_uv.startswith("E1__") or _ten_uv == "E2"
    if _uv_ghep:
        _gom = ("%s thuật toán trên cùng một biểu diễn" % SO_DEM.get(len(CH.THUAT_TOAN), str(len(CH.THUAT_TOAN)))) \
            if _ten_uv.startswith("E1__") \
            else "%d mô hình đơn" % len(CH.luoi_18())
        _tt_sm = {}
        _nen_ds = [CH.ten_cau_hinh(x).split("__", 1)[1] for x in CH.luoi_18() if x["thuat_toan"] == CH.THUAT_TOAN[0]]
        for _tt in [tt for tt in CH.THUAT_TOAN if tt in a]:
            for _nen in _nen_ds:
                _x = ((a[_tt].get("bieu_dien") or {}).get("%s__%s" % (_tt, _nen)) or {})
                _y = (_x.get("bac_2") or {}).get("thuc_dung")
                if _y:
                    _tt_sm.setdefault(_tt, []).append(_y["d_tb"])
        _tt_sm = sorted(((tt, sum(z) / len(z), sum(1 for w in z if w > 0), len(z)) for tt, z in _tt_sm.items()),
                        key=lambda z: -z[1])
        c.append("Ứng viên này là mô hình ghép, nên ΔR² lên bậc ba gồm cả phần lợi do lấy trung bình %s, không chỉ phần do mô "
                 "tả phân tử chính.%s" % (_gom, (" Phép so cùng thuật toán ở bảng dưới không chứa phần lợi này: ở đó ΔR² lên bậc ba "
                                                 "trung bình trên các biểu diễn cao nhất là %s %s (dương ở %d trên %d biểu diễn)."
                                                 % (TEN_THUAT_TOAN[_tt_sm[0][0]], dau(_tt_sm[0][1]), _tt_sm[0][2], _tt_sm[0][3]))
                                                if _tt_sm else ""))
    # 21/10/2026 (soát diễn giải): “cỡ chênh R² trung bình giữa các cấu hình gần nhau” viết lại rõ (0,01 là mức báo cáo dùng để
    # phân biệt hai cấu hình), và phép so với độ lệch chuẩn giữa các hạt giống làm TẠI CHỖ trên hai mô hình của bậc 2 (`sd_tb`,
    # cùng số với cột cuối Phụ lục A), theo đúng mẫu `kiem_bao_cao._soi_cau_sd_bac_2`: “lớn hơn” khi bậc 2 ≥ cả hai, “nhỏ hơn” khi
    # bậc 2 < cả hai, “chỉ vượt” khi nằm giữa, in đủ hai độ lệch chuẩn.
    if d2 <= 0:
        c.append("Mô tả phân tử chính <b>không nâng</b> R² trung bình so với khối hỗ trợ.")
    elif d2 <= NGUONG_LUAT:
        c.append("Phần do mô tả phân tử chính <b>không vượt 0,01</b>, mức báo cáo này dùng để phân biệt hai cấu hình có R² "
                 "trung bình gần nhau.")
    else:
        c.append("Phần do mô tả phân tử chính <b>vượt 0,01</b>, mức báo cáo này dùng để phân biệt hai cấu hình có R² "
                 "trung bình gần nhau.")
    _sd2 = [x for x in ((u_uv or {}).get("sd_tb"), (u_khoi or {}).get("sd_tb")) if x is not None]
    if d2 > 0 and len(_sd2) == 2:
        _lo, _hi = min(_sd2), max(_sd2)
        _hai = "(%s và %s, cột cuối Phụ lục A)" % (vi(_sd2[0]), vi(_sd2[1]))
        if d2 < _lo:
            c.append("ΔR² lên bậc ba (%s) nhỏ hơn độ lệch chuẩn giữa các hạt giống của hai mô hình %s, nên chưa đủ cơ sở nói mô tả "
                     "phân tử chính chắc chắn nâng R² trung bình." % (dau(d2), _hai))
        elif d2 >= _hi:
            c.append("ΔR² lên bậc ba (%s) lớn hơn độ lệch chuẩn giữa các hạt giống của cả hai mô hình %s, tức phần đóng góp này vượt "
                     "dao động do hạt giống." % (dau(d2), _hai))
        else:
            c.append("ΔR² lên bậc ba (%s) chỉ vượt độ lệch chuẩn giữa các hạt giống của một trong hai mô hình %s, nên chưa đủ để "
                     "kết luận mô tả phân tử chính chắc chắn nâng R² trung bình." % (dau(d2), _hai))
    if 0 < d2 and v["bac_2_hon"] * 2 <= n:
        c.append("Mức hơn đó không đều: chỉ %d trên %d phép chia có ứng viên hơn khối hỗ trợ." % (v["bac_2_hon"], n))
    if d1 > 0 and d1 > max(d2, 0):
        c.append("Phần lớn mức tăng so với mốc đến từ <b>ΔR² lên bậc hai</b> (khối hỗ trợ), không phải từ mô tả phân tử "
                 "chính.")
    elif d1 <= 0 < d2:
        c.append("Khối hỗ trợ <b>không hơn</b> mô hình mốc trên trung bình. Mức tăng so với mốc đến từ mô tả phân tử.")
    elif d2 >= d1 > 0:
        c.append("Mô tả phân tử chính (ΔR² lên bậc ba) đóng góp nhiều hơn khối hỗ trợ (ΔR² lên bậc hai).")
    ho_duong = [(k, (b["theo_nhom"].get(k) or {}).get("bac_2")) for k in ("giu_hba", "giu_hbd", "giu_ca_hai", "tanimoto")]
    ho_duong = [(k, x) for k, x in ho_duong if x is not None]
    if ho_duong:
        # 21/10/2026: ngưỡng 0,005 (cùng ngưỡng đếm PEOE mục 7) tách “dương rõ” với “quanh 0”; thêm câu họ nào rõ nhất kèm số phép,
        # cảnh báo khi họ đó có ít phép chung.
        _nph = {k: (b["theo_nhom"].get(k) or {}).get("n_phep") or 0 for k, _ in ho_duong}
        _o = lambda k, x: "<code>%s</code> %s" % (k, dau(x))
        _d = [_o(k, x) for k, x in ho_duong if x > 0.005]
        _q0 = [_o(k, x) for k, x in ho_duong if abs(x) <= 0.005]
        _a = [_o(k, x) for k, x in ho_duong if x < -0.005]
        # 30/10/2026 (tác giả, quét lượt 4-6, mục B): ngưỡng 0,005 nhỏ hơn mức 0,01 của cùng đoạn và nhỏ hơn độ lệch chuẩn giữa các
        # hạt giống, nên bỏ chữ “rõ”. Câu họ lớn nhất viết theo ΔR², thêm câu so với độ lệch chuẩn khi đoạn đã in hai độ lệch
        # chuẩn (d2 > 0, `_sd2` đủ hai số). Câu có cụm CUM_SD nên in đủ hai số, chỉ viết “nhỏ hơn” khi số họ nhỏ hơn cả hai.
        _p = (["dương (trên 0,005) ở %s" % _ghep_va(_d)] if _d else []) + \
             (["quanh 0 (không quá 0,005 về độ lớn) ở %s" % _ghep_va(_q0)] if _q0 else []) + \
             (["âm ở %s" % _ghep_va(_a)] if _a else [])
        c.append("Theo họ phép chia, ΔR² lên bậc ba %s." % _ghep_va(_p))
        _ro = max(ho_duong, key=lambda z: abs(z[1]))
        if abs(_ro[1]) > 0.005:
            _nho_sd = ""
            if _ro[1] > 0 and d2 > 0 and len(_sd2) == 2 and _ro[1] < min(_sd2) and d2 < min(_sd2):
                _nho_sd = (", vẫn nhỏ hơn độ lệch chuẩn giữa các hạt giống của hai mô hình (%s và %s), chưa đủ kết luận"
                           % (vi(_sd2[0]), vi(_sd2[1])))
            c.append("ΔR² lên bậc ba %s ở <code>%s</code> (%s, trên %s phép chung)%s%s."
                     % ("dương lớn nhất" if _ro[1] > 0 else "âm nhiều nhất", _ro[0], dau(_ro[1]), vi(_nph[_ro[0]], 0), _nho_sd,
                        ", nhưng họ này có ít phép chung nên ΔR² dao động mạnh theo từng phép" if _nph[_ro[0]] <= 2 else ""))
    canh_moc = ""
    if v["r2_moc"] < 0:
        # ⚠ "bậc 1 lớn phần nhiều vì mốc quá tệ" chỉ đúng khi phần đưa R² từ mức âm về 0 chiếm quá nửa bậc 1 (σ: −2,91 → 0,24);
        #   với Tₑ (−0,31 → 0,83) câu đó sai. Sinh theo số.
        _phan_am = -v["r2_moc"]
        canh_moc = ("<div class='canh-bao'>⚠ <b>Mô hình mốc có R² âm</b> (%s trên các phép giữ riêng chất theo vai): dự đoán chỉ từ "
                    "thành phần và điều kiện đo còn tệ hơn lấy trung bình. Trong ΔR² lên bậc hai (%s), phần %s chỉ là đưa R² từ mức âm "
                    "đó về 0%s, nên cần đọc chính các mức R² (%s → %s → %s) chứ không chỉ đọc hiệu.</div>"
                    % (vi(v["r2_moc"]), dau(d1), vi(_phan_am),
                       ", tức phần lớn ΔR² lên bậc hai đến từ việc mốc quá tệ" if d1 > 0 and _phan_am > d1 / 2 else "",
                       vi(v["r2_moc"]), vi(v["r2_khoi_ho_tro"]), vi(v["r2_ung_vien"])))
    elif v["r2_ung_vien"] > 0 and v["r2_moc"] >= 0.5 * v["r2_ung_vien"]:
        # 21/10/2026: nhánh có áp suất trong đầu vào (độ tan khí) nêu lý do mốc đạt cao
        _ly_do_moc = ((" Điều này hợp với bản chất của %s, đại lượng phụ thuộc mạnh vào áp suất và nhiệt độ, hai biến mốc đã có "
                       "trong đầu vào." % (c0["ten_hien"][:1].lower() + c0["ten_hien"][1:]))
                      if c0.get("them_ap_suat") else "")
        c.append("Riêng mô hình mốc đã đạt R² <b>%s</b>, bằng %s %% R² của ứng viên có R² trung bình cao nhất: phần lớn khả năng dự "
                 "đoán trên chất chưa gặp đến từ thành phần và điều kiện đo.%s Toàn bộ thông tin hoá học (cộng cả hai mức ΔR²) "
                 "thêm <b>%s</b>." % (vi(v["r2_moc"]), vi(100 * v["r2_moc"] / v["r2_ung_vien"], 0), _ly_do_moc,
                                      dau(v["tong"])))
    if chon is not None:
        if chon["bac"] == 1:
            c.append("Mô hình được chọn của nhánh này (<b>%s</b>, mục %d) là một mô hình chỉ dùng khối hỗ trợ, không có mô "
                     "tả phân tử chính." % (chon["ten"], M["xh"]))
        elif chon["ten_ch"] == ghi["ung_vien"]:
            c.append("Ứng viên có R² trung bình cao nhất ở bảng này cũng là mô hình được chọn (mục %d)." % M["xh"])
        else:
            c.append("Ứng viên ở bảng này là ứng viên có R² trung bình cao nhất trong 25 ứng viên có mô tả phân tử (18 mô hình "
                     "đơn và 7 mô hình ghép), không phải mô hình được chọn <b>%s</b> (luật chọn ở mục %d)."
                     % (chon["ten"], M["xh"]))
        if chon["bac"] == 2:
            _tt = chon["cau_hinh"]["thuat_toan"]
            _x = ((((a.get(_tt) or {}).get("bieu_dien") or {}).get(chon["ten_ch"]) or {}).get("bac_2") or {}).get("thuc_dung")
            # 21/10/2026: chỉ in khi số khác câu đầu (mô hình được chọn là ứng viên tốt nhất và khối hỗ trợ cùng thuật toán của nó
            # là khối hỗ trợ tốt nhất thì hai câu trùng số)
            if _x and not (chon["ten_ch"] == ghi["ung_vien"] and dau(_x["d_tb"]) == dau(d2)
                           and (_x["hon"], _x["n"]) == (v["bac_2_hon"], n)):
                c.append("Với chính mô hình được chọn, ΔR² lên bậc ba so với khối hỗ trợ cùng thuật toán (%s khối hỗ trợ) là <b>%s</b>, "
                         "hơn ở %d trên %d phép (bảng dưới)." % (TEN_THUAT_TOAN[_tt], dau(_x["d_tb"]), _x["hon"], _x["n"]))
    canh_tm = ""
    if tm:
        # 21/10/2026: hai câu cùng ý gộp thành một câu có lý do
        canh_tm = ("<div class='canh-bao'>⚠ <b>Khối hỗ trợ của nhánh này có nhiệt độ nóng chảy Tm và nhiệt nóng chảy ΔHfus của "
                   "từng cấu tử.</b> Tm và ΔHfus là hằng số của từng chất, nên ngoài vai trò vật lý đối với nhiệt độ cộng tinh, "
                   "chúng còn giúp mô hình nhận ra chất, và một phần ΔR² lên bậc hai vì vậy là thông tin nhận diện chất chứ không thuần là "
                   "thông tin cấp hỗn hợp. ΔR² lên bậc hai cần được đọc theo từng họ ở bảng trên.</div>")

    # --- Bảng A: cùng thuật toán
    thu_tu_nen = [CH.ten_cau_hinh(x).split("__", 1)[1] for x in CH.luoi_18() if x["thuat_toan"] == CH.THUAT_TOAN[0]]
    tts = [tt for tt in CH.THUAT_TOAN if tt in a]
    hang_a = ["<tr><td><b>ΔR² lên bậc hai</b>: khối hỗ trợ − mốc</td>" + "".join(
        "<td>%s</td>" % (("%s (%d/%d)" % (dau(x["d_tb"]), x["hon"], x["n"])) if x else "—")
        for x in [((a[tt].get("bac_1") or {}).get("thuc_dung")) for tt in tts]) + "</tr>"]
    b2_tat_ca = []
    for nen in thu_tu_nen:
        o = []
        for tt in tts:
            x = (((a[tt].get("bieu_dien") or {}).get("%s__%s" % (tt, nen)) or {}).get("bac_2") or {}).get("thuc_dung")
            o.append("<td>%s</td>" % (("%s (%d/%d)" % (dau(x["d_tb"]), x["hon"], x["n"])) if x else "—"))
            if x:
                b2_tat_ca.append(("%s__%s" % (tt, nen), x))
        nen_g, peoe = _tach_nen(nen)
        hang_a.append("<tr><td><b>ΔR² lên bậc ba</b>: %s%s − khối hỗ trợ</td>%s</tr>"
                      % (TEN_NEN[nen_g], "+PEOE" if peoe else "", "".join(o)))
    bang_a = ("<div class='khung-cuon-bang'><table><tr><th>Hiệu, các phép giữ riêng chất theo vai</th>%s</tr>%s</table></div>"
              % ("".join("<th>%s</th>" % TEN_THUAT_TOAN[tt] for tt in tts), "".join(hang_a)))
    ca = []
    if b2_tat_ca:
        n_am = sum(1 for _, x in b2_tat_ca if x["d_tb"] < 0)
        n_vuot = sum(1 for _, x in b2_tat_ca if x["d_tb"] > NGUONG_LUAT)
        lo = min(b2_tat_ca, key=lambda z: z[1]["d_tb"])
        hi = max(b2_tat_ca, key=lambda z: z[1]["d_tb"])
        ca.append("So trong cùng thuật toán, ΔR² lên bậc ba âm ở <b>%d trên %d</b> mô hình đơn và vượt +0,01 ở <b>%d trên %d</b>. "
                  "Thấp nhất là %s (%s), cao nhất là %s (%s)."
                  % (n_am, len(b2_tat_ca), n_vuot, len(b2_tat_ca), theo_ten[lo[0]]["ten"] if lo[0] in theo_ten else lo[0],
                     dau(lo[1]["d_tb"]), theo_ten[hi[0]]["ten"] if hi[0] in theo_ten else hi[0], dau(hi[1]["d_tb"])))
        # 21/10/2026 (soát diễn giải): bỏ câu chép lại hàng bậc 1 của bảng, thay bằng nhận xét thuật toán nào được lợi từ mô tả
        # phân tử (số biểu diễn có bậc 2 dương và bậc 2 trung bình trên các biểu diễn của từng thuật toán).
        _tt_b2 = {}
        for ten_x, x in b2_tat_ca:
            _tt_b2.setdefault(ten_x.split("__", 1)[0], []).append(x["d_tb"])
        _tt_b2 = [(tt, sum(v_) / len(v_), sum(1 for z in v_ if z > 0), len(v_)) for tt, v_ in _tt_b2.items()]
        if _tt_b2:
            _tt_b2.sort(key=lambda z: -z[1])
            _mo = _ghep_va(["%s %s (dương ở %d trên %d biểu diễn)" % (TEN_THUAT_TOAN[tt], dau(m_), d_, n_)
                            for tt, m_, d_, n_ in _tt_b2])
            if _tt_b2[0][1] > 0:
                ca.append("ΔR² lên bậc ba trung bình trên các biểu diễn của từng thuật toán là %s. Thuật toán được lợi nhiều nhất từ mô tả "
                          "phân tử chính là <b>%s</b>." % (_mo, TEN_THUAT_TOAN[_tt_b2[0][0]]))
            else:
                ca.append("ΔR² lên bậc ba trung bình trên các biểu diễn của từng thuật toán là %s, nên không thuật toán nào được lợi trung "
                          "bình từ mô tả phân tử chính. Ít thiệt nhất là <b>%s</b>." % (_mo, TEN_THUAT_TOAN[_tt_b2[0][0]]))
    b1 = [(tt, (a[tt].get("bac_1") or {}).get("thuc_dung")) for tt in tts]
    b1 = [(tt, x) for tt, x in b1 if x]
    if b1:
        # chỉ giữ ngoại lệ bậc 1 âm (số đầy đủ ở hàng bậc 1 của bảng)
        ca.append("".join((" Với %s, khối hỗ trợ <b>kém</b> mô hình mốc của cùng thuật toán ở phần lớn phép (chỉ hơn ở %d trên %d)."
                           % (TEN_THUAT_TOAN[tt], x["hon"], x["n"])) if 2 * x["hon"] < x["n"] else
                          (" Với %s, trung bình ΔR² lên bậc hai âm (%s) dù khối hỗ trợ hơn mốc ở %d trên %d phép: vài phép kéo trung bình "
                           "xuống, chưa đủ để nói khối hỗ trợ kém hơn." % (TEN_THUAT_TOAN[tt], dau(x["d_tb"]), x["hon"], x["n"]))
                          for tt, x in b1 if x["d_tb"] < 0).strip())
        ca = [x for x in ca if x]
    canh_html = ""
    if canh:
        canh_html = ("<div class='canh-bao-do'>⚠⚠ <b>Tệp ΔR² không khớp kết quả hiện hành.</b> %s. Chạy lại "
                     "<code>tinh_delta_r2_hai_bac.py --nhanh %s --ghi</code> trước khi trích số.</div>"
                     % (", ".join(canh), nhanh))
    html_ = (tieu + canh_html + gioi_thieu
             + "<h3>So mô hình có R² trung bình cao nhất của từng bậc</h3><p>Lấy mô hình có R² trung bình cao nhất ở mỗi bậc: mô hình mốc, khối "
               "hỗ trợ, và ứng viên có mô tả phân tử (cao nhất trong 25 ứng viên có mô tả phân tử, gồm 18 mô hình đơn và 7 mô hình ghép). "
               "Trong ngoặc là số phép chia mà bên trên hơn bên dưới, trên số phép chung.</p>" + bang_b
             + "<div class='chu-giai'>%s</div>" % " ".join(c) + canh_moc + canh_tm
             + "<h3>So trong cùng thuật toán</h3><p>Mỗi thuật toán so với mốc và khối hỗ trợ của chính nó, trên các "
               "phép giữ riêng chất theo vai. Ô ghi ΔR² trung bình, trong ngoặc là số phép bên trên hơn và số phép chung.</p>" + bang_a
             + ("<div class='chu-giai'>%s</div>" % " ".join(ca) if ca else ""))
    return html_, canh


def _du_doan_luot(nhanh, u, pc, seed):
    """(y_that, y_du_doan) của một lượt; None nếu lượt không có (hạt giống bị loại).

    Mô hình ghép: dự đoán = TRUNG BÌNH CỘNG dự đoán các thành viên trên thang mô hình, đúng cách `tinh_ensemble.py`; tính lại
    từ thành viên và đối chiếu với tệp của mô hình ghép, lệch là DỪNG.
    """
    f = EN.KET_QUA / nhanh / u["thu_muc"] / pc / ("seed_%d" % seed) / "ket_qua.json"
    if not f.exists():
        return None
    k = json.loads(f.read_text(encoding="utf-8"))["du_doan_test"]
    yt, yd = np.asarray(k["y_that"], float), np.asarray(k["y_du_doan"], float)
    if u["bac"] in (3, 4):
        cac = []
        for t in u["chi_so"]["thanh_vien"]:
            kt = json.loads((EN.KET_QUA / nhanh / t / pc / ("seed_%d" % seed) / "ket_qua.json")
                            .read_text(encoding="utf-8"))["du_doan_test"]
            a = np.asarray(kt["y_that"], float)
            if len(a) != len(yt) or np.abs(a - yt).max() > 1e-5:
                raise SystemExit("[%s] %s %s seed %d: y_that thành viên %s không trùng tệp ghép" % (nhanh, u["ten_ch"], pc,
                                                                                                    seed, t))
            cac.append(np.asarray(kt["y_du_doan"], float))
        tb = np.mean(cac, axis=0)
        if np.abs(tb - yd).max() > 1e-4:
            raise SystemExit("[%s] %s %s seed %d: trung bình thành viên lệch tệp ghép" % (nhanh, u["ten_ch"], pc, seed))
        yd = tb
    return yt, yd


def sai_so_theo_nhom(nhanh, c, pcs_td, don_vi):
    """⭐ Sai số của mô hình được chọn theo NHÓM HOÁ HỌC của từng cấu tử (đơn, khối hỗ trợ hay mô hình ghép).

    Dựng lại ĐÚNG tập kiểm tra của từng lượt bằng chính hàm chia của engine (`EN._sinh_du_hat_giong`), rồi đối chiếu `y_that`
    trong `ket_qua.json` với mục tiêu của các dòng dựng lại — lệch một dòng là DỪNG. Gộp mọi dự đoán ngoài mẫu của các phép chia
    giữ chất theo vai ổn định và các hạt giống được giữ. Nhóm hoá học: `src/common/chem_family.classify_family` trên `smiles1`, `smiles2`.
    """
    from src.common.chem_family import classify_family
    df = DT.nap_du_lieu(nhanh)
    y = DT.muc_tieu(nhanh, df)
    hl = np.isfinite(y)
    if not hl.all():
        df, y = df.loc[hl].reset_index(drop=True), y[hl]
    nhan_he = EN._nhan_he(nhanh, df)
    kieu = {t_[0]: (t_[1], t_[2]) for t_ in CH.danh_sach_phep_chia(nhanh)}
    chi_so, du = [], []
    for pc in pcs_td:
        if pc not in c["theo"]:
            continue
        cac, _ = EN._sinh_du_hat_giong(nhanh, df, *kieu[pc])
        for seed, _tr, te, _m in cac:
            kq = _du_doan_luot(nhanh, c, pc, seed)
            if kq is None:
                continue          # hạt giống bị loại: không có lượt
            yt, yd = kq
            if len(yt) != len(te) or not np.allclose(yt, y[te], atol=1e-4):
                raise SystemExit("[%s] %s seed %d: tập kiểm tra dựng lại KHÔNG khớp ket_qua.json" % (nhanh, pc, seed))
            chi_so.append(te)
            du.append(yd - yt)
    if not chi_so:
        return None
    idx, e = np.concatenate(chi_so), np.concatenate(du)
    mae_chung = float(np.mean(np.abs(e)))
    _l9 = 3 if mae_chung < 10 else 2
    nhom = {}
    for vt, cot in ((1, "smiles1"), (2, "smiles2")):
        ho = df[cot].map(classify_family).values[idx]
        for h in np.unique(ho):
            m = ho == h
            nhom[(vt, h)] = {"n": int(m.sum()), "n_he": int(len(np.unique(nhan_he[idx][m]))),
                             "mae": float(np.mean(np.abs(e[m]))), "rmse": float(np.sqrt(np.mean(e[m] ** 2)))}
    _xmax_chung = max(v["mae"] for v in nhom.values()) * 1.62
    fig, axs = plt.subplots(1, 2, figsize=(9.7, max(4.2, 0.36 * max(
        sum(1 for k_ in nhom if k_[0] == v) for v in (1, 2)) + 1.6)))
    for a, vt in zip(axs, (1, 2)):
        ds_ = sorted(((h, v) for (v_, h), v in nhom.items() if v_ == vt), key=lambda z: z[1]["mae"])
        # 15/10/2026: nhóm đủ 3 hệ tô màu tính chất, nhóm dưới 3 hệ xám nhạt gạch chéo (khác nhau cả màu lẫn mẫu, in xám vẫn tách).
        _it = [v["n_he"] < 3 for _, v in ds_]
        a.barh([ho_hien(h, True) for h, _ in ds_], [v["mae"] for _, v in ds_],
               color=[MH.XAM_NHAT if x else MH.mau_tinh_chat(nhanh) for x in _it],
               edgecolor=[MH.XAM_DAM if x else "none" for x in _it], linewidth=0)
        for _b, x in zip(a.patches, _it):
            if x:
                _b.set_hatch(MH.MAU_GACH_THUA)
        for i_, (h, v) in enumerate(ds_):
            # nền trắng để vạch MAE chung không cắt ngang chữ số
            # vòng hai: cột ngắn hơn MAE chung thì nhãn đặt sau vạch, vạch đứt không cắt qua chữ số
            a.text(max(v["mae"], mae_chung) * 1.02 + 0.01, i_, "%s (%s hệ)" % (vi(v["mae"], _l9), vi(v["n_he"], 0)),
                   va="center", fontsize=8.5, zorder=5,
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.6))
        a.axvline(mae_chung, color=MH.MAU_VACH_THAM_CHIEU, ls="--", lw=1.2, zorder=2)
        a.set_xlim(0, _xmax_chung)          # vòng hai: hai khung cùng thang, đủ chỗ cho nhãn “x,xxx (nn hệ)”
        a.set_title("Cấu tử %d (%s)" % (vt, {1: "vị trí chất nhận theo nhập liệu", 2: "vị trí chất cho theo nhập liệu"}
                                       .get(vt, "chất thứ ba")), fontsize=10.5)
        a.set_xlabel("MAE ngoài mẫu (%s)" % don_vi, fontsize=10)
        a.tick_params(axis="y", labelsize=9.5)
        a.grid(axis="x", alpha=0.3)
        a.set_axisbelow(True)
        _dinh_dang_truc_viet(a, "x")
    fig.suptitle("Sai số theo nhóm hoá học, %s\nVạch đen đứt: MAE chung %s %s. Cột xám gạch chéo: dưới 3 hệ"
                 % (c["ten"], vi(mae_chung, _l9), don_vi), fontsize=11)
    fig.tight_layout(w_pad=3.0)
    bang_ = ("<div class='khung-cuon-bang'><table><tr><th>Cấu tử</th><th>Nhóm hoá học</th>"
             "<th>Số hệ</th><th>Số lượt dự đoán</th><th>MAE, %s</th><th>RMSE, %s</th>"
             "<th>MAE so với chung</th></tr>%s</table></div>"
             % (don_vi, don_vi, "".join(
                 "<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                 % (vt, ho_hien(h, True), vi(v["n_he"], 0), vi(v["n"], 0), vi(v["mae"], _l9), vi(v["rmse"], _l9),
                    ("×" + vi(v["mae"] / mae_chung, 2)) + (" ⚠ dưới 3 hệ" if v["n_he"] < 3 else ""))
                 for (vt, h), v in sorted(nhom.items(), key=lambda z: (z[0][0], -z[1]["mae"])))))
    # ⭐ Nhánh có khối Tm/ΔHfus: sai số theo ĐỘ PHỦ Tm của hai cấu tử (khi thiếu Tm, mô hình mất đặc trưng mạnh nhất).
    bang_tm = ""
    if CH.NHANH[nhanh].get("them_tm_hm"):
        from src.training_v2.khoi_tm_hm import khoi_tm_hm
        _k = khoi_tm_hm(df)[idx, 14]
        _hang, _mae_tm = [], {}
        for ten_, m in (("Mọi cấu tử có Tm", _k > 0.999), ("Chỉ một phần cấu tử có Tm", (_k > 0) & (_k <= 0.999)),
                        ("Không cấu tử nào có Tm", _k == 0)):
            if not m.any():
                continue
            yy = y[idx][m]
            _ss = float(((yy - yy.mean()) ** 2).sum())
            _mae_tm[ten_] = (float(np.mean(np.abs(e[m]))), int(m.sum()))
            _hang.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                         % (ten_, vi(int(len(np.unique(nhan_he[idx][m]))), 0), vi(int(m.sum()), 0),
                            vi(float(np.mean(np.abs(e[m]))), _l9), vi(float(np.sqrt(np.mean(e[m] ** 2))), _l9),
                            vi(1 - float((e[m] ** 2).sum()) / _ss, 3) if _ss > 0 else "-"))
        # 21/10/2026 (soát diễn giải): câu đọc bảng sinh từ số (cùng logic với quy trình mục 20)
        _du = _mae_tm.get("Mọi cấu tử có Tm")
        _khac = [(k_, v_) for k_, v_ in _mae_tm.items() if k_ != "Mọi cấu tử có Tm"]
        if _du and _khac and all(v_[0] > _du[0] for _, v_ in _khac):
            _doc_tm = ("Đọc bảng: sai số tăng khi thiếu Tm, MAE %s %s khi mọi cấu tử có Tm, %s."
                       % (vi(_du[0], _l9), don_vi, _ghep_va(["%s %s khi %s (%s lượt)" % (vi(v_[0], _l9), don_vi,
                                                                                         k_[0].lower() + k_[1:], vi(v_[1], 0))
                                                             for k_, v_ in _khac])))
        elif _du and _khac:
            _doc_tm = "Đọc bảng: sai số không tăng đều khi thiếu Tm, nên bảng này một mình chưa cho thấy tác động của việc thiếu Tm."
        else:
            _doc_tm = ""
        bang_tm = ("<h3>Sai số theo độ phủ Tm của cấu tử</h3>"
                   "<p>Cùng bộ dự đoán ngoài mẫu như trên, chia theo việc bảng tra có nhiệt độ nóng chảy (Tm) của các cấu "
                   "tử hay không. Khi thiếu Tm, khối đặc trưng Tm điền 0 kèm biến chỉ báo, nên mô hình mất đặc trưng mạnh nhất "
                   "của nó. ⚠ Bảng không tách được hai nguyên nhân: thiếu cột Tm, và việc nhóm thiếu Tm thường là chất ít gặp "
                   "hơn. Với sàng lọc, chỉ cần một cấu tử thiếu Tm là đặc trưng Tm trung bình theo phần mol bằng 0.</p>"
                   "<p>Bảng này và thí nghiệm che Tm ở đoạn sau đo <b>hai tình huống khác nhau</b>. Bảng chia các lượt dự đoán "
                   "theo các hệ vốn thiếu Tm trong dữ liệu, và mô hình đã học với kiểu thiếu này vì tập học cũng có những hệ "
                   "như vậy. Thí nghiệm che Tm thì bỏ Tm của những chất vốn có Tm ở tập kiểm tra, một kiểu thiếu mà mô hình "
                   "chưa gặp khi học, nên hai kết quả không so trực tiếp được với nhau.</p>"
                   "<div class='khung-cuon-bang'><table><tr><th>Độ phủ Tm</th><th>Số hệ</th>"
                   "<th>Số lượt dự đoán</th><th>MAE, %s</th><th>RMSE, %s</th><th>R²</th></tr>%s</table></div>"
                   "<p>%s</p><p>%s</p>"
                   % (don_vi, don_vi, "".join(_hang), _doc_tm, cau_che_tm()))
    return {"anh": anh(fig), "bang": bang_ + bang_tm, "mae_chung": mae_chung, "n": int(len(idx)),
            "n_luot": len(chi_so), "nhom": nhom}


def _ngay_viet(s):
    try:
        return datetime.fromisoformat(s).strftime("%d/%m/%Y")
    except Exception:
        return s or "—"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhanh", required=True, choices=sorted(CH.NHANH))
    args = ap.parse_args()
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

    nhanh = args.nhanh
    c0 = CH.NHANH[nhanh]
    print("=== DỰNG BÁO CÁO TỔNG QUAN | %s ===\n" % c0["ten_hien"])
    XGW = _xgw()
    if abs(XGW.NGUONG_BAC - NGUONG_LUAT) > 1e-12:
        raise SystemExit("ngưỡng luật trong xuat_goi_winner (%s) khác ngưỡng câu chữ của bộ dựng" % XGW.NGUONG_BAC)
    ds, moc, loai, hang_goc = nap(nhanh)
    n_khai = len([h for h in hang_goc if h[1] != "tham chiếu"])
    print("%d/%d ứng viên còn hiệu lực · %d/3 mốc" % (len(ds), n_khai, len(moc)))
    for t, r in loai:
        print("   ⚠ loại %-28s %s" % (t, r))
    if len(ds) < 2:
        print("\n[DỪNG] chưa đủ ứng viên để so sánh.")
        return 1
    don = [u for u in ds if u["bac"] == 2]

    pcs = [t[0] for t in CH.danh_sach_phep_chia(nhanh) if any(t[0] in c["theo"] for c in ds)]
    pcs_du = [t[0] for t in CH.danh_sach_phep_chia(nhanh)]
    # Trạng thái phép chia lấy theo mô hình HỌC THẬT (đơn, khối hỗ trợ): chỉ chúng mang số hạt giống và lý do của engine.
    hoc = [u for u in ds if u["bac"] in (1, 2)]
    tt_pc, ly_do_pc, hg_pc = {}, {}, {}
    for p in pcs_du:
        if p in pcs:
            tt_pc[p] = "on_dinh"
            continue
        o = [c["khac"].get(p, {}) for c in ds]
        tt = {x.get("trang_thai") for x in o}
        for x in ("loi_thoi", "chua_chay", "trong", "tham_khao"):
            if x in tt:
                tt_pc[p] = x
                break
        if len(tt) > 1:
            print("   ⚠ %s: trạng thái khác nhau giữa các ứng viên %s" % (p, sorted(tt - {None})))
        oh = [c["khac"].get(p, {}) for c in hoc]
        ly_do_pc[p] = next((x.get("ly_do") for x in oh if x.get("ly_do")), "")
        hg_pc[p] = min(x.get("n_hat_giong", 0) or 0 for x in oh) if oh else 0
    n_tk = sum(1 for p in pcs_du if tt_pc[p] == "tham_khao")
    n_trong = len(pcs_du) - len(pcs) - n_tk
    print("%d phép chia khai báo: %d ổn định · %d chỉ tham khảo · %d trống/khác" % (len(pcs_du), len(pcs), n_tk, n_trong))

    for tc in ("r2_thuc_dung", "r2_thuc_dung_trung_vi", "r2_thuc_dung_trong_so_n_test", "r2_nho_nhat"):
        for h, c in enumerate(sorted(ds, key=lambda c: -c["chi_so"][tc]), 1):
            c["hang_" + tc] = h
    dau_td = min(ds, key=lambda c: c["hang_r2_thuc_dung"])

    # ---- mô hình được chọn + đề xuất theo luật ----
    chon, cw, thieu_goi, lech_hn = mo_hinh_duoc_chon(nhanh, ds)
    de_xuat, de_xuat_cu, ly_do_cu = hai_luat(nhanh, hang_goc)
    # 21/10/2026: `dien_giai_luat` gọi SAU khi tính `sd_tb` (câu ứng viên nhì so với độ lệch chuẩn giữa các hạt giống)
    li_luat_cu, canh_cu = dien_giai_luat_cu(ly_do_cu, ds)
    for x in canh_cu:
        print("   ⚠ lý do luật: %s" % x)
    print("  luật ban đầu (ưu tiên mô hình gọn, chỉ để khai hậu kiểm) sẽ chọn: %s" % de_xuat_cu)
    if chon is None:
        print("   ⚠ CHƯA có mô hình được chọn trong CAU_HINH_WINNER.json (hoặc còn mô hình tạm) — báo cáo dùng đề xuất "
              "theo luật để minh hoạ và ghi rõ")
        chon = next(u for u in ds if u["ten_ch"] == de_xuat)
        da_chot = False
    else:
        da_chot = True
    khac_luat = da_chot and de_xuat is not None and chon["ten_ch"] != de_xuat
    print("  mô hình được chọn: %s · đề xuất theo luật: %s%s" % (chon["ten_ch"], de_xuat,
                                                                   " ⚠⚠ KHÁC" if khac_luat else ""))
    if thieu_goi:
        print("   ⚠ chưa thấy gói mô hình đã xuất: %s" % thieu_goi)
    if lech_hn:
        print("   ⚠ hiệu năng khai trong CAU_HINH_WINNER.json lệch tom_tat.json ở %s" % lech_hn)
    _thanh_vien = {Path(tv["thu_muc"]).parent.name for tv in (cw.get("thanh_vien") or [])}
    _goi_thua = sorted(p.parent.parent.name for p in (EN.KET_QUA / nhanh).glob("*/MO_HINH_WINNER/ke_khai.json")
                       if p.parent.parent.name not in _thanh_vien)
    if _goi_thua:
        print("   ⚠ (chỉ báo ở đây, không vào báo cáo) gói MO_HINH_WINNER của mô hình KHÔNG được chọn còn trên đĩa: %s"
              % _goi_thua)

    ben = (dau_td["hang_r2_thuc_dung"] == dau_td["hang_r2_thuc_dung_trung_vi"] == dau_td["hang_r2_nho_nhat"])
    doi_hang = sum(1 for c in ds if len({c["hang_r2_thuc_dung"], c["hang_r2_thuc_dung_trung_vi"],
                                         c["hang_r2_nho_nhat"]}) > 1)
    print("  dẫn đầu R² trung bình: %s | %d/%d ứng viên đổi hạng | thứ hạng %s"
          % (dau_td["ten_ch"], doi_hang, len(ds), "BỀN" if ben else "KHÔNG BỀN"))

    tdung, tquat, tani, kho, mo_rong = nhom_phep_chia(nhanh, pcs)
    for c in ds + moc:
        k = [c["theo"][p]["r2"] for p in kho if c["theo"].get(p, {}).get("r2") is not None]
        c["hard"] = sum(k) / len(k) if k else None
        t = [(p, c["theo"][p]["r2"]) for p in tquat if c["theo"].get(p, {}).get("r2") is not None]
        c["o_nho_nhat"] = min(t, key=lambda z: z[1])[0] if t else None
        sd = [c["theo"][p]["sd"] for p in tdung if c["theo"].get(p, {}).get("sd") is not None]
        c["sd_tb"] = sum(sd) / len(sd) if sd else None
        if c["o_nho_nhat"] and abs(c["theo"][c["o_nho_nhat"]]["r2"] - c["chi_so"]["r2_nho_nhat"]) > 1e-9:
            print("   ⚠ %s: R² nhỏ nhất tự tính lệch tom_tat.json" % c["ten_ch"])
    N = len(ds)
    li_luat, canh_luat = dien_giai_luat(de_xuat, ds)
    for x in canh_luat:
        print("   ⚠ lý do luật: %s" % x)

    # ---- khối mô hình được chọn ----
    cs = chon["chi_so"]
    if chon["bac"] in (3, 4):
        # Chỉ in thư mục của mô hình (cha của thư mục gói), không in tên thư mục gói: báo cáo dùng "mô hình được chọn".
        _goi = ", ".join("<code>%s</code>" % Path(tv["thu_muc"]).parent.name for tv in cw.get("thanh_vien") or [])
        _goi_cau = ("Gói đã xuất gồm %d thành viên (%s). Mỗi thành viên học trên toàn bộ dữ liệu (XGBoost, CatBoost chừa tập theo "
                    "dõi dừng sớm) và nằm trong thư mục kết quả của chính nó. Dự đoán là trung bình cộng dự đoán của các thành viên."
                    % (len(cw.get("thanh_vien") or []), _goi))
    else:
        _goi_cau = ("Gói mô hình đã xuất nằm trong thư mục <code>%s/</code>, học trên toàn bộ dữ liệu (trừ tập theo dõi dừng sớm nếu có, với XGBoost và CatBoost), chỉ để dự đoán khi "
                    "sàng lọc." % Path((cw.get("thanh_vien") or [{}])[0].get("thu_muc", "—")).parent.as_posix())
    ghi_chon = []
    if da_chot:
        # 13/10/2026: ngày chốt sớm hơn ngày đổi luật (σ 06/10, CO₂ 07/10) thì không được viết "đúng đề xuất của luật chọn" như thể
        # luật R² cao nhất đã có lúc chốt.
        try:
            _som = (datetime.fromisoformat(cw.get("ngay")).date()
                    < datetime.strptime(NGAY_DOI_LUAT, "%d/%m/%Y").date())
        except Exception:
            _som = False
        if khac_luat:
            _cau_chot = "<b>⚠⚠ Mô hình được chọn KHÁC đề xuất của luật chọn ở dưới (R² trung bình cao nhất).</b>"
        # 22/10/2026: bỏ nhánh "chốt theo luật ban đầu" (`_som`), báo cáo không còn kể luật ban đầu (theo đề cương V14)
        else:
            # 23/10/2026 (tác giả): báo cáo không ghi ngày chốt, chỉ nêu kết quả cuối cùng
            # soát cuối 23/10: chọn theo luật như đề cương, không viết "tác giả chốt", "bảng xếp hạng chỉ là căn cứ"
            _cau_chot = "<b>Mô hình được chọn theo luật R² trung bình cao nhất</b> (luật chọn ở dưới)."
        ghi_chon.append("%s %s Số hiệu năng duy nhất hợp lệ là "
                        "các R² ngoài mẫu trong báo cáo này. R² của gói đã xuất trên chính dữ liệu học không phải hiệu năng."
                        % (_cau_chot, _goi_cau))
        if GHI_THEM_CHOT.get(nhanh):
            ghi_chon.append(GHI_THEM_CHOT[nhanh])
        if thieu_goi:
            ghi_chon.append("⚠⚠ Chưa thấy gói đã xuất ở %s." % ", ".join("<code>%s</code>" % x for x in thieu_goi))
        if lech_hn:
            ghi_chon.append("⚠⚠ Số hiệu năng khai cho mô hình được chọn lệch <code>tom_tat.json</code> ở %s."
                            % ", ".join(lech_hn))
    else:
        ghi_chon.append("⚠⚠ <b>Chưa có mô hình được chọn.</b> Khối này hiện đề xuất theo luật để minh hoạ. Quyết định "
                        "cuối cùng thuộc về người.")
    khuyen = (
        '<div class="khuyen"><div class="khuyen-tieu">Mô hình được chọn cho sàng lọc, %s</div>'
        '<div class="khuyen-ten">★ %s <code>%s</code></div>'
        '<div class="khuyen-so">Loại: %s &nbsp;·&nbsp; R² trung bình <b>%s</b> trên %d phép chia, hạng %d trên %d ứng viên '
        '&nbsp;·&nbsp; trung vị <b>%s</b>, hạng %d &nbsp;·&nbsp; R² có trọng số theo cỡ tập kiểm tra <b>%s</b>, hạng %d '
        '&nbsp;·&nbsp; R² nhỏ nhất <b>%s</b> ở <code>%s</code>, hạng %d</div>'
        '<div class="khuyen-ghi">%s</div></div>'
        % (c0["ten_hien"], chon["ten"], chon["ten_ch"], TEN_BAC_DAI[chon["bac"]], vi(cs["r2_thuc_dung"]),
           cs.get("n_phep_chia_thuc_dung", 0), chon["hang_r2_thuc_dung"], N, vi(cs["r2_thuc_dung_trung_vi"]),
           chon["hang_r2_thuc_dung_trung_vi"], vi(cs["r2_thuc_dung_trong_so_n_test"]),
           chon["hang_r2_thuc_dung_trong_so_n_test"], vi(cs["r2_nho_nhat"]), chon["o_nho_nhat"] or "—",
           chon["hang_r2_nho_nhat"], " ".join(ghi_chon)))

    dem_bac = {b: sum(1 for u in ds if u["bac"] == b) for b in (1, 2, 3, 4)}
    # Mô hình được chọn thuộc nhóm khối hỗ trợ (nhóm thêm vào danh sách ứng viên SAU khi xem kết quả): không có nhóm này thì luật
    # chọn gì (ứng viên đầu bảng khi bỏ nhóm ấy; chỉ để khai, không phải luật mới).
    _cau_bac_sau = ""
    if chon["bac"] == 1:
        _thay = max((u for u in ds if u["bac"] >= 2), key=lambda u: u["chi_so"]["r2_thuc_dung"], default=None)
        _cau_bac_sau = (" Ở nhánh này mô hình được chọn thuộc <b>đúng nhóm được thêm sau</b>. Không có nhóm này thì luật "
                        "chọn <b>%s</b> (<code>%s</code>, R² trung bình %s, kém mô hình được chọn %s)."
                        % (_thay["ten"], _thay["ten_ch"], vi(_thay["chi_so"]["r2_thuc_dung"]),
                           vi(cs["r2_thuc_dung"] - _thay["chi_so"]["r2_thuc_dung"]))) if _thay else ""
    khoi_luat = (
        "<h3>Đề xuất theo luật chọn</h3>"
        "<p>Luật chọn: xếp %d ứng viên (%s) theo R² trung bình và chọn ứng viên có R² trung bình <b>cao nhất</b>. R² nhỏ nhất, "
        "trung vị và R² có trọng số theo cỡ tập kiểm tra được báo cáo kèm để đọc độ bền, không dùng để chọn. Áp luật cho nhánh "
        "này:</p><ol>%s</ol>"
        % (N, " · ".join("%d %s" % (dem_bac[b], TEN_BAC_DAI[b]) for b in (2, 3, 4, 1) if dem_bac[b]),
           "".join("<li>%s</li>" % x for x in li_luat)))
    if de_xuat is None:
        khoi_luat += "<div class='canh-bao-do'>⚠⚠ Luật chọn không trả đề xuất (thiếu kết quả).</div>"
    elif khac_luat:
        khoi_luat += ("<div class='canh-bao-do'>⚠⚠ <b>Mô hình được chọn khác đề xuất theo luật.</b> Luật đề xuất <b>%s</b> "
                      "(<code>%s</code>), còn mô hình được chọn là <b>%s</b> (<code>%s</code>). Lệch này chỉ hợp lệ khi lý do "
                      "đã ghi ở ghi chú chọn mô hình, nếu không thì mô hình chưa được chốt đúng.</div>"
                      % (next(u["ten"] for u in ds if u["ten_ch"] == de_xuat), de_xuat, chon["ten"], chon["ten_ch"]))
    else:
        khoi_luat += ("<div class='dung'>Đề xuất theo luật: <b>%s</b> (<code>%s</code>)%s</div>"
                      % (chon["ten"], chon["ten_ch"], ", trùng mô hình được chọn." if da_chot else "."))
    # ⭐ Hậu kiểm PHẢI KHAI (GHI_CHU_CHON_WINNER mục 3, 5): luật đổi SAU khi có kết quả cả bốn tính chất; nêu luật ban đầu sẽ chọn gì.
    # 21/10/2026 (soát diễn giải): một tên thống nhất "luật ban đầu (ưu tiên mô hình gọn)"; câu dồn tách ba câu; nêu hệ quả khi
    # R² nhỏ nhất của mô hình được chọn cao hơn; nối ý khi ứng viên luật ban đầu chọn là mô hình khối hỗ trợ (nhóm thêm sau).
    u_cu = next((u for u in ds if u["ten_ch"] == de_xuat_cu), None)
    _cau_cu_khoi = ""
    if de_xuat_cu is None or u_cu is None:
        _cau_cu = "Ở nhánh này chưa tính được luật ban đầu sẽ chọn gì (thiếu kết quả)."
    elif de_xuat_cu == de_xuat:
        _cau_cu = ("Ở nhánh này luật ban đầu <b>cũng chọn</b> %s (<code>%s</code>), nên việc đổi luật không đổi mô hình "
                   "được chọn." % (u_cu["ten"], u_cu["ten_ch"]))
    else:
        _u_moi = next(u for u in ds if u["ten_ch"] == de_xuat)
        _nn_m, _nn_c = _u_moi["chi_so"]["r2_nho_nhat"], u_cu["chi_so"]["r2_nho_nhat"]
        _cau_cu = ("Ở nhánh này luật ban đầu <b>sẽ chọn %s</b> (<code>%s</code>, R² trung bình %s, R² nhỏ nhất %s), không "
                   "phải %s (R² trung bình %s, R² nhỏ nhất %s). Các bước của luật ban đầu:<ol>%s</ol>Mô hình có R² "
                   "trung bình cao nhất ở nhánh này có R² nhỏ nhất %s mô hình luật ban đầu chọn (%s so với %s)%s."
                   % (u_cu["ten"], u_cu["ten_ch"], vi(u_cu["chi_so"]["r2_thuc_dung"]), vi(_nn_c), _u_moi["ten"],
                      vi(_u_moi["chi_so"]["r2_thuc_dung"]), vi(_nn_m), "".join("<li>%s</li>" % x for x in li_luat_cu),
                      "<b>cao hơn</b>" if _nn_m > _nn_c else ("<b>thấp hơn</b>" if _nn_m < _nn_c else "bằng"),
                      vi(_nn_m), vi(_nn_c),
                      ", nên đổi luật không đánh đổi độ bền ở phép chia khó nhất" if _nn_m > _nn_c else ""))
        if u_cu["bac"] == 1:
            _cau_cu_khoi = (" Ứng viên mà luật ban đầu chọn ở nhánh này (<b>%s</b>) thuộc chính nhóm được thêm sau đó."
                            % u_cu["ten"])
    # 22/10/2026 (quyết định của đề tài, chọn "Bỏ ở báo cáo và slide"): đề cương V14 bỏ phần luật ban
    # đầu (ưu tiên mô hình gọn) và câu "chốt sau khi xem kết quả", nên khối hậu kiểm dưới KHÔNG còn in vào báo cáo (giữ mã để tra lại;
    # ghi nhận hạn chế vẫn ở HAN_CHE_KHAI_LUAN_VAN.md).
    _khoi_hau_kiem_bo_2210 = (
        "<div class='chu-giai'><b>Luật chọn được chốt sau khi xem kết quả: giới hạn phải khai.</b> Tiêu chí R² trung bình cao "
        "nhất được chốt ngày %s, sau khi có kết quả của cả bốn tính chất. Tiêu chí này thay cho luật ban đầu (ưu tiên mô hình "
        "gọn), vốn xếp ứng viên thành bốn bậc từ gọn đến phức tạp (%s). Theo luật ban đầu, chỉ lên bậc phức tạp hơn khi R² "
        "trung bình tốt nhất của bậc đó cao hơn R² trung bình tốt nhất của mọi bậc gọn hơn quá 0,01, và trong bậc được chọn thì lấy "
        "ứng viên có R² trung bình cao nhất. Đây là quyết định hậu kiểm. %s Ba mô hình chỉ dùng khối hỗ trợ cũng được đưa vào "
        "danh sách ứng viên <b>sau</b> khi phân tích đóng góp của mô tả phân tử (mục %d), tức là sau khi đã xem kết quả đánh "
        "giá.%s%s<br>Hai luật trên cả bốn tính chất (số lấy từ kết quả đánh giá của từng nhánh):%s</div>"
        % (NGAY_DOI_LUAT, " → ".join(TEN_BAC_DAI[b] for b in (1, 2, 3, 4)), _cau_cu, M["dt"], _cau_cu_khoi, _cau_bac_sau,
           html_bang_hai_luat(nhanh)))

    # ---- thứ hạng theo ba tiêu chí ----
    canh_bao = ""
    if not ben:
        # 21/10/2026 (soát diễn giải): chia mức theo độ tụt hạng (tụt nhiều nhất tới hạng 3 là nhẹ, tới một phần tư số ứng viên
        # là vừa, sâu hơn là nặng) và in khoảng cách bằng số tới ứng viên đứng đầu của tiêu chí đó.
        _tc = (("r2_thuc_dung_trung_vi", "trung vị"), ("r2_nho_nhat", "R² nhỏ nhất"))
        _tut = []
        for k, nh in _tc:
            if dau_td["hang_" + k] > 1:
                _dau_k = min(ds, key=lambda c: c["hang_" + k])
                _gt = dau_td["chi_so"][k]
                _tut.append((nh, dau_td["hang_" + k], _gt, _dau_k, _dau_k["chi_so"][k]))
        _giu = [nh for k, nh in _tc if dau_td["hang_" + k] == 1]
        _sau = max(h for _, h, _, _, _ in _tut) if _tut else 1
        _muc = ("nhe" if _sau <= 3 else "vua" if _sau <= -(-N // 4) else "nang")
        canh_bao = (
            "<div class='canh-bao'><strong>%s</strong> Có %d trên %d ứng viên đổi hạng khi so đủ ba tiêu chí R² trung bình, trung "
            "vị và R² nhỏ nhất. Ứng viên dẫn đầu theo R² trung bình là <strong>%s</strong>, nhưng nó xếp %s%s. %s</div>"
            % ({"nhe": "⚠ Thứ hạng gần bền, chỉ tụt nhẹ.", "vua": "⚠ Thứ hạng chưa bền.",
                "nang": "⚠⚠ Thứ hạng không bền."}[_muc],
               doi_hang, N, dau_td["ten"],
               _ghep_va(["hạng %d theo %s (%s, kém ứng viên đứng đầu tiêu chí này là %s %s)"
                         % (h, nh, vi(g), d_["ten"], vi(gd - g)) for nh, h, g, d_, gd in _tut]),
               ("" if not _giu else ", còn theo %s nó vẫn hạng 1" % " và ".join(_giu)),
               {"nhe": "Mức tụt nhỏ, nhưng vẫn chưa gọi được là dẫn đầu bền vững theo mọi tiêu chí.",
                "vua": "<b>Vì vậy chưa thể gọi ứng viên này là dẫn đầu bền vững.</b>",
                "nang": "<b>Vì vậy chưa thể gọi ứng viên này là dẫn đầu bền vững.</b>"}[_muc]))
    # 21/10/2026: bỏ câu "Mô hình được chọn cũng dẫn đầu theo R² trung bình, đúng tiêu chí của luật chọn" (ý này đã có ở khối mô
    # hình được chọn và hộp đề xuất theo luật).
    if dau_td is chon:
        cau_dau = ""
    else:
        _ch = dau_td["chi_so"]["r2_thuc_dung"] - cs["r2_thuc_dung"]
        cau_dau = ("⚠ Dẫn đầu theo R² trung bình là <b>%s</b> (%s, %s), hơn mô hình được chọn <b>%s</b>. Luật chọn ứng viên có R² "
                   "trung bình cao nhất, nên mô hình được chọn <b>khác</b> đề xuất của luật (R² nhỏ nhất %s so với %s), xem luật ở "
                   "trên." % (dau_td["ten"], TEN_BAC[dau_td["bac"]], vi(dau_td["chi_so"]["r2_thuc_dung"]), dau(_ch),
                                         vi(cs["r2_nho_nhat"]), vi(dau_td["chi_so"]["r2_nho_nhat"])))
    cau_dau += ("%sTheo bốn chỉ số, mô hình được chọn đứng hạng %d (R² trung bình), %d (trung vị), %d (trọng số theo cỡ tập "
                "kiểm tra) và %d (R² nhỏ nhất) trên %d ứng viên."
                % (" " if cau_dau else "", chon["hang_r2_thuc_dung"], chon["hang_r2_thuc_dung_trung_vi"],
                   chon["hang_r2_thuc_dung_trong_so_n_test"], chon["hang_r2_nho_nhat"], N))
    _nn_dau = min(ds, key=lambda c: c["hang_r2_nho_nhat"])
    if _nn_dau is not chon:
        cau_dau += (" Cao nhất theo R² nhỏ nhất là <b>%s</b> (%s)." % (_nn_dau["ten"], vi(_nn_dau["chi_so"]["r2_nho_nhat"])))

    def _o(u, khoa):
        return "%s (%d)" % (vi(u["chi_so"][khoa]), u["hang_" + khoa])
    hang_xh = "".join(
        "<tr%s><td>%d</td><td>%s%s</td><td><code>%s</code></td><td>%s</td><td><b>%s</b> (%d)</td><td>%s</td><td>%s</td>"
        "<td>%s</td><td>%s</td><td>%s</td></tr>"
        % (" class='hang-chon'" if c is chon else "", c["hang_r2_thuc_dung"], c["ten"], " ★" if c is chon else "",
           c["ten_ch"], TEN_BAC[c["bac"]], vi(c["xh"]["r2_thuc_dung"]), c["xh"]["n_phep_chia_thuc_dung"] or 0,
           _o(c, "r2_thuc_dung_trung_vi"), _o(c, "r2_thuc_dung_trong_so_n_test"), _o(c, "r2_nho_nhat"),
           c["o_nho_nhat"] or "—", vi(c["hard"]))
        for c in sorted(ds, key=lambda c: c["hang_r2_thuc_dung"]))
    hang_xh += "".join(
        "<tr class='hang-moc'><td>—</td><td>%s</td><td><code>%s</code></td><td>mốc, không phải ứng viên</td>"
        "<td>%s (%d)</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
        % (m["ten"], m["ten_ch"], vi(m["xh"]["r2_thuc_dung"]), m["xh"]["n_phep_chia_thuc_dung"] or 0,
           vi(m["chi_so"]["r2_thuc_dung_trung_vi"]), vi(m["chi_so"]["r2_thuc_dung_trong_so_n_test"]),
           vi(m["chi_so"]["r2_nho_nhat"]), m["o_nho_nhat"] or "—", vi(m["hard"]))
        for m in sorted(moc, key=lambda m: -m["chi_so"]["r2_thuc_dung"]))

    # ---- các khối cảnh báo sau mục 2 ----
    _hg = {}
    for p in pcs:
        v = [c["theo"][p].get("n_hat_giong") for c in hoc if c["theo"].get(p, {}).get("n_hat_giong") is not None]
        if v:
            _hg[p] = min(v)
    _toi_da = max(_hg.values()) if _hg else 0
    _mong = sorted((k for k, v in _hg.items() if v < _toi_da), key=lambda k: _hg[k])
    khoi_hat_giong = ""
    if _mong:
        _o1, _v1 = chon["o_nho_nhat"], cs["r2_nho_nhat"]
        _o2, _v2 = dau_td["o_nho_nhat"], dau_td["chi_so"]["r2_nho_nhat"]
        # 13/10/2026: không mở câu bằng "1 trên 26", bỏ "/" và "chống lưng" (LUAT_VIET_VAN)
        if len(_mong) == 1:
            _cau_mong = ("Một phép chia ổn định (<code>%s</code>) chỉ còn %d trên %d hạt giống ở <b>mọi</b> mô hình, vì ở đó một "
                         "số hạt giống cho tập kiểm tra không đủ điểm hoặc không đủ hệ để chấm, nên R² ở đó dựa trên ít hạt giống "
                         "hơn." % (_mong[0], _hg[_mong[0]], _toi_da))
        else:
            _cau_mong = ("Có %d trên %d phép chia ổn định thiếu hạt giống ở <b>mọi</b> mô hình, vì ở đó một số hạt giống cho tập "
                         "kiểm tra không đủ điểm hoặc không đủ hệ để chấm: %s. R² ở các phép chia này dựa trên ít hạt giống hơn "
                         "phần còn lại."
                         % (len(_mong), len(pcs),
                            ", ".join("<code>%s</code> còn %d trên %d hạt giống" % (p, _hg[p], _toi_da) for p in _mong)))
        khoi_hat_giong = ('<div class="canh-bao">⚠ <b>Không phải phép chia nào cũng đủ %d hạt giống.</b> %s'
                          % (_toi_da, _cau_mong))
        if _o1 and _hg.get(_o1, _toi_da) < _toi_da:
            khoi_hat_giong += (" ⚠ R² nhỏ nhất <b>%s</b> của mô hình được chọn nằm ở <code>%s</code>, một trong những phép "
                               "chia thiếu hạt giống đó (%d trên %d hạt giống), nên đọc nó thận trọng."
                               % (vi(_v1), _o1, _hg[_o1], _toi_da))
        if dau_td is not chon and _o2 and _hg.get(_o2, _toi_da) < _toi_da:
            khoi_hat_giong += (" R² nhỏ nhất <b>%s</b> của ứng viên dẫn đầu theo R² trung bình cũng nằm ở phép chia thiếu hạt "
                               "giống <code>%s</code> (%d trên %d hạt giống)." % (vi(_v2), _o2, _hg[_o2], _toi_da))
        khoi_hat_giong += '</div>'

    _n_am = sum(1 for c in ds if c["chi_so"]["r2_nho_nhat"] < 0)
    khoi_am = ""
    if _n_am:
        _xau = min(ds, key=lambda c: c["chi_so"]["r2_nho_nhat"])
        khoi_am = (
            '<div class="canh-bao">⚠⚠ <b>%s có R² nhỏ nhất âm.</b> Nghĩa là ở ít nhất một phép giữ riêng chất '
            'theo vai hoặc phép phân tầng, %s ứng viên dự đoán <b>tệ hơn việc lấy trung bình</b> làm dự đoán. Thấp nhất là <b>%s</b> của %s ở '
            '<code>%s</code>%s. Đây là giới hạn cần nêu trước khi dùng bất kỳ mô hình nào của nhánh này.</div>'
            % ("Cả %d ứng viên đều" % N if _n_am == N else "Có %d trên %d ứng viên" % (_n_am, N),
               "mọi" if _n_am == N else "những", vi(_xau["chi_so"]["r2_nho_nhat"]), _xau["ten"],
               _xau["o_nho_nhat"] or "—",
               (", còn của mô hình được chọn là <b>%s</b> ở <code>%s</code>" % (vi(cs["r2_nho_nhat"]), chon["o_nho_nhat"]))
               if _xau is not chon and cs["r2_nho_nhat"] < 0 else ""))

    # ⭐ "HBA chưa thấy" của giu_hba_* là MUỐI chưa thấy; ion_hba_* giữ cả nhóm ion chính. Hai số cạnh nhau, mô hình được chọn.
    khoi_ion = ""
    _hang_ion, _hieu_ion = [], []
    for _pt in (5, 10, 15, 20):
        _a = chon["theo"].get("giu_hba_%d" % _pt, {}).get("r2")
        _b = chon["theo"].get("ion_hba_%d" % _pt, {}).get("r2")
        _bk = chon["khac"].get("ion_hba_%d" % _pt, {})
        if _a is None and _b is None and _bk.get("trang_thai") != "tham_khao":
            continue
        _hang_ion.append("<tr><td>%d %%</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                         % (_pt, vi(_a) if _a is not None else "—",
                            vi(_b) if _b is not None else ("(%s) chỉ tham khảo" % vi(_bk["r2"])
                                                           if _bk.get("trang_thai") == "tham_khao" else "—"),
                            dau(_b - _a) if (_a is not None and _b is not None) else "-"))
        if _a is not None and _b is not None:
            _hieu_ion.append((_pt, _b - _a))
    if _hang_ion:
        # 21/10/2026 (soát diễn giải): nói đúng phép giữ ra của giu_hba_* (từng chất ở vị trí chất nhận), định nghĩa hiệu số, và
        # câu đọc sinh từ dấu của hiệu số theo từng tỉ lệ (nhất quán âm, nhất quán dương, hay đổi dấu).
        _am = [p_ for p_, h_ in _hieu_ion if h_ < 0]
        _duong = [p_ for p_, h_ in _hieu_ion if h_ > 0]
        _pt_ = lambda ds_: _ghep_va(["%d %%" % p_ for p_ in ds_])
        if len(_hieu_ion) < 2:
            _doc_ion = ("Chỉ một tỉ lệ có đủ hai số, chưa đủ để đọc chiều của hiệu số." if _hieu_ion else
                        "Không tỉ lệ nào có đủ hai số ổn định để tính hiệu số.")
        elif _am and not _duong:
            _doc_ion = ("Hiệu số âm ở cả %s tỉ lệ (từ %s đến %s): khi cả nhóm ion chính bị giữ ra, mô hình được chọn dự đoán "
                        "kém hơn, nên một phần hiệu năng ở <code>giu_hba_*</code> dựa vào việc đã gặp ion chính qua muối khác."
                        % (vi(len(_am), 0), dau(max(h_ for _, h_ in _hieu_ion)), dau(min(h_ for _, h_ in _hieu_ion))))
        elif _duong and not _am:
            _doc_ion = ("Hiệu số dương ở cả %s tỉ lệ: giữ ra cả nhóm ion chính không làm mô hình được chọn kém đi, nên chưa "
                        "thấy dấu hiệu hiệu năng dựa vào việc đã gặp ion. Hai tập kiểm tra khác cỡ và khác thành phần, nên hiệu "
                        "dương không có nghĩa phép giữ ion dễ hơn." % vi(len(_duong), 0))
        else:
            _doc_ion = ("Hiệu số đổi dấu giữa các tỉ lệ (âm ở %s, dương ở %s), nên chưa thấy bằng chứng nhất quán rằng hiệu "
                        "năng của mô hình được chọn dựa vào việc đã gặp ion chính." % (_pt_(_am) or "không tỉ lệ nào",
                                                                                      _pt_(_duong) or "không tỉ lệ nào"))
        khoi_ion = (
            '<div class="chu-giai"><b>Chất nhận chưa thấy và ion chưa thấy</b> (mô hình được chọn %s, trung bình các hạt giống '
            'ổn định). <code>giu_hba_*</code> giữ ra từng chất ở vị trí chất nhận. Khi chất nhận là muối, cation của nó vẫn có '
            'thể có trong tập học qua muối khác. <code>ion_hba_*</code> giữ ra cả nhóm chất cùng ion chính, nên ion đó không '
            'có trong tập học. Hiệu số = R² ion_hba − R² giu_hba ở cùng tỉ lệ giữ ra. Tỉ lệ tính trên số chất (giu_hba) hoặc '
            'số nhóm ion (ion_hba) ở vị trí chất nhận, nên hai tập kiểm tra khác cỡ và khác thành phần.'
            '<table><tr><th>Tỉ lệ giữ ra</th><th>R² giu_hba</th><th>R² ion_hba</th><th>Hiệu số</th></tr>%s</table>%s</div>'
            % (chon["ten"], "".join(_hang_ion), _doc_ion))

    # ⚠⚠ Khai họ phép chia nào gần như không dự đoán được, tính trên cả 28 ứng viên.
    _ho = {}
    for c in ds:
        for p in tdung:
            v = c["theo"].get(p, {}).get("r2")
            if v is not None:
                _ho.setdefault(p.rsplit("_", 1)[0], []).append(v)
    khoi_ho = ""
    _yeu = [(h, sum(v) / len(v)) for h, v in sorted(_ho.items()) if sum(v) / len(v) < 0.10]
    if _yeu:
        _con = [chon["theo"][p]["r2"] for p in tdung if p.rsplit("_", 1)[0] not in dict(_yeu)
                and chon["theo"].get(p, {}).get("r2") is not None]
        # 21/10/2026 (soát diễn giải): bỏ khẳng định "không phải lỗi"; nêu số hạt giống còn lại của từng phép trong họ (cùng nguồn
        # `_hg` với khối hạt giống) và nói con số thấp vừa do độ khó vừa do tập kiểm tra ít hệ.
        _p_yeu = [p for p in tdung if p.rsplit("_", 1)[0] in dict(_yeu)]
        _thieu_hg = [p for p in _p_yeu if _hg.get(p, _toi_da) < _toi_da]
        _cau_hg = (("Các phép trong %s còn ít hạt giống: %s, vì nhiều hạt giống cho tập kiểm tra không đủ điểm hoặc không đủ "
                    "hệ để chấm." % ("họ này" if len(_yeu) == 1 else "các họ này",
                                     _ghep_va(["<code>%s</code> còn %d trên %d" % (p, _hg[p], _toi_da) for p in _thieu_hg])))
                   if _thieu_hg else
                   ("Mỗi phép trong %s đủ %d hạt giống." % ("họ này" if len(_yeu) == 1 else "các họ này", _toi_da)))
        khoi_ho = (
            '<div class="canh-bao">⚠⚠ <b>%s gần như không dự đoán được.</b> Trung bình trên cả %d ứng viên: %s. R² quanh '
            'hoặc dưới 0 nghĩa là không hơn việc đoán bằng trung bình. Vì %s chiếm %s trong %s phép chia của mẫu số R² '
            'trung bình, nó kéo chỉ số chính xuống. Nếu bỏ ra, R² trung bình của mô hình được chọn sẽ là <b>%s</b>. %s %s</div>'
            % ("Một họ phép chia" if len(_yeu) == 1 else "Có %d họ phép chia" % len(_yeu), N,
               ", ".join("<code>%s_*</code> đạt <b>%s</b>" % (h, vi(m)) for h, m in _yeu),
               "họ này" if len(_yeu) == 1 else "các họ này",
               vi(len(_p_yeu), 0), vi(len(tdung), 0),
               vi(sum(_con) / len(_con)) if _con else "-", _cau_hg,
               "R² thấp vừa phản ánh độ khó của chính các phép chia này, vừa chịu ảnh hưởng của tập kiểm tra nhỏ, ít hệ."
               if _thieu_hg else "R² thấp phản ánh độ khó của chính các phép chia này."))

    # ---- mục 3: ΔR² hai bậc ----
    import pandas as _pd
    _df = DT.nap_du_lieu(nhanh)
    _y = DT.muc_tieu(nhanh, _df)
    khoi_dt, canh_dt = khoi_delta_r2(nhanh, ds, moc, chon if da_chot else None, _df)
    for x in canh_dt:
        print("   ⚠ ΔR²: %s" % x)

    # ---- mục 4: bản đồ nhiệt ----
    anh_nhiet, r2_thap_nhat, n_o_am, co_o_trong = ban_do_nhiet(ds, pcs, pcs_du, chon)

    # ---- mục 5, 6: sáu ứng viên dẫn đầu + mô hình được chọn ----
    ve = sorted(ds, key=lambda c: -c["chi_so"]["r2_thuc_dung"])[:6]
    if chon not in ve:
        ve.append(chon)
    anh_tq_hoa, cau_tq, kieu_duong_cong = duong_cong_tong_quat(ve, pcs, chon, nhanh)
    # 21/10/2026 (soát diễn giải): "mốc" chỉ dùng cho mốc chỉ điều kiện, ở đây nói "tỉ lệ giữ ra". Tỉ lệ cho R² thấp nhất của
    # từng họ đã ở bảng mục 5; cảnh báo ⚠ chỉ khi có họ không đơn điệu hoặc tăng (bước chênh quá 0,005).
    _tl_khong_od = ", ".join(p for p in pcs_du if tt_pc[p] != "on_dinh" and p in CH.nhom_chi_so(nhanh)["thuc_dung"])
    _cau_khong_od = ("Các tỉ lệ giữ ra không ổn định không vào chỉ số và không vẽ ở đây (số tham khảo ở mục %d, lý do ở Phụ "
                     "lục E): <code>%s</code>." % (M["bs"], _tl_khong_od)) if _tl_khong_od else ""
    cau_khong_don_dieu = ""
    if any(k in ("khong_don_dieu", "tang") for k in kieu_duong_cong.values()):
        cau_khong_don_dieu = (
            '<div class="canh-bao">⚠ <b>Đường cong này không phải thang độ khó đơn điệu.</b> Đi sang phải không có nghĩa là '
            'khó dần. Ở những tỉ lệ giữ ra ít chất, tập kiểm tra nhỏ nên R² có thể đổi nhiều chỉ vì vài chất cá biệt. %s</div>'
            % _cau_khong_od)
    elif _cau_khong_od:
        cau_khong_don_dieu = '<div class="chu-giai">%s</div>' % _cau_khong_od
    anh_tn, bang_tn = bieu_do_tanimoto(ve, pcs, chon, nhanh)
    # ⚠ V12: ba mức của từng họ Tanimoto đọc trên mô hình được chọn, nói thẳng khi thứ tự KHÔNG đơn điệu.
    _d = chon
    _muc = []
    for _ho_t in sorted({p.rsplit("_", 1)[0] for p in tani}):
        _b = [(m, _d["theo"].get("%s_%s" % (_ho_t, m), {}).get("r2")) for m in ("de", "vua", "kho")]
        _b = [(m, v) for m, v in _b if v is not None]
        if len(_b) == 3:
            # ⚠ 06/10: bản trước chỉ nhận chiều TĂNG là "đều", nên họ giảm đều (dễ > vừa > khó, đúng trực giác) bị ghi
            #   oan "KHÔNG tăng đều, mức vừa không nằm giữa". Xét cả hai chiều.
            _de, _vua, _kho = _b[0][1], _b[1][1], _b[2][1]
            _muc.append("<li><code>%s</code> (dễ %s · vừa %s · khó %s): %s.</li>"
                        % (_ho_t, vi(_de), vi(_vua), vi(_kho),
                           "R² giảm đều theo mức khó, đúng chiều trực giác" if _de >= _vua >= _kho else
                           "R² <b>tăng</b> theo mức khó, ngược trực giác" if _de <= _vua <= _kho else
                           "<b>không đơn điệu</b>, mức vừa không nằm giữa mức dễ và mức khó"))
    # ⭐ ĐO phương sai mục tiêu và RMSE của từng tầng (phép chia Tanimoto tất định: y thật giống nhau ở mọi hạt giống).
    _do = []
    _n_hoc_tn = {}
    for p in tani:
        f = next(iter(sorted((EN.KET_QUA / nhanh / _d["thu_muc"] / p).glob("seed_*/ket_qua.json"))), None)
        if f is None:
            continue
        k = json.loads(f.read_text(encoding="utf-8"))
        y_ = np.asarray(k["du_doan_test"]["y_that"], float)
        _do.append((p, len(y_), float(np.var(y_)), _d["theo"].get(p, {}).get("r2"), _d["theo"].get(p, {}).get("rmse")))
        # 30/10/2026 (mục D): cỡ tập học của tầng, trung bình qua các hạt giống (sieu_du_lieu_chia.n_train). Cỡ tập giống nhau ở
        # mọi cấu hình cùng hạt giống. Mô hình ghép không ghi siêu dữ liệu chia, nên đọc lần lượt mô hình được chọn rồi các mô
        # hình đơn và khối hỗ trợ (như bảng phép chia của báo cáo quy trình).
        for _u in [_d] + [u for u in ds if u["bac"] in (1, 2)]:
            _nt = [(json.loads(g.read_text(encoding="utf-8")).get("sieu_du_lieu_chia") or {}).get("n_train")
                   for g in sorted((EN.KET_QUA / nhanh / _u["thu_muc"] / p).glob("seed_*/ket_qua.json"))]
            _nt = [x for x in _nt if x is not None]
            if _nt:
                _n_hoc_tn[p] = sum(_nt) / len(_nt)
                break
    _le_pv = so_le([z[2] for z in _do])
    _le_e = so_le([z[4] for z in _do])
    _thu_tu = {"de": 0, "vua": 1, "kho": 2}
    _do.sort(key=lambda z: (z[0].split("_")[1], _thu_tu.get(z[0].rsplit("_", 1)[1], 9)))
    bang_pv = ("" if not _do else
               "<div class='khung-cuon-bang'><table><tr><th>Phép chia</th><th>Điểm kiểm tra</th>"
               "<th>Phương sai mục tiêu của tập kiểm tra</th><th>R²</th><th>RMSE, %s</th></tr>%s</table></div>"
               % (c0["don_vi"], "".join(
                   "<tr><td><code>%s</code></td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                   % (p, vi(n, 0), vi(v, _le_pv), vi(r), vi(e, _le_e)) for p, n, v, r, e in _do)))
    _dm = {p: (v, e) for p, _, v, _, e in _do}
    _r2t = lambda ho_, m_: (_d["theo"].get("tanimoto_%s_%s" % (ho_, m_), {}).get("r2") or 0.0)
    _kl = []
    for _ho_t in sorted({p.split("_")[1] for p in tani}):
        a, b = _dm.get("tanimoto_%s_kho" % _ho_t), _dm.get("tanimoto_%s_de" % _ho_t)
        if not a or not b or a[1] is None or b[1] is None:
            continue
        _kl.append("<li><code>tanimoto_%s</code>: tầng khó RMSE %s so với tầng dễ %s, phương sai %s so với %s. %s.</li>"
                   % (_ho_t, vi(a[1], _le_e), vi(b[1], _le_e), vi(a[0], _le_pv), vi(b[0], _le_pv),
                      ("Tầng khó dự đoán <b>kém hơn</b> về RMSE"
                       + (", và R² tầng khó cao hơn chỉ nhờ phương sai mục tiêu lớn hơn" if _r2t(_ho_t, "kho") > _r2t(_ho_t, "de") else ""))
                      if a[1] > b[1] else
                      ("Tầng khó dự đoán <b>sát hơn</b> về RMSE"
                       + (". R² tầng khó thấp hơn chỉ vì phương sai mục tiêu của tầng nhỏ hơn, nên thứ tự R² “đúng chiều trực "
                          "giác” ở họ này là hiệu ứng mẫu số" if _r2t(_ho_t, "kho") < _r2t(_ho_t, "de") else ""))))
    bang_pv += ("" if not _kl else "<div class='chu-giai'><b>Đọc bảng.</b><ul>%s</ul></div>" % "".join(_kl))
    # 30/10/2026 (tác giả, quét lượt 4-6, mục D): giữ ra cả tầng giống nhiều nhất làm tập học mất các chất gần chúng. Dẫn cỡ tập học
    # từng tầng (`_n_hoc_tn`, đọc ở trên), chỉ nói “còn ít điểm hơn” khi đúng ở mọi họ.
    _co_hoc = [(h, _n_hoc_tn["tanimoto_%s_de" % h], _n_hoc_tn["tanimoto_%s_kho" % h])
               for h in sorted({p.split("_")[1] for p in tani})
               if "tanimoto_%s_de" % h in _n_hoc_tn and "tanimoto_%s_kho" % h in _n_hoc_tn]
    cau_co_hoc_tn = ""
    if _co_hoc:
        cau_co_hoc_tn = (" Giữ ra cả nhóm chất giống nhiều nhất cũng làm tập học mất các chất gần với chúng%s, nên tầng “dễ” "
                         "không hẳn dễ hơn. Tập học của tầng dễ trung bình có %s, của tầng khó có %s."
                         % (" và còn ít điểm hơn" if all(nd < nk for _, nd, nk in _co_hoc) else "",
                            _ghep_va(["%s điểm (<code>tanimoto_%s_de</code>)" % (vi(nd, 0), h) for h, nd, _ in _co_hoc]),
                            _ghep_va(["%s điểm (<code>tanimoto_%s_kho</code>)" % (vi(nk, 0), h) for h, _, nk in _co_hoc])))
    cau_tani_ba_muc = ("" if not _muc else
                       '<div class="chu-giai">Ba mức của từng họ, tính trên mô hình được chọn %s:<ul>%s</ul>Bảng dưới đặt '
                       'R² cạnh <b>phương sai mục tiêu</b> của chính tập kiểm tra và <b>RMSE</b>, cùng đơn vị với mục tiêu, không '
                       'phụ thuộc phương sai. Tầng có R² cao mà RMSE không thấp hơn là R² được nâng bởi phương sai lớn, '
                       'không phải dự đoán sát hơn.%s</div>' % (_d["ten"], "".join(_muc), cau_co_hoc_tn) + bang_pv)
    # Câu mở đầu mục Tanimoto SINH TỪ SỐ trên cả 28 ứng viên, phán quyết theo TỪNG họ.
    _so = []
    for _ho_t in sorted({p.split("_")[1] for p in tani}):
        pk, pd_ = "tanimoto_%s_kho" % _ho_t, "tanimoto_%s_de" % _ho_t
        cap_ = [(c["theo"][pk]["r2"], c["theo"][pd_]["r2"]) for c in ds
                if c["theo"].get(pk, {}).get("r2") is not None and c["theo"].get(pd_, {}).get("r2") is not None]
        if cap_:
            _so.append((_ho_t, sum(a > b for a, b in cap_), len(cap_)))
    _ho_nguoc = [h for h, a, n in _so if a * 2 > n]
    # 21/10/2026 (soát diễn giải): câu mở chỉ nêu số đếm theo R² trên cả các ứng viên, không kết luận, không ⚠. Kết luận đặt
    # SAU phần đọc bảng và xét cả R² (đếm trên các ứng viên) lẫn RMSE từng tầng (trên mô hình được chọn).
    cau_mo_tani = ("" if not _so else
                   "<p>%s.</p>" % ". ".join(
                       ("Ở <code>tanimoto_%s</code>, tầng khó có R² cao hơn tầng dễ ở <b>%s trên %s</b> ứng viên"
                        % (h, vi(a, 0), vi(n, 0))) if a else
                       ("Ở <code>tanimoto_%s</code>, <b>không ứng viên nào</b> trong %s có tầng khó R² cao hơn tầng dễ"
                        % (h, vi(n, 0))) for h, a, n in _so))
    _sat = {}          # họ -> True khi RMSE tầng khó thấp hơn tầng dễ (mô hình được chọn)
    for _ho_t in sorted({p.split("_")[1] for p in tani}):
        a, b = _dm.get("tanimoto_%s_kho" % _ho_t), _dm.get("tanimoto_%s_de" % _ho_t)
        if a and b and a[1] is not None and b[1] is not None:
            _sat[_ho_t] = a[1] < b[1]
    _ma = lambda ds_: _ghep_va(["<code>tanimoto_%s</code>" % h for h in ds_])
    cau_ket_tani = ""
    if _sat and all(_sat.values()):
        cau_ket_tani = ("<div class='canh-bao'>⚠ <b>Kết luận.</b> Xét theo RMSE trên mô hình được chọn, tầng khó được dự đoán "
                        "sát hơn tầng dễ ở mọi họ, nên độ tương đồng Tanimoto chưa phản ánh độ khó dự đoán ở nhánh này.%s</div>"
                        % ((" R² tầng khó cao hơn tầng dễ ở đa số ứng viên của %s vì vậy cũng không có nghĩa mô hình ngoại suy "
                            "tốt hơn trên chất ít giống tập học." % _ma(_ho_nguoc)) if _ho_nguoc else ""))
    elif _sat and not any(_sat.values()):
        if not _ho_nguoc:
            cau_ket_tani = ("<div class='chu-giai'><b>Kết luận.</b> Ở mọi họ, tầng khó có RMSE cao hơn tầng dễ (mô hình được "
                            "chọn) và R² thấp hơn ở đa số ứng viên, nên độ tương đồng Tanimoto phản ánh đúng độ khó dự đoán ở nhánh "
                            "này.</div>")
        else:
            cau_ket_tani = ("<div class='chu-giai'><b>Kết luận.</b> Ở mọi họ, tầng khó có RMSE cao hơn tầng dễ (mô hình được "
                            "chọn), nên xét theo RMSE tầng khó vẫn khó dự đoán hơn. R² tầng khó cao hơn ở đa số ứng "
                            "viên của %s chỉ do phương sai mục tiêu của tầng lớn hơn, không phải mô hình ngoại suy tốt hơn."
                            "</div>" % _ma(_ho_nguoc))
    elif _sat:
        cau_ket_tani = ("<div class='canh-bao'>⚠ <b>Kết luận.</b> Các họ cho kết quả khác nhau: xét theo RMSE trên mô hình "
                        "được chọn, tầng khó sát hơn tầng dễ ở %s nhưng kém hơn ở %s, nên chưa kết luận chung được độ tương đồng "
                        "Tanimoto có phản ánh độ khó dự đoán ở nhánh này hay không.</div>"
                        % (_ma([h for h, v_ in sorted(_sat.items()) if v_]), _ma([h for h, v_ in sorted(_sat.items()) if not v_])))

    # ---- mục 7, 8: PEOE trên mô hình đơn ----
    peoe = tac_dong_peoe(don, pcs)
    _kq_cham = hinh_cham_peoe(don, pcs, tquat, nhanh)
    anh_cham, truc_cham, ten_cap_cham, bang_cham = (_kq_cham if _kq_cham else (None, [], "", ""))

    khoi_tq = ("" if not anh_tq_hoa else
               '<h2 id="m%d">%d. Đường cong tổng quát hoá</h2><p>Mỗi đường là một ứng viên trong sáu ứng viên dẫn đầu theo '
               'R² trung bình%s, nét đậm có ★ là mô hình được chọn. Trục hoành là phần trăm chất bị giữ ra khỏi tập huấn '
               'luyện.</p>'
               % (M["dc"], M["dc"], "" if chon in sorted(ds, key=lambda c: -c["chi_so"]["r2_thuc_dung"])[:6]
                  else ", thêm mô hình được chọn")
               # 21/10/2026: bảng nhỏ (họ × tỉ lệ giữ ra) và câu đọc thay danh sách bốn câu cùng khuôn; cảnh báo đặt sau bảng
               + ('<img src="data:image/png;base64,%s" alt="Đường cong tổng quát hoá">%s%s%s'
                  % (anh_tq_hoa, "".join(cau_tq),
                     "<p class='chu-giai'>Cột đổi từ tỉ lệ đầu đến tỉ lệ cuối lấy trên giá trị chưa làm tròn, nên trừ tay hai "
                     "số hiển thị có thể lệch một đơn vị ở chữ số cuối. Ô “-” là tỉ lệ không ổn định với mô hình được chọn."
                     "</p>" if cau_tq else "", cau_khong_don_dieu)))
    khoi_tn = ("" if not anh_tn else
               '<h2 id="m%d">%d. Các phép phân tầng theo độ tương đồng Tanimoto</h2><p>Phân tầng theo độ tương đồng Tanimoto chia tập kiểm tra thành mức '
               'dễ, vừa và khó tuỳ chất kiểm tra giống chất huấn luyện tới đâu.</p>' % (M["tn"], M["tn"])
               + cau_mo_tani + cau_tani_ba_muc + cau_ket_tani
               + '<img src="data:image/png;base64,%s" alt="Phép phân tầng theo độ tương đồng Tanimoto">%s' % (anh_tn, bang_tn))
    # 15/10/2026: radar thay bằng hình chấm (TRUC_QUAN_HOA_DATA.md mục 5): hết cắt R² âm về 0, hết giới hạn 8 nan.
    khoi_cham = ("" if not anh_cham else
                 ('<h2 id="m%d">%d. Có và không có PEOE theo từng phép chia: %s</h2>' % (M["cham"], M["cham"], ten_cap_cham))
                 + ('<p>Cặp được vẽ là cặp mô hình đơn có thành viên xếp hạng R² trung bình cao nhất. Mỗi hàng của hình là '
                    'một phép chia, chấm rỗng là mô hình không có khối PEOE, chấm đặc là mô hình có khối PEOE, đoạn xám nối '
                    'hai chấm. Chấm rỗng vẽ to hơn chấm đặc, nên hai mô hình có cùng R² hiện thành chấm đặc nằm giữa vòng '
                    'rỗng. Chấm đặc nằm bên phải chấm rỗng nghĩa là PEOE nâng R² ở phép chia đó. Cả hai chấm đặt trên '
                    'cùng một trục R², kể cả phần âm, nên độ dài đoạn nối đọc thẳng được thành ΔR² và R² âm hiện đúng giá '
                    'trị.</p>'
                    '<p>Hình có đủ <b>%d</b> phép chia ổn định của các phép giữ riêng chất theo vai và các phép phân tầng, trong <b>%d</b> phép chia ổn định của '
                    'nhánh, hàng xếp theo kiểu phép chia với tên nhóm ở lề phải. Các phép giữ ít nhất một cấu tử chưa gặp '
                    '(<code>giu_mot_trong_hai_*</code>), các phép giữ ion và phép chia ngẫu nhiên không có mặt ở đây vì '
                    'không vào chỉ số nào. Bảng dưới hình ghi số của từng chấm, bảng đủ %d phép chia ở '
                    '<a href="#m%d">mục %d</a>.</p><img src="data:image/png;base64,%s" alt="Hình chấm PEOE">%s'
                    % (len(truc_cham), len(pcs), len(pcs_du), M["bs"], M["bs"], anh_cham, bang_cham)))

    # Phụ lục E trên ĐỦ phép chia khai báo, kèm trạng thái và lý do.
    _hang_e = []
    for p in pcs_du:
        if tt_pc[p] == "on_dinh":
            if p in tdung:
                _ld = "vào R² trung bình và R² nhỏ nhất"
            elif p in tquat:
                # 30/10/2026 (mục F): Tanimoto khó chỉ lấy mức khó (định nghĩa ở mục xếp hạng)
                _ld = "vào R² nhỏ nhất (cùng các phép giữ riêng chất theo vai)" + \
                      (" và Tanimoto khó" if p.startswith("tanimoto_") and p.endswith("_kho") else "")
            elif p in mo_rong:
                _ld = "giữ ít nhất một cấu tử chưa gặp, có số nhưng không vào chỉ số"
            elif p.startswith("ion_hba_"):
                _ld = "phép giữ ion, đọc cạnh giu_hba cùng tỉ lệ, không vào chỉ số"
            else:
                _ld = "chỉ để đối chiếu, không vào chỉ số"
            _hang_e.append("<tr><td><code>%s</code></td><td>ổn định</td><td>%d trên %d</td><td>%s</td></tr>"
                           % (p, _hg.get(p, 0), _toi_da, _ld))
            continue
        _hang_e.append("<tr><td><code>%s</code></td><td class='o-tk'>%s</td><td>%s</td><td>%s</td></tr>"
                       % (p, NHAN_TRANG_THAI[tt_pc[p]],
                          "không hạt giống nào" if not hg_pc.get(p) else "%d trên %d" % (hg_pc[p], _toi_da or 5),
                          _ly_do_hien(ly_do_pc.get(p) or "—")))
    bang_hg = ("<div class=\"khung-cuon-bang\"><table><tr><th>Phép chia</th><th>Trạng thái</th>"
               "<th>Số hạt giống giữ lại, ít nhất trong %d mô hình đơn và khối hỗ trợ</th><th>Lý do</th></tr>%s"
               "</table></div>" % (len(hoc), "".join(_hang_e)))

    # Phụ lục C — PEOE, cùng nguồn `peoe` với mục 7; câu về mô hình được chọn theo LOẠI của nó.
    n_loi, n_cap = sum(1 for p in peoe if p["d_tb"] > 0), len(peoe)
    _da_so = n_loi * 2 > n_cap
    _dem_c = ("<b>Không cặp nào trong %d</b> cặp" % n_cap if n_loi == 0 else "<b>%d trên %d</b> cặp" % (n_loi, n_cap))
    if chon["bac"] == 2:
        _pc = next((p for p in peoe if p["tt"] == chon["cau_hinh"]["thuat_toan"]
                    and p["nen_ma"] == chon["cau_hinh"]["nen"]), None)
        if _pc:
            _xau = sorted(peoe, key=lambda p: p["d_tb"])[0]
            _cc = ("Với cặp của mô hình được chọn (<b>%s %s</b>), PEOE làm <b>%s</b>: ΔR² trung bình <b>%s</b> trên %d phép "
                   "chia, tệ hơn ở %d và tốt hơn ở %d phép chia.%s Mô hình được chọn %s dùng PEOE."
                   % (_pc["thuat_toan"], _pc["nen"], "tệ đi" if _pc["d_tb"] < 0 else "tốt lên", dau(_pc["d_tb"]),
                      _pc["n"], _pc["te"], _pc["tot"],
                      " Đây cũng là cặp <b>âm sâu nhất</b> trong %d cặp." % len(peoe) if _xau is _pc else "",
                      "có" if chon["cau_hinh"]["peoe"] else "không"))
        else:
            _cc = ""
    elif chon["bac"] == 1:
        _cc = "Mô hình được chọn chỉ dùng khối hỗ trợ, không có mô tả phân tử chính, nên cũng không dùng PEOE."
    elif chon["bac"] == 3:
        _cc = ("Mô hình được chọn là mô hình ghép trên biểu diễn %s, %s."
               % (TEN_NEN[chon["cau_hinh"]["nen"]] + ("+PEOE" if chon["cau_hinh"]["peoe"] else ""),
                  "nên cả ba thành viên đều dùng PEOE" if chon["cau_hinh"]["peoe"] else "không thành viên nào dùng PEOE"))
    else:
        _cc = "Mô hình được chọn là mô hình ghép cả 18 mô hình đơn: 9 thành viên có PEOE và 9 thành viên không."
    # 13/10/2026: câu kết phải theo được từ số. Bản trước viết "Có. 9 trên 9 cặp … dương … Vì vậy … chưa khuyến nghị" (η): kết luận
    # không theo tiền đề. Nay in dải ΔR² trung bình của các cặp và so với NGUONG_LUAT (cỡ chênh giữa các cấu hình gần nhau).
    _dpe = sorted(p["d_tb"] for p in peoe)
    _n_vuot = sum(1 for x in _dpe if x >= NGUONG_LUAT)
    _cap_mau = "cặp mô hình đơn cùng thuật toán, cùng nền, chỉ khác bật hay tắt PEOE"
    _nguon_c = "bảng mục %d, cùng mẫu số %d phép chia" % (M["pe"], len(pcs))
    # 30/10/2026 (tác giả, quét lượt 4-6, mục C): các câu trên đếm trên mọi phép chia ổn định. Thêm số theo tiêu chí chọn mô hình
    # (R² trung bình trên các phép giữ riêng chất theo vai) và viết câu kết theo CẢ HAI mẫu số. Hai mẫu số cho kết quả khác
    # nhau (một bên nghiêng về PEOE, bên kia không) thì chỉ nói “chưa khuyến nghị”.
    _dtd = sorted(p["d_td"] for p in peoe if p.get("d_td") is not None)
    _k_td = sum(1 for x in _dtd if x > 0)
    if not _dtd:
        _tc = ""
    elif _k_td == 0:
        _tc = "không cặp nào dương (cao nhất %s)" % dau(_dtd[-1])
    else:
        _so_cap = (("cả %d cặp" % len(_dtd)) if _k_td == len(_dtd) else
                   ("%s%d trên %d cặp" % ("chỉ " if 2 * _k_td <= len(_dtd) else "", _k_td, len(_dtd))))
        _duoi = (" và đều dưới 0,005" if _dtd[-1] < 0.005 else
                 " và đều dưới 0,01" if _dtd[-1] < NGUONG_LUAT else ", lớn nhất %s" % dau(_dtd[-1]))
        _tc = "%s dương%s" % (_so_cap, _duoi)
    _tc_nghieng = bool(_dtd) and 2 * _k_td > len(_dtd) and _dtd[-1] >= NGUONG_LUAT
    _cau_tc = ("Theo tiêu chí chọn mô hình (R² trung bình trên các phép giữ riêng chất theo vai), %s." % _tc) if _tc else ""
    _mau_26 = ("Trên %d phép chia %s" % (len(pcs), "không cặp nào dương" if n_loi == 0 else
                                          ("cả %d cặp dương" % n_cap) if n_loi == n_cap else
                                          ("%s%d trên %d cặp dương" % ("chỉ " if not _da_so else "", n_loi, n_cap))))
    _ket_khac = "hai mẫu số cho kết quả khác nhau và báo cáo này chưa khuyến nghị bật khối PEOE mặc định"
    _ket_khong = "báo cáo này không khuyến nghị bật khối PEOE mặc định"
    if not _dpe:
        pl_c = "<p>Không có cặp mô hình đơn nào đủ để so PEOE.</p>"
    elif _da_so and _n_vuot == 0:
        pl_c = ("<p><b>Có, nhưng mức lợi nhỏ:</b> %s có ΔR² trung bình dương (%s), %s, đều dưới %s (%s).%s%s %s %s</p>"
                % ("<b>cả %d cặp</b>" % n_cap if n_loi == n_cap else _dem_c, _cap_mau,
                   ("từ %s đến %s" % (dau(min(x for x in _dpe if x > 0)), dau(_dpe[-1]))) if n_loi > 1 else dau(_dpe[-1]),
                   vi(NGUONG_LUAT, 2), _nguon_c,
                   "" if n_loi == n_cap else (" Các cặp còn lại không dương (thấp nhất %s)." % dau(_dpe[0])),
                   (" " + _cau_tc) if _cau_tc else "", _cc,
                   ("%s, theo tiêu chí chọn %s, nên %s." % (_mau_26, _tc, _ket_khac)) if _tc_nghieng else
                   "Vì mức lợi nằm dưới 0,01, mức báo cáo này dùng để phân biệt hai cấu hình có R² gần nhau, PEOE chưa được "
                   "khuyến nghị bật mặc định cho các tính chất khác."))
    elif _da_so:
        pl_c = ("<p><b>Có:</b> %s có ΔR² trung bình dương (%s), từ %s đến %s (%s), trong đó %s vượt %s.%s%s %s %s</p>"
                % ("<b>cả %d cặp</b>" % n_cap if n_loi == n_cap else _dem_c, _cap_mau,
                   dau(min(x for x in _dpe if x > 0)), dau(_dpe[-1]), _nguon_c,
                   "<b>cả %d cặp</b>" % n_cap if _n_vuot == n_cap else "<b>%d trên %d cặp</b>" % (_n_vuot, n_cap),
                   vi(NGUONG_LUAT, 2),
                   "" if n_loi == n_cap else (" Các cặp còn lại không dương (thấp nhất %s)." % dau(_dpe[0])),
                   (" " + _cau_tc) if _cau_tc else "", _cc,
                   ("%s, theo tiêu chí chọn %s, nên %s." % (_mau_26, _tc, _ket_khac)) if _n_vuot == n_cap and _tc and not _tc_nghieng else
                   "Mức lợi vượt 0,01, mức báo cáo này dùng để phân biệt hai cấu hình có R² gần nhau, ở mọi cặp, nên có cơ sở "
                   "cân nhắc bật PEOE mặc định cho tính chất này." if _n_vuot == n_cap else
                   "Mức lợi chỉ vượt 0,01, mức báo cáo này dùng để phân biệt hai cấu hình có R² gần nhau, ở %d trên %d cặp, nên "
                   "PEOE chưa được khuyến nghị bật mặc định." % (_n_vuot, n_cap)))
    elif n_loi == 0:
        pl_c = ("<p><b>Không.</b> Cả %d cặp đều có ΔR² trung bình không dương (%s), xem %s. ΔR² trung bình của các cặp đi từ %s "
                "đến %s. %s %s</p>"
                % (n_cap, _cap_mau, _nguon_c, dau(_dpe[0]), dau(_dpe[-1]), _cc,
                   ("%s, theo tiêu chí chọn %s, nên %s." % (_mau_26, _tc, _ket_khac if _tc_nghieng else _ket_khong)) if _tc else
                   "Vì không cặp nào được lợi khi bật PEOE, báo cáo này không khuyến nghị bật khối PEOE mặc định."))
    else:
        # 21/10/2026: có cặp dương từ 0,01 trở lên thì trả lời "Không nhất quán:" thay vì "Không."
        pl_c = ("<p><b>%s</b> Chỉ %s có ΔR² trung bình dương (%s), xem %s. ΔR² trung bình của các cặp đi từ %s đến %s. %s "
                "%s</p>"
                % ("Không nhất quán:" if _dpe[-1] >= NGUONG_LUAT else "Không.", _dem_c, _cap_mau, _nguon_c, dau(_dpe[0]),
                   dau(_dpe[-1]), _cc,
                   ("%s, theo tiêu chí chọn %s, nên %s." % (_mau_26, _tc, _ket_khac if _tc_nghieng else _ket_khong)) if _tc else
                   "Vì đa số cặp không được lợi khi bật PEOE, báo cáo này không khuyến nghị bật khối PEOE mặc định."))
    # Phụ lục B — dẫn đầu có thực sự hơn không: so với mô hình được chọn (hoặc đứng nhì nếu dẫn đầu là mô hình được chọn).
    xep = sorted(ds, key=lambda c: -c["chi_so"]["r2_thuc_dung"])
    doi_b = chon if dau_td is not chon else xep[1]
    _chenh = dau_td["chi_so"]["r2_thuc_dung"] - doi_b["chi_so"]["r2_thuc_dung"]
    _sd = [x for x in (dau_td["sd_tb"], doi_b["sd_tb"]) if x is not None]
    pl_b = ("<p>Chênh R² trung bình giữa ứng viên dẫn đầu <strong>%s</strong> (%s) và %s <strong>%s</strong> (%s) là "
            "<strong>%s</strong>, %s 0,01, mức báo cáo này dùng để phân biệt hai cấu hình có R² trung bình gần nhau. %s</p>"
            % (dau_td["ten"], vi(dau_td["chi_so"]["r2_thuc_dung"]),
               "mô hình được chọn" if doi_b is chon else "ứng viên đứng nhì", doi_b["ten"],
               vi(doi_b["chi_so"]["r2_thuc_dung"]), vi(_chenh), "dưới" if _chenh < NGUONG_LUAT else "vượt",
               # 13/10/2026: ba trường hợp tách theo số (trước: "không nhỏ hơn cả hai" rồi kết "chênh lớn hơn dao động giữa các
               # hạt giống" cả khi chênh chỉ vượt một trong hai độ lệch chuẩn)
               ("Độ lệch chuẩn giữa các hạt giống của hai mô hình, trung bình trên các phép giữ riêng chất theo vai, là %s (cột cuối Phụ lục "
                "A), nên %s."
                % (" và ".join(vi(x) for x in _sd),
                   "chênh R² trung bình nhỏ hơn cả hai độ lệch đó và <strong>không kết luận được mô hình nào tốt hơn</strong> "
                   "chỉ từ R² trung bình" if _chenh < min(_sd) else
                   "chênh R² trung bình lớn hơn cả hai độ lệch đó, tức lớn hơn dao động giữa các hạt giống" if _chenh >= max(_sd)
                   else "chênh R² trung bình chỉ vượt một trong hai độ lệch đó, chưa đủ để nói mô hình nào tốt hơn"))
                if _sd else ""))
    pl_a = ('<div class="khung-cuon-bang"><table><tr><th>Mô hình</th><th>Loại</th><th>R² trung bình</th>'
            "<th>Số phép giữ riêng chất theo vai</th><th>R² nhỏ nhất</th><th>Số phép chia tính R² nhỏ nhất</th>"
            "<th>Độ lệch chuẩn giữa các hạt giống, trung bình trên các phép giữ riêng chất theo vai</th></tr>%s</table></div>"
            % "".join("<tr><td>%s%s</td><td>%s</td><td>%s</td><td>%d</td><td>%s</td><td>%d</td><td>%s</td></tr>"
                      % (c["ten"], " ★" if c is chon else "", TEN_BAC[c["bac"]], vi(c["chi_so"]["r2_thuc_dung"]),
                         c["chi_so"].get("n_phep_chia_thuc_dung", 0), vi(c["chi_so"]["r2_nho_nhat"]),
                         c["chi_so"].get("n_phep_chia_tong_quat", 0), vi(c["sd_tb"]))
                      for c in xep + sorted(moc, key=lambda m: -m["chi_so"]["r2_thuc_dung"])))
    pl_d = ("<table><tr><th>Mẫu số</th><th>Nghĩa</th></tr>"
            "<tr><td>Giữ riêng chất theo vai</td><td>Trung bình R² trên các phép chia <code>giu_hba_*</code>, <code>giu_hbd_*</code>, "
            "<code>giu_ca_hai_*</code> còn ổn định, <b>không</b> gồm <code>giu_mot_trong_hai_*</code>. Đây là chỉ số duy nhất "
            "luật chọn dùng để chọn mô hình.</td></tr>"
            "<tr><td>Giữ ít nhất một cấu tử chưa gặp</td><td><code>giu_mot_trong_hai_*</code>. <b>Không</b> vào R² trung bình, R² nhỏ nhất hay Tanimoto "
            "khó. Vẫn có mặt ở bản đồ nhiệt, ở đường cong mục %d và trong so sánh PEOE ở mục %d.</td></tr>"
            "<tr><td>Phép giữ ion</td><td><code>ion_hba_*</code>. Gom chất theo <b>mảnh chính</b> (mảnh nhiều carbon "
            "nhất, cùng quy tắc chọn mảnh của mô đun đặc trưng) rồi giữ ra <b>cả nhóm</b>, nên cation (ví dụ choline) không được "
            "gặp ở tập học dưới muối khác. <b>Không</b> vào chỉ số nào. Đọc cạnh <code>giu_hba_*</code> cùng tỉ lệ ở khối so sánh "
            "mục %d.</td></tr>"
            "<tr><td>Giữ riêng chất theo vai và phân tầng</td><td>Các phép giữ riêng chất theo vai cộng các phép phân tầng <code>tanimoto_*</code>. R² nhỏ nhất lấy trên các phép này."
            "</td></tr>"
            "<tr><td>Ngẫu nhiên</td><td>Chia ngẫu nhiên từng điểm. Cùng một hệ nằm ở cả hai phía nên R² <b>lạc quan</b>, "
            "<strong>không dùng để xếp hạng</strong>.</td></tr>"
            "<tr><td>Trong mẫu</td><td>Khớp và chấm trên cùng tập (gói mô hình đã xuất). Không phải hiệu năng.</td></tr>"
            "</table>" % (M["dc"], M["pe"], M["xh"]))
    # 21/10/2026 (soát diễn giải): bảng tra nghĩa tên mã phép chia, sinh từ `HO_PHEP_CHIA` và các phép khai báo của nhánh. Bảng
    # riêng (không nối vào `pl_d`) để số mẫu số đếm từ `pl_d` không đổi.
    _vd_ho = {}
    for p in pcs_du:
        _vd_ho.setdefault(ho_phep_chia(p), []).append(p)
    _duoi = lambda ds_: ("số cuối là phần trăm chất (hoặc nhóm ion) giữ ra" if all(x.rsplit("_", 1)[1].isdigit() for x in ds_)
                         else "đuôi de, vua, kho là mức dễ, vừa, khó theo độ tương đồng Tanimoto"
                         if all(x.rsplit("_", 1)[1] in ("de", "vua", "kho") for x in ds_) else "-")
    pl_d_ten = ("<p>Tra nghĩa tên mã phép chia dùng trong báo cáo.</p><div class='khung-cuon-bang'><table><tr><th>Tiền tố tên mã"
                "</th><th>Kiểu phép chia</th><th>Phần đuôi</th><th>Các phép của nhánh này</th></tr>%s</table></div>"
                % "".join("<tr><td><code>%s</code></td><td>%s</td><td>%s</td><td>%s</td></tr>"
                          % (tt_, ten_, "-" if tt_ == "ngau_nhien" else _duoi(_vd_ho[ten_]),
                             ", ".join("<code>%s</code>" % x for x in _vd_ho[ten_]))
                          for tt_, ten_ in HO_PHEP_CHIA if ten_ in _vd_ho))

    # ---- mục 10: sai số theo nhóm hoá học, mô hình được chọn ----
    _ssn = sai_so_theo_nhom(nhanh, chon, tdung, c0["don_vi"])
    khoi_nhom = ""
    if _ssn:
        _mien = GOC / "NADES_AGENT" / "MIEN_AP_DUNG.json"
        if _mien.exists():
            _mm = (json.loads(_mien.read_text(encoding="utf-8")).get(nhanh) or {})
            if (_mm.get("tong") or {}).get("mae") is not None:
                print("  đối chiếu MAE chung %.6f · MIEN_AP_DUNG.json %.6f (%s)" % (_ssn["mae_chung"], _mm["tong"]["mae"],
                                                                                 _mm.get("cau_hinh")))
        # 21/10/2026 (soát diễn giải): kết luận "sai số lớn nhất, nhỏ nhất" chỉ trên nhóm đủ 3 hệ VÀ đủ N_LUOT_NHOM lượt dự
        # đoán; nhóm đủ hệ mà ít lượt có MAE cao hơn thì nêu riêng là ít dữ liệu; thêm các nhóm lớn (từ 10 % số lượt) có MAE cao
        # hơn mức chung; đơn vị sau MAE.
        N_LUOT_NHOM = 100
        _vt = {1: "vị trí chất nhận", 2: "vị trí chất cho"}
        _ten_nh = lambda k: "<b>%s</b> tại %s" % (ho_hien(k[1]), _vt.get(k[0], "cấu tử %d" % k[0]))
        _dv = c0["don_vi"]
        _tin = [(k, v) for k, v in _ssn["nhom"].items() if v["n_he"] >= 3 and v["n"] >= N_LUOT_NHOM]
        _xau = max(_tin, key=lambda z: z[1]["mae"]) if _tin else None
        _tot = min(_tin, key=lambda z: z[1]["mae"]) if _tin else None
        _l = 3 if _ssn["mae_chung"] < 10 else 2
        _it = sorted([(k, v) for k, v in _ssn["nhom"].items() if v["n_he"] >= 3 and v["n"] < N_LUOT_NHOM
                      and _xau and v["mae"] > _xau[1]["mae"]], key=lambda z: -z[1]["mae"])
        _lon = sorted([(k, v) for k, v in _ssn["nhom"].items() if v["n"] >= 0.1 * _ssn["n"] and v["mae"] > _ssn["mae_chung"]
                       and (not _xau or k != _xau[0])], key=lambda z: -z[1]["mae"])
        _cau_nhom = ""
        if _xau:
            _cau_nhom = (" Trong các nhóm từ 3 hệ và từ %s lượt dự đoán trở lên, sai số lớn nhất ở nhóm %s: MAE %s %s, gấp %s "
                         "lần chung, trên %s hệ và %s lượt dự đoán. Sai số nhỏ nhất ở nhóm %s: MAE %s %s trên %s hệ và %s lượt."
                         % (vi(N_LUOT_NHOM, 0), _ten_nh(_xau[0]), vi(_xau[1]["mae"], _l), _dv,
                            vi(_xau[1]["mae"] / _ssn["mae_chung"], 2), vi(_xau[1]["n_he"], 0), vi(_xau[1]["n"], 0),
                            _ten_nh(_tot[0]), vi(_tot[1]["mae"], _l), _dv, vi(_tot[1]["n_he"], 0), vi(_tot[1]["n"], 0)))
        if _it:
            _cau_nhom += (" Một số nhóm đủ 3 hệ nhưng dưới %s lượt có MAE cao hơn nữa: %s. Các nhóm này ít dữ liệu nên chưa đủ để "
                          "kết luận." % (vi(N_LUOT_NHOM, 0), _ghep_va(["%s (MAE %s %s, %s lượt)" % (_ten_nh(k), vi(v["mae"], _l),
                                                                                                  _dv, vi(v["n"], 0))
                                                                       for k, v in _it])))
        if _lon:
            _cau_nhom += (" Trong các nhóm lớn (từ 10 %% số lượt dự đoán trở lên), MAE cao hơn mức chung ở %s."
                          % _ghep_va(["%s (MAE %s %s, %s lượt)" % (_ten_nh(k), vi(v["mae"], _l), _dv, vi(v["n"], 0))
                                      for k, v in _lon]))
        # CO₂: hai nhóm sai số lớn nhất là azole và amine, các nhóm có thể hấp thụ CO₂ theo cơ chế hoá học (cùng tập nhãn với
        # `dung_bao_cao_quy_trinh.HO_HAP_THU_HOA_HOC`); hạn chế này khai ở báo cáo quy trình.
        _hai = [k[1] for k, _ in sorted(_tin, key=lambda z: -z[1]["mae"])[:2]]
        if nhanh == "co2" and len(_hai) == 2 and set(_hai) == {"Azole", "Amine"}:
            _cau_nhom += (" Azole và amine là các nhóm có thể hấp thụ CO₂ theo cơ chế hoá học, trong khi mô hình học chung với "
                          "hấp thụ vật lý và không có biến chỉ báo cơ chế. Hạn chế này được nêu ở phần hạn chế của "
                          "<a href=\"../report_pipeline/%s\">báo cáo quy trình huấn luyện</a>." % TEN_BAO_CAO[nhanh]["qt"])
        khoi_nhom = (
            '<h2 id="m%d">%d. Sai số theo nhóm hoá học</h2>'
            '<p>Mô hình được chọn <b>%s</b>%s. Gộp <b>%s</b> dự đoán ngoài mẫu của %s lượt (các phép giữ riêng chất theo vai ổn định × '
            'hạt giống được giữ), rồi xếp từng điểm theo nhóm hoá học của cấu tử 1 và của cấu tử 2. MAE chung <b>%s %s</b>.'
            '%s</p><img src="data:image/png;base64,%s" alt="Sai số theo nhóm hoá học">%s'
            '<div class="chu-giai"><b>Cách đọc.</b> Tập kiểm tra được dựng lại bằng đúng hàm chia của lưới và đối chiếu từng '
            'giá trị thật với tệp kết quả, nên đây là sai số ngoài mẫu thật. Một điểm có thể nằm trong tập kiểm tra của nhiều '
            'phép chia, nên “số lượt dự đoán” lớn hơn số điểm. Nhóm dưới 3 hệ (cột xám gạch chéo) có quá ít hệ để kết luận. Nhóm hoá '
            'học được gán tự động theo mẫu cấu trúc, mỗi chất một nhóm theo thứ tự ưu tiên. Sai số cao '
            'ở một nhóm có thể do nhóm đó khó, do ít dữ liệu, hoặc do vùng giá trị mục tiêu của nó khác phần còn lại. Bảng '
            'không tách được ba nguyên nhân này.</div>'
            % (M["nhom"], M["nhom"], chon["ten"],
               "" if chon["bac"] not in (3, 4) else
               " (mô hình ghép: dự đoán mỗi lượt là trung bình cộng dự đoán của %d thành viên, tính lại từ tệp kết quả của "
               "từng thành viên)" % len(chon["chi_so"]["thanh_vien"]),
               vi(_ssn["n"], 0), vi(_ssn["n_luot"], 0), vi(_ssn["mae_chung"], _l), c0["don_vi"],
               # 13/10/2026: nhãn nhóm qua ho_hien; câu tách hai để nhãn có ngoặc (betaine (ion lưỡng cực)) không đứng sát ngoặc số
               _cau_nhom,
               _ssn["anh"], _ssn["bang"]))

    # ---- thẻ số liệu mục 1 ----
    cot_id = CD.cot_dinh_danh(_df, c0["cot_vai_tro"])
    the = [("%s" % vi(len(_df), 0), "Tổng điểm dữ liệu", "mỗi điểm là một phép đo"),
           ("%s" % vi(_df[cot_id[0]].nunique(), 0), "Cấu tử 1 độc nhất", "theo phân tử"),
           ("%s" % vi(_df[cot_id[1]].nunique(), 0), "Cấu tử 2 độc nhất", "theo phân tử")]
    if "temperature_k" in _df.columns and _df["temperature_k"].nunique() > 1:
        t = _pd.to_numeric(_df["temperature_k"], errors="coerce")
        the.append(("%s đến %s K" % (vi(t.min(), 2), vi(t.max(), 2)), "Dải nhiệt độ", ""))
    if c0["them_ap_suat"] and "pressure_bar" in _df.columns:
        pb = _pd.to_numeric(_df["pressure_bar"], errors="coerce")
        the.append(("%s đến %s" % (vi(pb.min(), 2), vi(pb.max(), 1)), "Dải áp suất", "bar"))
    _lmt = so_le([float(_y.min()), float(_y.max())])
    _bo0 = lambda s_: s_.rstrip("0").rstrip(",") if "," in s_ else s_   # QUY_TAC nguyên tắc 8: "603,00" → "603"
    the.append(("%s đến %s" % (_bo0(vi(float(_y.min()), _lmt)), _bo0(vi(float(_y.max()), _lmt))), "Dải mục tiêu", c0["don_vi"]))
    _n_phu = int(EN.mat_na_phu(nhanh, _df).sum())
    if _n_phu:
        the.append((vi(len(_df) - _n_phu, 0), "Điểm đánh giá",
                    "R² chỉ đo trên phần này, còn %s điểm huấn luyện bổ trợ chỉ dùng để học" % vi(_n_phu, 0)))
    khoi_the = "".join('<div class="the"><div class="the-so">%s</div><div class="the-nhan">%s</div>'
                       '<div class="the-phu">%s</div></div>' % x for x in the)
    vt = next(u["van_tay"] for u in ds if u["bac"] in (1, 2))
    if chon["bac"] in (3, 4):
        _vt_tv = {t: next(u for u in don if u["ten_ch"] == t)["van_tay"].get("so_chieu")
                  for t in chon["chi_so"]["thanh_vien"]}
        if len(set(_vt_tv.values())) == 1:      # E1: ba thành viên cùng biểu diễn (12/10/2026)
            so_chieu = ("mô hình ghép, %d thành viên dùng chung %s chiều (%s)"
                        % (len(_vt_tv), vi(next(iter(_vt_tv.values())), 0), ", ".join(_vt_tv)))
        else:
            so_chieu = ("mô hình ghép, mỗi thành viên một số chiều: %s"
                        % ", ".join("%s %s" % (t, vi(s, 0)) for t, s in _vt_tv.items()))
    else:
        so_chieu = "%s, của mô hình được chọn %s" % (vi(chon["van_tay"].get("so_chieu"), 0), chon["ten"])
    _so_moc = sorted({m["van_tay"].get("so_chieu") for m in moc})
    _so_khoi = sorted({u["van_tay"].get("so_chieu") for u in ds if u["bac"] == 1})

    muc_luc = " · ".join(
        '<a href="#%s">%s</a>' % (neo, ten) for neo, ten in [
            ("m%d" % M["dl"], "%d. Dữ liệu" % M["dl"]),
            ("m%d" % M["xh"], "%d. Xếp hạng và khuyến nghị mô hình" % M["xh"]),
            ("m%d" % M["dt"], "%d. Thông tin cấu trúc phân tử đóng góp bao nhiêu" % M["dt"]),
            ("m%d" % M["nh"], "%d. Bản đồ nhiệt R² theo phép chia" % M["nh"])]
        + ([("m%d" % M["dc"], "%d. Đường cong tổng quát hoá" % M["dc"])] if khoi_tq else [])
        + ([("m%d" % M["tn"], "%d. Các phép phân tầng theo độ tương đồng Tanimoto" % M["tn"])] if khoi_tn else [])
        + [("m%d" % M["pe"], "%d. Tác động PEOE" % M["pe"])]
        + ([("m%d" % M["cham"], "%d. Có và không có PEOE theo từng phép chia: %s" % (M["cham"], ten_cap_cham))]
           if khoi_cham else [])
        + [("m%d" % M["bs"], "%d. Bảng số liệu đầy đủ" % M["bs"])]
        + ([("m%d" % M["nhom"], "%d. Sai số theo nhóm hoá học" % M["nhom"])] if khoi_nhom else [])
        + [("mpl", "Phụ lục thống kê")])

    hang_peoe = "".join("<tr><td>%s %s</td><td>%d</td><td>%d</td><td>%d</td><td>%s</td></tr>"
                        % (p["thuat_toan"], p["nen"], p["tot"], p["te"], p["hoa"], dau(p["d_tb"])) for p in peoe)
    # 21/10/2026 (soát diễn giải) mục 7: câu về ĐỘ LỚN, dải ΔR² trung bình của các cặp so với ngưỡng 0,005 dùng để đếm ở bảng.
    cau_peoe_do_lon = ""
    if _dpe:
        _nho = sum(1 for x in _dpe if abs(x) <= 0.005)
        cau_peoe_do_lon = (" ΔR² trung bình của các cặp đi từ %s đến %s. %s"
                           % (dau(_dpe[0]), dau(_dpe[-1]),
                              "Mọi cặp có |ΔR²| trung bình không quá 0,005, ngưỡng dùng để đếm ở bảng, nên tác động trung bình "
                              "của PEOE nhỏ ở nhánh này." if _nho == len(_dpe) else
                              "Không cặp nào có |ΔR²| trung bình dưới 0,005, ngưỡng dùng để đếm ở bảng." if _nho == 0 else
                              "Có %d trên %d cặp có |ΔR²| trung bình không quá 0,005, ngưỡng dùng để đếm ở bảng."
                              % (_nho, len(_dpe))))
        # 30/10/2026 (mục C): thêm số theo tiêu chí chọn mô hình, cạnh số trên mọi phép chia ổn định
        if _cau_tc:
            cau_peoe_do_lon += " " + _cau_tc
    # mục 4: cột thấp nhất chung và dải hẹp của các ô ổn định (đọc hình bằng số)
    _tb_cot = {p: [c["theo"][p]["r2"] for c in ds if c["theo"].get(p, {}).get("r2") is not None] for p in pcs}
    _tb_cot = {p: sum(v) / len(v) for p, v in _tb_cot.items() if v}
    cau_nhiet_doc = ""
    if _tb_cot:
        _cot_thap = min(_tb_cot, key=_tb_cot.get)
        _n_thap = sum(1 for c in ds if c["theo"] and min((p for p in pcs if c["theo"].get(p, {}).get("r2") is not None),
                                                          key=lambda p: c["theo"][p]["r2"]) == _cot_thap)
        cau_nhiet_doc = (" Cột có R² trung bình thấp nhất trên %d ứng viên là <code>%s</code> (%s)%s."
                         % (N, _cot_thap, vi(_tb_cot[_cot_thap]),
                            (", và đây là phép chia cho R² thấp nhất của %s trên %d ứng viên" % (vi(_n_thap, 0), N))
                            if _n_thap else ""))
        _o_on = [c["theo"][p]["r2"] for c in ds for p in pcs if c["theo"].get(p, {}).get("r2") is not None]
        if _o_on and max(_o_on) - min(_o_on) <= 0.3:
            cau_nhiet_doc += (" Mọi ô ổn định nằm trong dải R² từ %s đến %s, hẹp so với thang 0 đến 1, nên màu các ô gần nhau "
                              "và cần đọc số trong ô để so." % (vi(min(_o_on)), vi(max(_o_on))))

    ra = EN.GOC / "TAI_LIEU_NOP" / "BAO_CAO_NHANH" / "report_18model_overview"
    ra.mkdir(parents=True, exist_ok=True)
    f = ra / TEN_BAO_CAO[nhanh]["tq"]
    f.write_text(HTML % {
        "ten_hien": c0["ten_hien"], "don_vi": c0["don_vi"], "muc_tieu": MUC_TIEU_HIEN[nhanh],
        "f_tq": TEN_BAO_CAO[nhanh]["tq"], "f_db": TEN_BAO_CAO[nhanh]["db"],
        "f_shap": TEN_BAO_CAO[nhanh]["shap"], "f_qt": TEN_BAO_CAO[nhanh]["qt"],
        "n_ung": N, "n_khai": n_khai, "n_moc": len(moc), "n_don": dem_bac[2], "n_ens": dem_bac[3] + dem_bac[4],
        "n_khoi": dem_bac[1],
        "muc_luc": muc_luc, "khuyen": khuyen, "khoi_luat": khoi_luat, "khoi_the": khoi_the,
        "loai": ("<div class='canh-bao-do'>⚠⚠ Bị loại khỏi báo cáo:<ul>" + "".join(
            "<li><code>%s</code>: %s</li>" % x for x in loai) + "</ul></div>") if loai else "",
        "file_du_lieu": vt.get("file_du_lieu"), "bam": vt.get("bam_du_lieu"), "n_dong": vi(vt.get("n_dong"), 0),
        "so_chieu": so_chieu,
        "so_chieu_moc": ", ".join(vi(x, 0) for x in _so_moc), "so_chieu_khoi": ", ".join(vi(x, 0) for x in _so_khoi),
        "cau_so_chieu": (("Mô hình mốc: %s chiều. Các mô hình đơn có mô tả phân tử có số chiều lớn hơn, xem báo cáo "
                          "quy trình." % ", ".join(vi(x, 0) for x in _so_moc)) if chon["bac"] == 1 else
                         ("Mô hình chỉ dùng khối hỗ trợ có %s chiều, mô hình mốc có %s chiều. Các mô hình đơn khác có số "
                          "chiều khác, xem báo cáo quy trình." % (", ".join(vi(x, 0) for x in _so_khoi),
                                                                    ", ".join(vi(x, 0) for x in _so_moc)))),
        "phien_ban_ma": vt.get("phien_ban_ma"),
        "hat_giong": ", ".join(str(x) for x in vt.get("hat_giong", [])),
        "thu_vien": ", ".join("%s %s" % kv for kv in sorted((vt.get("thu_vien") or {}).items())),
        "n_phep_chia": len(pcs), "n_thuc_dung": len(tdung), "n_tani": len(tani),
        "n_mo_rong": len(mo_rong), "n_tong_quat": len(tquat),
        "n_ion": len([p for p in pcs if p.startswith("ion_hba_")]),
        "canh_bao": canh_bao, "cau_dau": cau_dau, "hang_xh": hang_xh,
        "anh_cot": hinh_bon_chi_so(ds, chon, nhanh), "anh_nhiet": anh_nhiet,
        "khoi_dt": khoi_dt,
        # 15/10/2026: thang cố định 0 đến 1 (THANG_R2), ô ổn định R² âm gạch chéo, không còn cắt thang.
        # vòng hai (soát lại): vế “ô trống” chỉ khi hình có ô trống, tả đúng ô nền trắng viền xám
        "cau_o_trong": (", ô nền trắng viền xám ghi gạch ngang là <b>trống</b>" if co_o_trong else ""),
        "khoi_thang_mau": (
            '<div class="chu-giai">Thang màu từ 0 đến 1. Không ô ổn định nào có R² âm, ô ổn định thấp nhất là <b>%s</b>, '
            'nên mọi ô ổn định đều tô theo thang.%s Bảng mục %d là bản chữ đầy đủ.</div>'
            % (vi(r2_thap_nhat), cau_nhiet_doc, M["bs"])
            if n_o_am == 0 else
            '<div class="chu-giai">Thang màu từ 0 đến 1. Chỉ <b>một</b> ô ổn định mang R² âm (<b>%s</b>), ô này để nền xám '
            'gạch chéo, số trong ô là giá trị thật.%s Bảng mục %d là bản chữ đầy đủ.</div>'
            % (vi(r2_thap_nhat), cau_nhiet_doc, M["bs"])
            if n_o_am == 1 else
            '<div class="chu-giai">Thang màu từ 0 đến 1. Trong các ô ổn định, <b>%s</b> ô mang R² âm, thấp nhất <b>%s</b>. '
            'Các ô này để nền xám gạch chéo, số trong ô là giá trị thật.%s Bảng mục %d là bản chữ đầy đủ.</div>'
            % (vi(n_o_am, 0), vi(r2_thap_nhat), cau_nhiet_doc, M["bs"])),
        "bang_r2": bang(ds, pcs, "r2", "R² trung bình trên các hạt giống giữ lại", pcs_du, tt_pc, moc),
        "bang_rmse": bang(ds, pcs, "rmse", "RMSE trung bình trên các hạt giống giữ lại, đơn vị " + c0["don_vi"],
                          pcs_du, tt_pc, moc),
        "bang_mae": bang(ds, pcs, "mae", "MAE trung bình trên các hạt giống giữ lại, đơn vị " + c0["don_vi"],
                         pcs_du, tt_pc, moc),
        "n_du": len(pcs_du), "n_tk": n_tk, "n_trong": n_trong if n_trong else "không phép nào",
        "ds_khong_on_dinh": ", ".join("<code>%s</code> (%s)" % (p, NHAN_TRANG_THAI[tt_pc[p]])
                                      for p in pcs_du if tt_pc[p] != "on_dinh") or "không có",
        "hang_peoe": hang_peoe, "n_cap": len(peoe),
        # 13/10/2026: không mở câu bằng chữ số
        "dem_peoe": ("<b>Không cặp nào trong %d</b> cặp" % len(peoe) if n_loi == 0
                     else "<b>Cả %d cặp</b>" % n_loi if n_loi == len(peoe)
                     else "Có <b>%d trên %d cặp</b>" % (n_loi, len(peoe))),
        "khoi_tq": khoi_tq, "khoi_tn": khoi_tn, "khoi_cham": khoi_cham,
        "pl_a": pl_a, "pl_b": pl_b, "pl_c": pl_c, "pl_d": pl_d, "pl_d_ten": pl_d_ten, "cau_peoe_do_lon": cau_peoe_do_lon,
        "khoi_hat_giong": khoi_hat_giong, "bang_hg": bang_hg,
        "khoi_am": khoi_am, "khoi_ho": khoi_ho, "khoi_nhom": khoi_nhom, "khoi_ion": khoi_ion,
        "n_hat_giong_max": vi(_toi_da, 0),
        "n_mau_so": {2: "Hai", 3: "Ba", 4: "Bốn", 5: "Năm", 6: "Sáu"}.get(pl_d.count("<tr>") - 1,
                                                                        str(pl_d.count("<tr>") - 1)),
        "tieu_de_plb": ("B. Ứng viên dẫn đầu %s có tốt hơn hẳn %s %s không"
                        % (dau_td["ten"], "mô hình được chọn" if doi_b is chon else "ứng viên đứng nhì", doi_b["ten"])),
        "bo_loai": ", ".join(p for p in pcs_du if tt_pc[p] != "on_dinh"
                             and p in CH.nhom_chi_so(nhanh)["tong_quat"]) or "không có",
        "M_dl": M["dl"], "M_xh": M["xh"], "M_dt": M["dt"], "M_nh": M["nh"], "M_pe": M["pe"], "M_bs": M["bs"],
        "M_dc": M["dc"],
    }, encoding="utf-8")
    TNBC.chuan_tep(f)
    print("\n✅ %s" % f)
    return 0


HTML = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(ten_hien)s, so sánh %(n_ung)s mô hình ứng viên</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:white;color:#1A1A2E;font-family:'Segoe UI',Arial,sans-serif;
     padding:24px 32px;max-width:1280px;margin:0 auto;line-height:1.6}
h1{font-size:28px;font-weight:900;color:#1565C0;margin-bottom:6px}
h2{font-size:19px;font-weight:800;color:#1565C0;margin:30px 0 8px}
h3{font-size:15px;font-weight:700;margin:18px 0 6px}
p{margin:8px 0}
ol,ul{margin:6px 0 6px 22px}
li{margin:3px 0}
.meta{color:#555;font-size:13px;margin-bottom:18px;line-height:1.7}
.mucluc{background:#F5F7FA;border:1px solid #DDD;padding:10px 14px;font-size:13px;
        color:#333;margin-bottom:18px}
hr{border:none;border-top:1px solid #CCC;margin:24px 0}
table{border-collapse:collapse;width:100%%;margin:10px 0;font-size:13px}
th,td{border:1px solid #CCC;padding:5px 8px;text-align:left}
th{background:#ECEFF1;font-weight:700}
tr:nth-child(even) td{background:#FAFAFA}
tr.hang-chon td{background:#FFF0B3}
tr.hang-moc td{background:#EEEEEE;color:#555;font-style:italic}
img{max-width:100%%;border:1px solid #DDD}
.khung-cuon-bang{overflow-x:auto;max-width:100%%}
.khung-cuon-bang table{width:auto;min-width:100%%}
.khung-cuon-bang th,.khung-cuon-bang td{white-space:nowrap}
code{background:#ECEFF1;padding:1px 4px;font-size:12px}
.khung-cuon-bang td.o-tk,.khung-cuon-bang th.o-tk{background:#EEEEEE;color:#555;font-style:italic}
.khung-cuon-bang td.o-trong{background:#EEEEEE;color:#999}
.khuyen{background:#E8F2FD;border-left:5px solid #1565C0;padding:14px 18px;margin:16px 0}
.khuyen-tieu{font-size:13px;color:#1565C0;font-weight:700;text-transform:uppercase;
             letter-spacing:.4px}
.khuyen-ten{font-size:22px;font-weight:900;margin:4px 0}
.khuyen-so{font-size:14px;color:#222}
.khuyen-ghi{font-size:12.5px;color:#555;margin-top:8px}
.canh-bao{background:#FFF6E5;border-left:5px solid #E8830C;padding:12px 16px;margin:14px 0}
.canh-bao-do{background:#FDECEA;border-left:5px solid #C62828;padding:12px 16px;margin:14px 0;color:#7F1D1D}
.dung{background:#E8F5E9;border-left:5px solid #2E7D32;padding:10px 16px;margin:12px 0}
.chu-giai{background:#F5F7FA;border-left:4px solid #90A4AE;padding:9px 14px;
          font-size:12.5px;color:#444;margin:10px 0}
.the-luoi{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}
.the{border:1px solid #DDD;padding:10px 14px;min-width:170px;background:#FAFAFA}
.the-so{font-size:20px;font-weight:800;color:#1565C0}
.the-nhan{font-size:12.5px;font-weight:600}
.the-phu{font-size:11.5px;color:#777}
</style>
</head>
<body>
<h1>%(ten_hien)s, so sánh %(n_ung)s mô hình ứng viên</h1>
<div class="mucluc"><b>Mục lục.</b> %(muc_luc)s<br>
<b>Báo cáo liên quan.</b> <a href="../report_pipeline/%(f_qt)s">Quy trình huấn luyện</a> · <a href="../report_database/%(f_db)s">Cơ sở dữ liệu</a> · <a href="../report_shap/%(f_shap)s">Diễn giải SHAP</a></div>
<div class="meta">
%(n_ung)s trên %(n_khai)s ứng viên còn hiệu lực: %(n_don)s mô hình đơn (3 thuật toán CatBoost · XGBoost · Rừng ngẫu nhiên × 6 biểu
diễn phân tử) · %(n_ens)s mô hình ghép (ensemble) · %(n_khoi)s mô hình chỉ dùng khối hỗ trợ, thêm %(n_moc)s mô hình mốc để so, không phải ứng viên<br>
Chỉ số: R² trung bình trên các hạt giống giữ lại, tối đa %(n_hat_giong_max)s &nbsp;·&nbsp; Đơn vị mục tiêu: %(don_vi)s &nbsp;·&nbsp;
đánh giá đủ %(n_du)s phép chia khai báo: %(n_phep_chia)s ổn định, %(n_tk)s chỉ tham khảo, %(n_trong)s trống<br>
Dữ liệu: <code>%(file_du_lieu)s</code>, %(n_dong)s điểm &nbsp;·&nbsp; băm dữ liệu <code>%(bam)s</code> &nbsp;·&nbsp;
phiên bản mã <code>%(phien_ban_ma)s</code> &nbsp;·&nbsp; vân tay so cả mã, dữ liệu, khai báo nhánh và bộ siêu tham số hiện hành
</div>

<div class="chu-giai"><b>Tổ hợp chất</b> (trong báo cáo gọi gọn là <b>hệ</b>) là các chất đi với nhau, không phân biệt thứ tự vai trò và tỉ lệ, thường có nhiều điểm vì
được đo ở nhiều điều kiện khác nhau (cùng khoá hệ với báo cáo cơ sở dữ liệu và báo cáo quy trình huấn luyện).
<b>Hạt giống</b> quyết định chất nào bị giữ ra (giữ chất, giữ ion) hoặc điểm nào vào tập kiểm tra (chia ngẫu nhiên), và phần
ngẫu nhiên khi huấn luyện. Với
phép phân tầng, tập chất cố định và hạt giống chỉ đổi phần huấn luyện. Chạy nhiều hạt giống để đo mô hình ổn định hay chỉ may rủi. <b>Morgan</b> mã hoá cấu trúc phân tử thành chuỗi bit theo nhóm nguyên tử
lân cận. <b>RDKit</b> là bộ đại lượng lý hoá tính sẵn cho toàn phân tử. <b>PEOE</b> là khối đặc trưng mô tả phân bố điện tích trên
bề mặt phân tử. <b>Khối hỗ trợ</b> là các đặc trưng có mặt trong mọi cách biểu diễn của lưới (đặc trưng cấp hỗn hợp gồm cả phần mol
và điều kiện đo, vân tay đối ion và kích thước cấu tử, vân tay lập thể, đặc trưng riêng từng tính chất), không có mô tả phân tử
chính. Ba mô hình chỉ dùng khối hỗ trợ là ứng viên như mọi mô hình khác. <b>Mô hình ghép</b> lấy
trung bình cộng dự đoán của các mô hình đơn, không huấn luyện thêm: <b>E1</b> ghép 3 thuật toán trên cùng một biểu diễn (6 mô
hình), <b>E2</b> ghép cả 18 mô hình đơn. <b>Mô hình mốc</b> chỉ dùng thành phần và điều kiện đo, để đo phần đóng góp của
thông tin hoá học.</div>

<h2 id="m%(M_dl)s">%(M_dl)s. Dữ liệu</h2>
<div class="the-luoi">%(khoi_the)s</div>
<table>
<tr><th>Tệp dữ liệu</th><td><code>%(file_du_lieu)s</code></td></tr>
<tr><th>Băm dữ liệu</th><td><code>%(bam)s</code></td></tr>
<tr><th>Mục tiêu</th><td>%(muc_tieu)s</td></tr>
<tr><th>Số chiều đặc trưng</th><td>%(so_chieu)s. %(cau_so_chieu)s</td></tr>
<tr><th>Hạt giống</th><td>%(hat_giong)s</td></tr>
<tr><th>Thư viện</th><td>%(thu_vien)s</td></tr>
<tr><th>Phép chia ổn định</th><td>%(n_phep_chia)s, gồm %(n_thuc_dung)s phép giữ riêng chất theo vai, %(n_mo_rong)s phép giữ ít nhất một cấu tử chưa gặp, %(n_tani)s phép phân tầng theo độ tương đồng Tanimoto, %(n_ion)s phép giữ ion (tham chiếu) và 1 phép chia ngẫu nhiên</td></tr>
<tr><th>Phép chia không ổn định</th><td>%(ds_khong_on_dinh)s. Không vào chỉ số nào, vẫn hiện ở mục %(M_nh)s, mục %(M_bs)s và Phụ lục E.</td></tr>
</table>
%(loai)s

<hr>
<div class="chu-giai"><b>Phép chia không ổn định nghĩa là gì.</b> Cả %(n_du)s phép chia khai báo đều được chạy và đều có mặt
trong báo cáo. Một phép chia chỉ vào chỉ số khi đủ số hạt giống có tập kiểm tra đủ điểm và đủ hệ để chấm. Không đạt ngưỡng đó thì có hai
trường hợp: <b>chỉ tham khảo</b> (một vài hạt giống vẫn đủ điểm và đủ hệ nên vẫn huấn luyện và ghi R², in trong <b>ngoặc</b> ở bảng số và in
nghiêng ở bản đồ nhiệt, nền xám) và <b>trống</b> (không hạt giống nào đủ điểm và đủ hệ, không có số). Phép chia không ổn định thuộc các phép giữ riêng chất theo vai:
<code>%(bo_loai)s</code>. Vì vậy mẫu số của R² trung bình là <b>%(n_thuc_dung)s</b> phép chia, không phải toàn bộ các phép
chia <code>giu_hba_*</code>, <code>giu_hbd_*</code>, <code>giu_ca_hai_*</code> khai báo. Số tham khảo dựa trên ít hạt giống và tập kiểm tra chỉ có vài hệ,
nên <b>không</b> dùng để so mô hình.</div>

<h2 id="m%(M_xh)s">%(M_xh)s. Xếp hạng và khuyến nghị mô hình</h2>
%(khuyen)s
%(khoi_luat)s
<h3>Bảng xếp hạng và thứ hạng theo từng tiêu chí</h3>
%(canh_bao)s
<p>%(cau_dau)s</p>
<div class="khung-cuon-bang"><table>
<tr><th>Hạng</th><th>Mô hình</th><th>Tên trong mã</th><th>Loại</th><th>R² trung bình ↓ (số phép)</th>
<th>Trung vị (hạng)</th><th>Trọng số theo cỡ tập kiểm tra (hạng)</th><th>R² nhỏ nhất (hạng)</th>
<th>Phép chia của R² nhỏ nhất</th><th>Tanimoto khó</th></tr>
%(hang_xh)s
</table></div>
<div class="chu-giai">
<b>R² trung bình</b> = trung bình R² trên các phép chia <code>giu_hba_*</code>, <code>giu_hbd_*</code> và
<code>giu_ca_hai_*</code> còn ổn định (số trong ngoặc là số phép chia góp vào). Đây là chỉ số duy nhất luật chọn dùng để chọn mô hình.
Có %(n_mo_rong)s phép giữ ít nhất một cấu tử chưa gặp (<code>giu_mot_trong_hai_*</code>) <b>không</b> góp vào chỉ số này, dù vẫn có mặt ở bản
đồ nhiệt mục %(M_nh)s, đường cong mục %(M_dc)s và so sánh PEOE mục %(M_pe)s. <b>Trung vị</b> = giá trị nằm giữa của các R² trên các phép giữ riêng chất theo vai.
<b>Trọng số theo cỡ tập kiểm tra</b> = trung bình R² trên các phép giữ riêng chất theo vai có trọng số là số điểm kiểm tra trung bình của từng phép.
<b>R² nhỏ nhất</b> = trường hợp xấu nhất trong các phép giữ riêng chất theo vai và các phép phân tầng (%(n_tong_quat)s phép chia).
<b>Tanimoto khó</b> = trung bình trên các phép phân tầng mức khó, gồm các chất khác biệt nhất với dữ liệu huấn luyện.
Hạng tính trên %(n_ung)s ứng viên. Hàng nền xám cuối bảng là mô hình mốc, không xếp hạng. Hàng nền vàng là mô hình được chọn.
</div>
<img src="data:image/png;base64,%(anh_cot)s" alt="Bốn chỉ số xếp hạng">
<div class="chu-giai">Tên mô hình trên hình tô màu theo loại: tím = khối hỗ trợ, đen = mô hình đơn, nâu = E1, hồng sẫm = E2.
Số của hình nằm đủ ở bảng ngay trên.</div>

<hr>
%(khoi_am)s
%(khoi_ho)s
%(khoi_ion)s
%(khoi_hat_giong)s

<hr>
%(khoi_dt)s

<hr>
<h2 id="m%(M_nh)s">%(M_nh)s. Bản đồ nhiệt R² theo phép chia</h2>
<p>Ô càng sáng thì R² càng cao. Thang màu đi từ xanh thẫm ở R² bằng 0 tới vàng ở R² bằng 1 và độ sáng tăng đều theo R², nên bản in
đen trắng vẫn giữ đúng thứ tự. Mỗi ô ghi giá trị R² vì so độ sáng bằng mắt kém chính xác hơn đọc số. Hàng là %(n_ung)s ứng viên, xếp theo
đúng thứ tự bảng mục %(M_xh)s. Tên tô màu theo loại như hình mục %(M_xh)s, ★ là mô hình được chọn. Hình có đủ %(n_du)s phép chia
khai báo, cột xếp thành nhóm theo kiểu phép chia với tên nhóm ghi phía trên, giữa hai nhóm có khoảng trắng, nên thứ tự cột khác bảng
mục %(M_bs)s. Cột đánh dấu <b>*</b> là phép chia không ổn định: ô nền xám gạch chéo từ trái xuống phải, số in nghiêng là <b>chỉ tham khảo</b>%(cau_o_trong)s.
Các ô này không tô theo thang để không bị đọc ngang hàng với ô ổn định. Ô ổn định có R² âm, tức
dự đoán kém hơn lấy trung bình, cũng để nền xám nhưng gạch chéo theo chiều ngược lại và số in đứng, nhờ vậy thang màu không phải kéo xuống
dưới 0 và R² âm không bị cắt. Số có độ lớn từ 1 trở lên làm tròn một chữ số thập phân.</p>
%(khoi_thang_mau)s
<img src="data:image/png;base64,%(anh_nhiet)s" alt="Bản đồ nhiệt R²">

<hr>
%(khoi_tq)s
<hr>
%(khoi_tn)s

<hr>
<h2 id="m%(M_pe)s">%(M_pe)s. Tác động PEOE</h2>
<p>So từng cặp mô hình đơn cùng thuật toán cùng nền, chỉ khác ở chỗ bật hay tắt PEOE, trên %(n_phep_chia)s phép chia ổn định.
%(dem_peoe)s có ΔR² trung bình dương.%(cau_peoe_do_lon)s</p>
<div class="khung-cuon-bang"><table><tr><th>Thuật toán và nền</th><th>Số phép chia PEOE tốt hơn</th>
<th>Tệ hơn</th><th>Trong ngưỡng 0,005</th><th>ΔR² trung bình</th></tr>
%(hang_peoe)s</table></div>
<div class="chu-giai">Các số ΔR² ở đây là trung bình đơn giản theo phép chia. Kết luận về PEOE dựa trên <b>số cặp</b> cho kết quả
nhất quán, không dựa trên một cặp lẻ. <b>Ba cột đếm loại trừ nhau</b> và cộng lại đúng %(n_phep_chia)s. Phép chia có chênh lệch tuyệt đối
không quá 0,005 xếp vào cột thứ ba, không tính là tốt hơn cũng không tính là tệ hơn.</div>

<hr>
%(khoi_cham)s

<hr>
<h2 id="m%(M_bs)s">%(M_bs)s. Bảng số liệu đầy đủ</h2>
<p>Bảng gồm %(n_ung)s ứng viên và %(n_moc)s mô hình mốc (cuối bảng), đủ %(n_du)s phép chia khai báo. Số trong ngoặc, nền xám, là
<b>chỉ tham khảo</b>. Chữ “trống” là phép chia không hạt giống nào có tập kiểm tra đủ điểm và đủ hệ. Rê chuột lên ô để xem lý do.</p>
%(bang_r2)s
%(bang_rmse)s
%(bang_mae)s

<hr>
%(khoi_nhom)s
<hr>
<h2 id="mpl">Phụ lục thống kê, %(ten_hien)s</h2>
<div class="mucluc"><b>Phụ lục.</b>
<a href="#pla">A. R² trung bình kèm số phép chia góp vào</a> ·
<a href="#plb">B. Ứng viên dẫn đầu có tốt hơn hẳn không</a> ·
<a href="#plc">C. Khối PEOE có giúp ích không</a> ·
<a href="#pld">D. Các mẫu số phép chia</a> ·
<a href="#ple">E. Trạng thái và số hạt giống của từng phép chia</a></div>

<h3 id="pla">A. R² trung bình kèm số phép chia góp vào</h3>
<p style="font-size:12.5px;color:#555">Cột cuối là độ lệch chuẩn giữa các hạt giống của từng phép chia, tính theo <b>công thức
tổng thể</b> (chia cho n, không chia cho n−1), rồi lấy trung bình trên các phép giữ riêng chất theo vai.</p>
%(pl_a)s
<h3 id="plb">%(tieu_de_plb)s</h3>
%(pl_b)s
<h3 id="plc">C. Khối đặc trưng PEOE có giúp ích không</h3>
%(pl_c)s
<h3 id="pld">D. %(n_mau_so)s mẫu số phép chia, tránh nhầm lẫn</h3>
%(pl_d)s
%(pl_d_ten)s
<h3 id="ple">E. Trạng thái và số hạt giống của từng phép chia</h3>
%(bang_hg)s
<div class="mucluc"><b>Mục lục.</b> %(muc_luc)s</div>
</body>
</html>"""


if __name__ == "__main__":
    sys.exit(main())
