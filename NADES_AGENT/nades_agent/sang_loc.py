# -*- coding: utf-8 -*-
"""Công cụ Sàng lọc - tìm cặp HBA × HBD tốt nhất cho MỘT hướng ứng dụng. Là MÃ, không gọi LLM (06/10/2026).

Thẻ thiết kế: CAC_TAC_TU_NADES_AGENT.md mục [3] và "Không gian ứng viên". Các bước:
  ⓪ kho cấu tử: chất 4 nhánh (trừ nước, chất lỏng ion, chất không đạt NP-like) ∪ VietHerb v3; khoá `ho_duong.khoa_chat`
     (InChIKey đầy đủ cho họ đường, 14 ký tự cho chất khác - đúng quy ước của dữ liệu).
     Vai: HBA = chất từng đóng vai 1 trong dữ liệu + chất VietHerb mang điện; HBD = chất trung tính có ít nhất một nhóm cho
     liên kết hydro (RDKit NumHDonors ≥ 1), không nhận ion đứng một mình. Bảng chính (`dung_cap`) chỉ ghép HBA MANG ĐIỆN với HBD
     (11/10/2026, quyết định của đề tài, soát lượt 7); cặp hai chất trung tính chỉ sàng lọc ở ⑦.
     12/10/2026 chiều (v1.3, quyết định của đề tài): chất TRUNG TÍNH có nhiệt độ sôi thực nghiệm ở 1 atm dưới
     NGUONG_SOI_C 150 °C (`them_t_soi`, cột `de_bay_hoi`; bảng F_T_SOI ghép PubChem với Wikidata, chất không có số
     thì giữ) không làm chất cho ở bảng chính, không vào DES loại V (⑦), không làm chất ghép hay chất cố định ở chế độ quanh một chất
     (lỗi `bay_hoi`); kho vẫn giữ chất đó; thiếu bảng thì lượt dừng (`can_bang_t_soi`).
     13/10/2026 (v1.6, quyết định của đề tài): chất có phân loại HÀI HOÀ CLP Annex VI gây ung thư, đột biến hoặc độc tính sinh sản
     loại 1A, 1B (H350, H350i, H340, H360 mọi hậu tố) cũng không được ghép ở cả hai vai bảng chính, DES loại V và chế độ quanh một
     chất (lỗi `doc_tinh`), bảng `F_GHS` (`them_cmr`, cột `cmr_1ab`, `ma_cmr`; thiếu bảng thì lượt dừng, `can_bang_ghs`).
     Thứ tự cấu tử mô hình thấy do `dung_hang.dung_bang` đặt (12/10/2026 LỖI ĐÃ SỬA: cặp chưa gặp có đúng một chất mang điện theo
     chiều đa số của dữ liệu học nhánh, η, σ, CO₂ muối trước, Tₑ muối sau; trước đó theo thứ tự chữ cái mã định danh, khoảng 55 %
     cặp bị đảo; mọi lượt trước v1.3 dính lỗi, không trích).
  ① Tₑ THÔ trên 11 tỉ lệ (gồm 1:1, 1:2, 1:3, 1:4): bỏ cặp có T hoá lỏng thấp nhất cao hơn T dùng quá NGUONG_THO_K.
  ② Tₑ TINH cho MỌI cặp còn lại (11/10/2026; trước đó chỉ 500 cặp đầu bảng), ĐÚNG cách của công cụ Tính chất (`tinh_chat._nhanh_te`): quét x 0,05→0,95 bước 0,01 + làm trơn
     (`suy_eutectic`), cộng các tỉ lệ nguyên a/(a+b), a, b ≤ 6, lấy cực tiểu nhỏ hơn. Trạng thái ở T dùng tính bằng đúng hàm của Tính chất,
     nhưng CHỈ tỉ lệ "lỏng" (T dùng ≥ T hoá lỏng) đi tiếp; "gần ranh giới" bị bỏ - chặt hơn công cụ Tính chất.
  ⓪' 08/10/2026 (đã duyệt): cặp có chất thiếu Tm KHÔNG dự đoán, KHÔNG xếp hạng (Tₑ ngoài miền: thí nghiệm che Tm cho R² âm),
     chỉ liệt kê ở THIEU_TM.csv (`tach_thieu_tm`). Loại V vốn đã chỉ ghép chất có Tm.
  ③ η ở T dùng cho các tỉ lệ ứng viên (1:1, 1:2, 1:3, 1:4, tỉ lệ cộng tinh) mà hệ LỎNG → giữ tỉ lệ có η ≤ ngưỡng. 11/10/2026 (soát
     lượt 8): cặp có cực tiểu đường hoá lỏng ở BIÊN lưới (`eu_o_bien`, không phải điểm cộng tinh, cùng luật tiêu chí Tₑ của chế độ
     quanh một chất) KHÔNG thêm tỉ lệ đó làm ứng viên; vẫn xét 1:1…1:4 và vẫn ghi T_eu_K, eu_o_bien vào mảnh, nhưng bảng xuất ra và
     kết quả trả để trống T_eu_K, x1_eu của cặp đó (`_bo_te_o_bien`: cực tiểu ở biên không phải điểm cộng tinh nên không báo T_eu_K).
  ④ σ (hướng điện ly) hoặc độ tan CO₂ (hướng hấp thụ, chuyển hoá và lưu trữ CO₂; chỉ hệ hai cấu tử khô): xếp hạng ở P_MAC_DINH
     5 bar, ghi kèm P_DOI_CHIEU 1 bar để đối chiếu và tính độ bền thứ hạng (tác giả 08/10/2026).
  ⑤ miền áp dụng từng nhánh (đúng luật `mien_ap_dung.kiem`, tính trước theo cấu tử; từ 12/10/2026 η, σ, CO₂ xét thêm phần mol chất
     nhận theo đúng thứ tự mô hình thấy, `Mien.kiem(x1, x1_dao)`, DES loại V cả hai thứ tự; từ 12/10/2026 tối (v1.5) σ của cặp hai
     chất trung tính không có cặp acid với base là ngoài miền, `mien_ap_dung.khong_tao_ion`, nên DES loại V hướng điện ly chỉ còn cặp
     acid với base) → xếp hạng Pareto (η thấp, mục tiêu cao)
  12/10/2026 chiều (v1.4): điểm thấp nhất của đường hoá lỏng chỉ coi là điểm cộng tinh trong 1:6 đến 6:1
     (`cuc_tieu_khong_la_cong_tinh`, X_CONG_TINH_MIN, X_CONG_TINH_MAX); ngoài khoảng đó xử lý như cực tiểu ở biên (không thêm tỉ lệ).
     RIÊNG cho ứng viên không ngoài miền, trên TỪNG (cặp, tỉ lệ), mỗi cặp giữ tỉ lệ có hạng tốt nhất (`_xep_cap`, đã duyệt
     07/10/2026); ngoài miền để bảng riêng, không xếp chung.
  ⑥ top N: kiểm quy luật vật lý (vượt Tm cấu tử, sai chiều theo T và P → loại; đường lỏng hạ quá giới hạn tập hợp → CHỈ gắn cờ
     `co_vat_ly`, LOI_CHI_GAN_CO, tác giả 08/10/2026); 19/10/2026 (tác giả chọn (a), LUAT_XEP_HANG, `xep_loai_vat_ly`): cặp vi phạm bị bỏ
     CẢ CẶP rồi xếp Pareto lại, lặp tới khi danh sách đề xuất không còn cặp vi phạm mới (trước đó cặp vi phạm vẫn trội, đẩy cặp hợp lệ
     xuống hạng sau) + họ hoá học chất nhận, chất cho (`chem_family`) + danh sách THEO HỌ (mỗi tổ hợp
     họ giữ ứng viên hạng tốt nhất đã qua kiểm vật lý, TOP_THEO_HO) + giải thích SHAP từng ứng viên đầu bảng cho Tₑ, η và mục tiêu
     (`giai_thich.py`, GIAI_THICH_SHAP; tác giả 08/10/2026, đề cương Câu hỏi 3) + cột thực tế (số loài cây VN, họ, đã gặp khi học, cặp đã có số đo).

  ⑦ DES loại V (`chay_loai_v`, đã duyệt 06/10): trung tính × trung tính có Tm (từ 12/10/2026 khuya, v1.5, mỗi chất phải có ít nhất
     một vị trí liên kết hydro, `_so_vi_tri_lk_h`: bỏ ankan, alkylbenzen, terpen hydrocarbon), lọc điểm cộng tinh dung dịch LÝ TƯỞNG, chạy CẢ HAI thứ tự
     vai (lỏng khi cả hai lỏng; η, mục tiêu trung bình hai thứ tự; cờ khi hai thứ tự lệch nhiều), xếp hạng riêng (tệp LOAI_V_*).

Án lệ phải tuân: mỗi mảnh kết quả mang VÂN TAY (mô hình + băm tệp mô hình + miền áp dụng + kho + tham số + mã); chạy lại chỉ dùng
mảnh cùng vân tay (lỗi flow cũ `if part.exists()` dùng lại dự đoán của winner cũ). Không gọi LLM trong vòng quét.
11/10/2026 (soát lượt 8): số cặp mỗi mảnh (`manh`) nằm trong vân tay (trước đó đổi `--manh` rồi chạy lại cùng tham số thì đọc mảnh cũ
theo chỉ số đầu mảnh, mất hoặc trùng cặp mà không báo); mỗi mảnh ghi kèm tệp đếm `dem_<chỉ số>.json` (số cặp qua lọc thô, số cặp có ít
nhất một tỉ lệ ứng viên lỏng ở T dùng), TOM_TAT có `so_cap_qua_loc_tho`, `so_cap_long_o_T_dung`.
12/10/2026 (v1.3): vân tay thêm băm bảng nhiệt độ sôi và mã `mien_ap_dung.py`, `dung_hang.py`; `_doc_manh` đọc round_trip. Lượt đầy
đủ chạy bằng NADES_AGENT/chay_sang_loc_day_du.py; sửa TỆP NÀY (kể cả docstring) khi lượt đang chạy làm đổi băm mã, bước xếp hạng lại
và `so_sanh_nhiet_do` không còn khớp vân tay.
Gói mô hình TẠM → mọi dòng mang cờ `mo_hinh_tam`, số KHÔNG được đưa vào luận văn, slide (η dùng gói tạm tới 12/10/2026; từ đó
cả bốn tính chất dùng mô hình được chọn, cơ chế giữ).
"""
from __future__ import annotations

import hashlib
import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nades_agent import GOC_DES, THU_MUC_AGENT
from nades_agent import bien_tm_du_doan as BT
from nades_agent import dinh_danh as DD
from nades_agent import dung_hang as DH
from nades_agent import goi_mo_hinh as GM
from nades_agent import kiem_vat_ly as VL
from nades_agent import mien_ap_dung as MA
from nades_agent import phan_loai as PL

PHIEN_BAN = ("sang_loc v1.12 (20/12/2026 chiều: luật 9 tầng 2 chặn khung dược chất hướng thần và tiền chất (KHUNG_HUONG_THAN_TANG2); kho ba tầng mở rộng tầng 1 theo bài báo IECR Mục 2.7 – thêm tiền chất DES của "
             "DESignSolvents, Faraji 2026, Peng DES-Agent đã qua luật kho tầng 2 (TANG1_MO_RONG.csv); kho vietherb không đổi; "
             "v1.11 20/12/2026: tầng 2 lọc thêm nhóm chức không bền hay phản ứng, amin thơm bậc một và hai, 15 chất bị kiểm soát theo khoá InChIKey14 – enamin, imin N–H, vòng azo no, ynal, "
             "cyanohydrin, N–halogen, peroxide mạch hở, nitroso, azide, diazo, acyl halide, anhydride, ketene, carbodiimide, isocyanate, "
             "aziridine, isothiocyanate kèm nhóm ái nhân, sulfonyl/P/S-halide, isocyanide, diazoni, este nitrat, nitramine, oxaziridine, "
             "dioxirane, acid thiocarboxylic, acyl cyanide, acid sulfenic, phosphine P–H, acid carbamic, monoeste carbonic, gem-diol và "
             "hemiacetal mạch hở, quinone methide, thioceton, α-halogen ceton, bromide/iodide alkyl, α và β-halogen amin, hydroxylamine, "
             "nhận Michael đầu mạch, từ hai nhóm nitro – và viết thường tên in hoa; kho vietherb không đổi; "
             "v1.10 19/12/2026: kho ba tầng lọc chất không bền của tầng 2 – gốc tự do, carben, enol, dưới 5 nguyên tử nặng, "
             "nguyên tố lạ, hỗn hợp không phải muối – và làm sạch tên; kho vietherb không đổi; "
             "v1.9 17/12/2026: biến NADES_KHO, kho ba tầng cho web, cặp một phía tầng 1, cột tầng; kho vietherb giữ nguyên luật v1.8; "
             "v1.8 16/12/2026: chất thiếu Tₘ thực nghiệm dùng Tₘ dự đoán của kho toàn cầu, mỗi cặp mang loại Tₘ và biên lỏng "
             "riêng, ba luật loại dựa vào Tₘ nới thêm đúng biên đó; v1.7 13/10/2026 chiều: DES loại V bỏ thành phần có nhiệt độ hoá lỏng dự đoán thấp hơn đường lỏng dung dịch lý "
             "tưởng tại đúng tỉ lệ quá 50 K, HAN_CHE G15; v1.6 13/10/2026: chất CMR hài hoà loại 1A, 1B không được ghép cặp; v1.5 12/10/2026 khuya: σ của hỗn hợp khô không tạo ion ngoài miền, σ dự đoán và cận dưới khoảng 90 % cắt tại 0, "
             "DES loại V chỉ ghép chất có vị trí liên kết hydro; "
             "v1.4 chiều: tỉ lệ cộng tinh dự đoán chỉ nhận trong 1:6 đến 6:1; v1.3 cùng ngày: bỏ chất trung tính "
             "sôi dưới 150 °C khỏi kho ghép cặp, miền áp dụng η, σ, CO₂ kiểm phần mol chất nhận, thứ tự cấu tử cặp chưa gặp theo chiều đa "
             "số của dữ liệu học; v1.2 11/10: bảng chính chỉ chất nhận mang điện, số cặp mỗi mảnh vào vân tay, tệp đếm mỗi mảnh, bỏ tỉ lệ "
             "cộng tinh ở biên lưới)")
# 12/10/2026 chiều (đã chọn): điểm thấp nhất của đường hoá lỏng dự đoán chỉ coi là
# ĐIỂM CỘNG TINH khi nằm trong 1:6 đến 6:1 (phần mol chất ở vai 1 từ 1/7 đến 6/7). Ngoài khoảng đó (lượt v1.3: 41 % dòng tỉ lệ cộng tinh
# của điện ly, 25/50 ứng viên đầu, phần lớn 1:13 đến 1:16 sát mép lưới 0,05) là đường hoá lỏng giảm dần về phía chất tinh khiết vốn đã
# lỏng, tức muối hoà vào chất lỏng, không phải điểm cộng tinh; dữ liệu Tₑ thực nghiệm có điểm thấp nhất trong 1:6 đến 6:1 ở 91 % (93 trên
# 102) hệ muối với chất trung tính (trung vị phần mol muối 0,40). Xử lý như cực tiểu ở biên lưới (eu_o_bien): không thêm làm tỉ lệ ứng
# viên, không báo T_eu_K, cặp chỉ xét ở 1:1 đến 1:4.
X_CONG_TINH_MIN, X_CONG_TINH_MAX = 1.0 / 7.0, 6.0 / 7.0


def cuc_tieu_khong_la_cong_tinh(cuc_tieu_o_bien: bool, x_eu: float, tai_ti_le_nguyen: bool) -> bool:
    """True khi điểm thấp nhất không được coi là điểm cộng tinh: ở biên lưới quét, hoặc ngoài 1:6 đến 6:1 (12/10/2026)."""
    if tai_ti_le_nguyen:
        return False                    # tỉ lệ nguyên a:b với a, b từ 1 đến 6 luôn nằm trong khoảng
    return bool(cuc_tieu_o_bien) or not (X_CONG_TINH_MIN - 1e-9 <= float(x_eu) <= X_CONG_TINH_MAX + 1e-9)
# 12/10/2026 (quyết định của đề tài): chất TRUNG TÍNH có nhiệt độ sôi thực nghiệm ở 1 atm dưới 150 °C (methanol, ethanol,
# methanethiol, acid formic, acid acetic…) không làm chất ghép ở bảng chính, DES loại V và chế độ quanh một chất: dung môi dễ bay hơi,
# không phải DES theo nghĩa thông thường (lượt 12/10 12:38 trước luật này: 21/50 ứng viên điện ly đầu bảng là các chất như vậy).
# Bảng `T_SOI_UNG_VIEN.csv` do `src/training_v2/ghep_t_soi_ung_vien.py` ghép (PubChem chính, Wikidata bổ sung, cột `nguon_t_soi`, soát
# tay có lý do trong cột `soat_tay`). Chất không có số trong bảng được GIỮ (phần lớn là hợp chất thiên nhiên lớn, không bay hơi; danh sách chất nhỏ thiếu số khai ở hồ sơ soát lượt 10).
F_T_SOI = GOC_DES / "data" / "processed" / "screening_library" / "T_SOI_UNG_VIEN.csv"
# 17/12/2026 (v1.9, kho ba tầng cho web DES-Agent, results/kho_toan_cau_web_1712/THIET_KE.md): biến NADES_KHO chọn kho. `vietherb` (mặc
# định, luận văn) giữ đúng kho và luật v1.8. `ba_tang` thêm chất của kho toàn cầu v2 (tầng 2) vào kho của lượt; ba tầng: 1 = chất của dữ
# liệu bốn nhánh (tiền chất DES thương mại), 2 = COCONUT, ChEBI, LOTUS, PubChem, 3 = VietHerb. Chỉ cặp có ÍT NHẤT MỘT chất tầng 1, hoặc cả
# hai chất VietHerb, vào lượt (quyết định của đề tài, SO_GHI.md). Chất toàn cầu mới đọc T sôi từ F_T_SOI_V2, CMR và
# H334/H317 từ F_GHS_HL (bảng GHS tải hàng loạt của PubChem; chất vắng bảng là chưa có phân loại hài hoà, không phải chưa tra).
F_KHO_V2 = GOC_DES / "data" / "processed" / "screening_library" / "kho_toan_cau_v2.csv"
F_T_SOI_V2 = GOC_DES / "data" / "processed" / "screening_library" / "TSOI_KHO_TOAN_CAU_V2.csv"
F_GHS_HL = GOC_DES / "data" / "processed" / "screening_library" / "GHS_HANG_LOAT.csv"
F_DAC_TRUNG_V2 = GOC_DES / "data" / "processed" / "screening_library" / "KHO_TOAN_CAU_V2_DAC_TRUNG.csv.gz"
# 20/12/2026 (v1.12, quyết định của đề tài, results/mo_rong_tang1_2012/THIET_KE.md): tầng 1 của kho ba tầng = chất của dữ liệu
# học + tiền chất DES đã công bố (DESignSolvents, Faraji 2026, Peng DES-Agent) đã qua luật kho tầng 2, dựng bằng
# src/training_v2/dung_tang1_mo_rong.py. Chất đã ở tầng 2, 3 thì nâng lên tầng 1; chất chưa có thì thêm (Tₘ, T sôi, GHS ở chính tệp,
# Tₘ dự đoán ở goi_mo_hinh.F_TM_DU_DOAN_TANG1). DUNG_TANG1_MO_RONG = False chỉ dùng khi dựng tệp đó (kho đối chiếu trước khi mở rộng).
F_TANG1_MO_RONG = GOC_DES / "data" / "processed" / "screening_library" / "TANG1_MO_RONG.csv"
DUNG_TANG1_MO_RONG = True
TANG_DU_LIEU, TANG_TOAN_CAU, TANG_VIETHERB = 1, 2, 3
NGUONG_SOI_C = 150.0
T_TE = 298.15                                    # cột nhiệt độ của nhánh Tₑ là hằng 298,15 K (như tinh_chat.T_TE)
TI_LE_UNG_VIEN = [(1, 1), (1, 2), (1, 3), (1, 4)]  # HBA : HBD - mật độ dữ liệu cao nhất (CAC_TAC_TU, điều kiện mặc định)
X_THO = sorted({0.1, 0.2, 0.25, 1 / 3, 0.4, 0.5, 0.6, 2 / 3, 0.75, 0.8, 0.9})
NGUONG_THO_K = 20.0                              # bước ①: loại cặp có min T hoá lỏng thô > T dùng + 20 K (tự kiểm: xem tu_kiem)
X_LUOI = np.arange(0.05, 0.95 + 1e-9, 0.01)      # PHẢI trùng lưới của suy_eutectic(…, 0.05, 0.95, 0.01)
X_NGUYEN = sorted({a / (a + b) for a in range(1, 7) for b in range(1, 7)})
THU_MUC_KQ = GOC_DES / "results" / "sang_loc"
HUONG = {"dien_ly": ("cond", "Độ dẫn điện σ", "mS/cm"), "co2": ("co2", "Độ tan CO₂ (phần mol)", "phần mol")}
# 08/10/2026 (đã duyệt): nhiệt độ dùng mặc định theo hướng. CO₂: lượt CHÍNH 313,15 K (40 °C - nhiệt độ cột hấp thụ khí thải hay gặp, và
# là vùng dày nhất của dữ liệu CO₂: 308–318 K có 1.017 dòng, 49 bài, so với 293–303 K 632 dòng, 26 bài), lượt PHỤ 298,15 K để so với các
# bài sàng lọc COSMO-RS ở 25 °C (`so_sanh_nhiet_do`). Điện ly: 298,15 K.
T_MAC_DINH = {"dien_ly": 298.15, "co2": 313.15}
T_PHU = {"co2": 298.15}
T_PHONG = 298.15                                 # cột "long_o_298K": hỗn hợp có còn lỏng khi để ở nhiệt độ phòng không
# 08/10/2026 (đã duyệt): xếp hạng CO₂ ở 5 bar (gần trung vị áp suất của dữ liệu, 5,21 bar), không ở 1 bar. Đo trên 600 cặp đủ Tm:
# xếp ở 1 bar thì 26/30 cặp đầu bảng có độ tan GIẢM khi P tăng 1 → 1,5 bar (mô hình đoán cao giả ở vùng thưa, 8,9 % điểm ≤ 1,2 bar),
# xếp ở 5 bar chỉ 1/30. Độ tan ở 1 bar vẫn ghi kèm (muc_tieu_doi_chieu) để so với bài báo, không dùng để xếp hạng.
# ⚠ 12/10/2026: hai số 26/30 và 1/30 đo trước khi sửa lỗi thứ tự cấu tử (dung_hang), KHÔNG trích; lý do chọn 5 bar (gần trung vị áp
#   suất dữ liệu, vùng 1 bar thưa) vẫn giữ.
P_MAC_DINH = {"co2": 5.0}
P_DOI_CHIEU = 1.0                                # bar
# 09/10/2026 (quyết định của đề tài): hệ số tương quan hạng Spearman dưới mức này coi là thứ hạng KHÁC nhau đáng kể giữa
# hai điều kiện (5 bar so với 1 bar, 40 °C so với 25 °C); 0,5 là ranh giới thường dùng giữa tương quan yếu và tương quan trung bình
# trở lên. Câu trả lời phải nói rõ khi chỉ số dưới ngưỡng (tro_ly luật 12).
NGUONG_SPEARMAN_THAP = 0.5
ETA_LUU = 500.0                                  # mPa·s - mảnh lưu mọi tỉ lệ lỏng có η ≤ 500 (kèm mục tiêu); ngưỡng η áp LÚC XẾP HẠNG,
                                                 # nên một lượt quét đủ cho mọi ngưỡng ≤ 500 (50, 100, 200…) mà không chạy lại


# ───────────────────────────── ⓪ kho cấu tử ─────────────────────────────
def _khoa(smiles: str) -> str:
    from src.training_v2.ho_duong import khoa_chat
    return khoa_chat(smiles)


def _co_dien(smiles: str) -> bool:
    """Muối (nhiều mảnh) hoặc có tâm dương THẬT (amoni bậc 4, ion lưỡng tính kiểu betaine).
    KHÔNG tính nhóm nitro, N-oxide (N⁺ nối thẳng O⁻): chúng trung hoà, không đóng vai muối HBA.
    12/10/2026: một nguồn luật duy nhất `dung_hang.mang_dien` (cũng quyết thứ tự cấu tử mô hình thấy)."""
    return DH.mang_dien(smiles)


def _ion_le(smiles: str) -> bool:
    """Ion ĐỨNG MỘT MÌNH (tổng điện tích ≠ 0), vd 'bromide', anion FAP, 'propylammonium' - dữ liệu η, σ tách ion của chất lỏng
    ion thành cấu tử riêng. Không thể là một cấu tử DES → không vào kho. Ion lưỡng tính (tổng 0) và muối đủ cặp vẫn giữ."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smiles))
    return m is not None and sum(at.GetFormalCharge() for at in m.GetAtoms()) != 0


def _so_cho_h(smiles: str) -> int:
    """Số nhóm cho liên kết hydro (RDKit Lipinski NumHDonors: OH, NH). HBD phải có ít nhất 1."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Lipinski
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smiles))
    return int(Lipinski.NumHDonors(m)) if m is not None else 0


def _so_vi_tri_lk_h(smiles: str) -> int:
    """Số vị trí liên kết hydro: nhóm cho + nhóm nhận (RDKit Lipinski NumHDonors + NumHAcceptors). 12/10/2026 khuya (v1.5): mỗi chất
    của cặp DES loại V phải có ít nhất 1. Ankan, alkylbenzen, terpen hydrocarbon (pinene, cymene) không có vị trí nào, không tạo liên
    kết hydro với chất kia nên không tạo DES (lượt v1.4: 28 chất như vậy chiếm 23 trên 50 ứng viên loại V đầu bảng CO₂, ví dụ
    monoethanolamine với nonadecane, chất phân cực với ankan thường không trộn lẫn)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Lipinski
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smiles))
    return int(Lipinski.NumHDonors(m)) + int(Lipinski.NumHAcceptors(m)) if m is not None else 0


def dung_kho() -> pd.DataFrame:
    """Một dòng mỗi chất: khoá, tên, SMILES, vai, nguồn, cờ đã gặp từng nhánh, có Tm, cột thực tế VietHerb."""
    from src.training_v2 import kiem_np_like as NP
    hang: Dict[str, dict] = {}
    for n in ("te", "co2", "visc", "cond"):
        d = DH.tham_chieu(n)
        for i in (1, 2, 3):
            cot = d[["id_vai_tro_%d" % i, "smiles%d" % i, "component%d_canonical" % i]].dropna(subset=["smiles%d" % i])
            for _, (k, s, t) in cot.drop_duplicates(subset=["smiles%d" % i]).iterrows():
                s = str(s)
                if not s.strip() or s == "O":
                    continue
                kh = _khoa(s)
                h = hang.setdefault(kh, {"khoa": kh, "smiles": s, "ten": str(t), "nguon_du_lieu": set(), "vai1": False,
                                         "nguon_vietherb": False})
                h["nguon_du_lieu"].add(n)
                if i == 1:
                    h["vai1"] = True
    vh = pd.read_csv(DD.KHO_VH)
    for _, r in vh.iterrows():
        s = str(r["canonical_smiles"])
        kh = _khoa(s)
        h = hang.setdefault(kh, {"khoa": kh, "smiles": s, "ten": str(r["compound_name"]), "nguon_du_lieu": set(),
                                 "vai1": False, "nguon_vietherb": False})
        h["nguon_vietherb"] = True
        cay = [c.strip() for c in str(r.get("vh_plants_latin_final") or "").split("|")
               if c.strip() and not c.strip().startswith("+") and c.strip().lower() != "nan"]
        h["so_loai_cay_vn"] = len(set(cay))
        h["cay_vn"] = " | ".join(sorted(set(cay))[:5])
        h["ho_thuc_vat"] = str(r.get("vh_families_final") or "")
    ra = []
    for h in hang.values():
        tt = DD.thong_tin_cau_truc(h["smiles"])
        if tt is None:
            continue
        soi = PL.soi_cau_tu(h["ten"], h["smiles"], tt["inchikey14"])
        if not soi["dat_np_like"] or NP.la_chat_long_ion(h["smiles"]) or _ion_le(h["smiles"]):
            continue                     # kim loại, bảng cấm, ion kiểu IL (η, σ chỉ-học), ion đứng một mình - không vào kho
        ra.append({"khoa": h["khoa"], "ten": h["ten"], "smiles": h["smiles"], "inchikey": tt["inchikey"],
                   "so_nhom_cho_h": _so_cho_h(h["smiles"]), "so_vi_tri_lk_h": _so_vi_tri_lk_h(h["smiles"]),
                   "inchikey14": tt["inchikey14"], "so_manh": tt["so_manh"], "mang_dien": _co_dien(h["smiles"]),
                   "vai_hba": bool(h["vai1"] or (h["nguon_vietherb"] and _co_dien(h["smiles"]))),
                   "nguon": "+".join(x for x, c in (("du_lieu", h["nguon_du_lieu"]), ("vietherb", h["nguon_vietherb"])) if c),
                   "nhanh_du_lieu": ",".join(sorted(h["nguon_du_lieu"])),
                   "so_loai_cay_vn": h.get("so_loai_cay_vn", 0), "cay_vn": h.get("cay_vn", ""),
                   "ho_thuc_vat": h.get("ho_thuc_vat", ""), "co_tm": MA._co_tm(tt["inchikey"], tt["inchikey14"]),
                   # 16/12/2026 (đã duyệt thiết kế Tₘ dự đoán): Tₘ công cụ dùng cho chất này là Tₘ dự đoán
                   "tm_du_doan": GM.nguon_tm_chat(tt["inchikey"], tt["inchikey14"]) == "du_doan",
                   # 17/12/2026 (v1.9): tầng của chất, 1 nếu có trong dữ liệu bốn nhánh, không thì 3 (VietHerb); tầng 2 chỉ ở kho ba_tang
                   "tang": TANG_DU_LIEU if h["nguon_du_lieu"] else TANG_VIETHERB})
    kho = pd.DataFrame(ra).sort_values("khoa").reset_index(drop=True)
    if GM.che_do_kho() == "ba_tang":
        kho = _them_kho_toan_cau(kho)
        if DUNG_TANG1_MO_RONG:
            kho = _mo_rong_tang1(kho)
    them_t_soi(kho)
    them_cmr(kho)                        # 13/10/2026: luật CMR hài hoà loại 1A/1B
    return kho


def _dac_trung_kho_v2() -> pd.DataFrame:
    """Cột tính bằng RDKit cho kho toàn cầu v2 (inchikey, khoa, mang_dien, ion_le, so_nhom_cho_h, so_vi_tri_lk_h), tính một lần và nhớ ở
    F_DAC_TRUNG_V2 theo (kích thước, thời điểm sửa) của F_KHO_V2: dựng lại kho ba tầng mỗi lượt không phải chạy RDKit trên 136 nghìn chất."""
    sig = "%d_%d" % (F_KHO_V2.stat().st_size, F_KHO_V2.stat().st_mtime_ns)
    f_sig = F_DAC_TRUNG_V2.parent / (F_DAC_TRUNG_V2.name + ".sig")
    if F_DAC_TRUNG_V2.exists() and f_sig.exists() and f_sig.read_text(encoding="utf-8") == sig:
        return pd.read_csv(F_DAC_TRUNG_V2)
    k = pd.read_csv(F_KHO_V2, usecols=["inchikey", "canonical_smiles"], low_memory=False)
    s = k["canonical_smiles"].astype(str).tolist()
    d = pd.DataFrame({"inchikey": k["inchikey"].astype(str), "khoa": [_khoa(x) for x in s], "mang_dien": [_co_dien(x) for x in s],
                      "ion_le": [_ion_le(x) for x in s], "so_nhom_cho_h": [_so_cho_h(x) for x in s],
                      "so_vi_tri_lk_h": [_so_vi_tri_lk_h(x) for x in s]})
    d.to_csv(F_DAC_TRUNG_V2, index=False)
    f_sig.write_text(sig, encoding="utf-8")
    return d


NGUYEN_TO_TANG2 = {"C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
SO_NGUYEN_TU_NANG_TOI_THIEU_TANG2 = 5
_ENOL_DON = "[OX2H1][CX3;!$(C[CX3]=[O,N,S]);!$(C[CX2]#N)]=[CX3;!$(C[CX3]=[O,N,S]);!$(C[CX2]#N)]"


# 20/12/2026 (v1.11, soát top 50 điện ly v1.10 và xem trước top CO₂): nhóm chức làm chất không bền hoặc phản ứng với cấu tử kia của
# hỗn hợp (OH, NH, COOH của HBD, HBA). Mỗi dòng: (SMARTS, lý do). Kho v2 đã bỏ epoxide, hydrazine từ trước; đây cùng lý lẽ.
NHOM_PHAN_UNG_TANG2 = [
    ("[NX3;!H0;!$(N[#6]=[O,S]);!$(N[#6]=N)]-[CX3;!a;!$(C=[O,N,S])]=[CX3;!a;!$(C[CX3]=[O,N,S]);!$(C[CX2]#N);!$(C[N+](=O)[O-])]",
     "enamin N–H không liên hợp (hỗ biến sang imin)"),
    ("[CX3;!$(C(=N)[#7,#8,#16])]=[NX2H1]", "imin N–H (thuỷ phân, hỗ biến)"),
    ("[OX2H1][CX4;!R][NX3;!$(N[#6]=O);!$(N[N+](=O)[O-])]", "hemiaminal mạch hở (tự tách)"),
    ("[CX4][N;R;!a]=[N;R;!a]", "vòng azo no (pyrazoline, triazoline: dễ mất N₂)"),
    ("[CX3H1](=O)[CX2]#[CX2]", "andehit nối ba (ynal, rất hoạt động)"),
    ("[OX2H1][CX4][CX2]#N", "cyanohydrin (phân huỷ ra HCN)"),
    ("[#7]-[F,Cl,Br,I]", "liên kết N–halogen (chất oxy hoá)"),
    ("[OX2H1][OX2]", "hydroperoxide, peracid"),
    ("[OX2;!R][OX2;!R]", "peroxide mạch hở"),
    ("[#6,#7][NX2]=[OX1]", "hợp chất nitroso"),
    ("N=[N+]=[N-]", "azide"),
    ("[#6]=[N+]=[N-]", "hợp chất diazo"),
    ("[CX3](=O)[Cl,Br,I]", "acyl halide"),
    ("[CX3](=O)[OX2][CX3]=O", "anhydride"),
    ("[CX3]=[CX2]=[OX1]", "ketene"),
    ("N=C=N", "carbodiimide"),
    ("N=C=O", "isocyanate"),
    ("[CX4;r3]1[CX4;r3][NX3;r3]1", "aziridine (tác nhân alkyl hoá, như epoxide đã bỏ)"),
    # 20/12/2026, đợt hai: quét toàn kho sau đợt một, các lớp còn sót
    ("[SX4,SX3](=[OX1])[F,Cl,Br,I]", "sulfonyl hay sulfinyl halide"),
    ("[#15]-[F,Cl,Br,I]", "liên kết P–halogen"),
    ("[#16]-[F,Cl,Br,I]", "liên kết S–halogen"),
    ("[CX1-]#[NX2+]", "isocyanide"),
    ("[NX1]#[NX2+]", "muối diazoni"),
    ("[OX2]-[N+](=O)[O-]", "este nitrat"),
    ("[#7]-[N+](=O)[O-]", "nitramine"),
    ("[CX4;r3]1[NX3;r3][OX2;r3]1", "oxaziridine"),
    ("[OX2;r3][OX2;r3]", "dioxirane"),
    ("[CX3](=O)[SX2H1]", "acid thiocarboxylic"),
    ("[CX3](=O)[CX2]#N", "acyl cyanide"),
    ("[SX2]-[OX2H1]", "acid sulfenic"),
    ("[#15;!H0]", "liên kết P–H"),
    # 20/12/2026, đợt ba: soát bằng mắt hoá học top 200 của hai hướng sau đợt hai
    ("[SX2H1][CX3]=[CX3]", "dạng thioenol"),
    ("[SX2H1][CX3;!$(C(=N)[NX3]);!$(C(=N)[OX2])]=[NX2]", "acid thioimidic (dạng hỗ biến của thioamide; thiourea giữ)"),
    ("[CX3]=[CX2]=[NX2]", "ketenimine"),
    ("[SX4](=[OX1])(=[OX1])[SX2]", "thiosulfonate"),
    ("[NX3;!$(N=*);!$(N[#6]=[O,S,N]);!$(N[N+](=O)[O-])][NX3;!$(N=*);!$(N[#6]=[O,S,N])]", "liên kết N–N kiểu hydrazine"),
    ("[SX2][NX3]", "liên kết S–N (sulfenamide)"),
    ("[NX3;H1,H2;!$(N=*);!$(N[#6]=[O,S,N])][n]", "amin gắn N thơm (kiểu hydrazine)"),
    ("[NX3;!$(N[#6]=[O,S,N])][CX4;H1,H2][OX2;!$([OX2][#6]=O)]", "N,O-acetal (aminal, thuỷ phân)"),
    ("[NX3;!$(N[#6]=[O,S,N])][CX4;H1,H2][NX3;!$(N[#6]=[O,S,N])]", "aminal N,N (thuỷ phân)"),
    ("[OX2H1][CX4][CX4][F,Cl,Br,I]", "halohydrin (đóng vòng thành epoxide)"),
    ("[NX3][CX3](=O)[OX2H1]", "acid carbamic (tách ra amin và CO₂)"),
    ("[OX2;!H1;!$([O-])][CX3](=O)[OX2H1]", "monoeste của acid carbonic"),
    ("[OX2H1][CX4;!R][OX2H1]", "gem-diol mạch hở (dạng hydrat)"),
    ("[OX2H1][CX4;!R][OX2;!H1;!$([O-])]", "hemiacetal mạch hở"),
    ("[#6]=[#6]1[#6]=[#6][#6](=O)[#6]=[#6]1", "quinone methide"),
    ("[#6][CX3;!$(C[#7,#8,#16])]=[SX1]", "thioaldehyde hay thioketone"),
    ("[CX4]([F,Cl,Br,I])[CX3]=[OX1]", "α-halogen ceton (tác nhân alkyl hoá)"),
    ("[CX4][Br,I]", "bromide hay iodide alkyl (tác nhân alkyl hoá)"),
    ("[NX3][CX4][CX4][F,Cl,Br,I]", "β-halogen amin (kiểu nitrogen mustard)"),
    ("[NX3][CX4][F,Cl,Br,I]", "α-halogen amin"),
    ("[NX3;!$(N=*);!$(N[#6]=[O,S,N]);!$(N[N+](=O)[O-])][OX2H1]", "hydroxylamine tự do"),
    ("[CX3H2]=[CX3;!$(C=O)][CX3](=[OX1])[#6,#7,#8]", "nhận Michael đầu mạch (acrylate, vinyl ceton, α-methylene lacton)"),
    # 20/12/2026, đợt bốn: soát mắt top 300 của hai hướng sau đợt ba
    ("[SX2;!$(S[#6]=O)][CX4;!R][OX2H1]", "thiohemiacetal mạch hở"),
    ("[CX3;r4](=[OX1])[NX3;r4]", "β-lactam (mở vòng khi gặp amin hay alcohol)"),
    ("[CX3]=[CX2]=[CX2]=[#6]", "cumulene (từ ba nối đôi liền)"),
    ("[#6][SX2][CX2]#[NX1]", "este thiocyanat (muối thiocyanat vẫn giữ)"),
    ("[NX3;!$(N[#6]=[O,S,N])][OX2][#6]", "alkoxyamine (liên kết N–O)"),
    ("[NX3;!$(N[#6]=[O,S,N])][CX4][CX3H1]=[OX1]", "α-amino andehit"),
    ("[#16;!H0;!$([SX2;H1])]", "lưu huỳnh hoá trị cao mang H"),
    # Amin thơm (aniline): không phải chất chuyển hoá tự nhiên điển hình và là nhóm cảnh báo ung thư, nên không hợp làm cấu tử dung
    # môi xanh. Giữ khi phân tử mang nhóm acid (PABA, acid anthranilic, acid sulfanilic) hay là amin thơm bậc ba.
    ("[NX3;H1,H2;!$(N[#6]=[O,S,N]);!$(N[N,O,S]);!$([N+])]c1ccccc1", "amin thơm bậc một hay hai (nhóm cảnh báo ung thư)"),
]
MIEN_TRU_AMIN_THOM = "[$([CX3](=O)[OX2H1,OX1-]),$([SX4](=O)(=O)[OX2H1,OX1-])]"   # phân tử có nhóm acid thì giữ
SO_NITRO_TOI_DA_TANG2 = 2   # từ hai nhóm nitro trở lên: nguy cơ chất nổ, không dùng làm dung môi
_NITRO = "[N+](=O)[O-]"
_ITC = "N=C=S"
_NUC = "[OX2H1,SX2H1,$([NX3;!H0;!$(N[#6]=[O,S])])]"
_PAT_TANG2: Optional[list] = None


LOAI_TAY_TANG2 = {   # 19/12/2026, soát tay chất nhỏ tầng 2 còn lọt luật: số liệu sai nên luật không bắt được
    "N#CS": "thiocyanic acid không tồn tại bền ở dạng tinh khiết; Tₘ trong bảng là của ion thiocyanate",
    "CC1=CC1": "1-methylcyclopropene là khí (sôi khoảng 12 °C); Tₘ 100 °C trong bảng sai",
}

# 20/12/2026: chất bị kiểm soát theo Công ước 1961 và 1971 mà kho COCONUT, LOTUS và PubChem có (nhiều chất là alcaloit thực vật,
# nên luật hoá học không bắt được). Web công khai không được đề xuất chúng làm cấu tử dung môi. Khoá 14 ký tự nên mọi đồng phân
# lập thể và dạng mang điện của cùng một chất đều bị chặn (ví dụ levamfetamine, dextroamphetamine). Không lọc theo tên vì tên
# chứa "nicotin" hay "methylenedioxy" trùng với vitamin B₃ và hàng trăm chất thực vật vô hại.
KHOA14_KIEM_SOAT_TANG2 = {
    "VAYOSLLFUXYJDT": "LSD",
    "NGBBVGZWCFBOGO": "MDA",
    "SHXWCVYOXRDMCX": "MDMA",
    "CYQFCXCEBYINGO": "THC",
    "KWTSXDURSIMDCE": "amphetamine",
    "PUAQLLVFLMYYJJ": "cathinone",
    "ZPUCINDJVBIVPJ": "cocaine",
    "PJMPHNIQZUBGLI": "fentanyl",
    "YQEZLKZALYSWHR": "ketamine",
    "RHCSKNNOAZULRK": "mescaline",
    "MYWUZJCMWCOHBA": "methamphetamine",
    "LPLLVINFLBSFRP": "methcathinone",
    "BQJCRHHNABKAKU": "morphine",
    "JTJMJGYZQZDUJJ": "phencyclidine",
    "SPCIYGNTAMCTRO": "psilocin",
}


# 20/12/2026 (review v1.12: diazepam, oxazepam, nordazepam, phenobarbital, MDEA lọt lên tầng 1 vì KHOA14_KIEM_SOAT_TANG2 chỉ có 15 khoá):
# chặn theo KHUNG cấu trúc của các nhóm thuốc hướng thần, gây nghiện và tiền chất bị kiểm soát, áp cho tầng 2 và chất mới của tầng 1
# (luật 9 của ly_do_loai_tang2). Quét kho v2 ngày 20/12 thấy các khung này chỉ khớp dược chất và alcaloit có hoạt tính (amphetamine,
# cathinone, ephedrine, barbiturate, benzodiazepine, morphinan, pethidine, tryptamine N-alkyl, tetrahydro-β-carboline), không khớp
# amino acid (phenylalanine có COOH ở vị trí α nên không khớp khung amphetamine).
KHUNG_HUONG_THAN_TANG2 = [
    ("c12ccccc1~[#7]~[#6]~[#6]~[#7]~[#6]~2", "benzodiazepine 1,4"),
    ("c12ccccc1~[#7]~[#6]~[#6]~[#6]~[#7]~2", "benzodiazepine 1,5"),
    ("O=C1NC(=[O,S])NC(=O)C1([#6])[#6]", "barbiturate thế 5,5"),
    ("c1ccccc1[CH2][CH1]([CH3])[NX3;!$(N-C=O)]", "amphetamine"),
    ("c1ccccc1C(=O)[CH1]([CH3])[NX3;!$(N-C=O)]", "cathinone"),
    ("c1ccccc1[CH1]([OH1])[CH1]([CH3])[NX3;!$(N-C=O)]", "ephedrine, tiền chất"),
    ("c1cc2CC3NCCC4(c2cc1)C3CCCC4", "morphinan"),
    ("c1ccccc1C1(CCN(CC1))C(=O)O", "pethidine"),
    ("c1ccc2c(c1)c(CC[NX3;H0,H1;!$(N-C=O)][CH3,CH2])c[nH]2", "tryptamine N-alkyl"),
]
_PAT_HUONG_THAN = None


def ly_do_loai_tang2(smiles: str, tm_thuc_nghiem_c: Optional[float] = None, t_soi_c: Optional[float] = None) -> str:
    """19/12/2026 (soát top 50 điện ly ba tầng, tác giả chọn lọc kho rồi chạy lại): lý do bỏ một chất TẦNG 2, chuỗi rỗng nếu giữ. Tầng 2 lấy
    từ ChEBI, PubChem, COCONUT, LOTUS nên có cả thực thể không phải hoá chất bền: gốc tự do, carben, dạng enol, phân tử quá nhỏ (khí,
    chất trung gian như methanimine, isocyanic acid), hỗn hợp hai chất trung tính. Chỉ áp cho tầng 2, tầng 1 và VietHerb giữ nguyên.
    Luật: (1) SMILES đọc được; (2) không có electron độc thân (gốc tự do, carben); (3) chỉ C, H, N, O, S, P, halogen; (4) ít nhất 5
    nguyên tử nặng, trừ chất có Tₘ thực nghiệm mà rắn ở 0 °C hoặc sôi từ 100 °C (thiourea, glycolonitrile giữ; khí, dung môi rất dễ bay
    hơi bỏ), cộng danh sách loại tay LOAI_TAY_TANG2 cho chất có số liệu sai; (5) hai mảnh thì phải là một cation với một
    anion tổng điện tích 0, hoặc muối hydrohalide viết trung hoà (`X.Cl`, như pyridoxine hydrochloride); (6) không có nhóm enol đơn (C=C–OH không liên
    hợp với C=O, C=N, C=S hay C≡N; phenol là vòng thơm nên không khớp, ascorbic acid liên hợp nên giữ); (7) không có nhóm ynol (C≡C–OH, như 1-butyn-1-ol);
    (8) v1.11, 20/12/2026: không có nhóm chức không bền hay phản ứng với cấu tử kia (NHOM_PHAN_UNG_TANG2: enamin và imin N–H, hemiaminal mạch hở,
    vòng azo no, ynal, cyanohydrin, N–halogen, hydroperoxide và peroxide mạch hở, nitroso, azide, diazo, acyl halide, anhydride, ketene,
    carbodiimide, isocyanate, aziridine), không có isothiocyanate cùng OH, SH hay NH. Endoperoxide vòng (artemisinin) và isothiocyanate
    không có nhóm ái nhân (sulforaphane) giữ. (9) v1.12, 20/12/2026: không mang khung dược chất hướng thần hay tiền chất
    (KHUNG_HUONG_THAN_TANG2)."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return "SMILES không đọc được"
    if Descriptors.NumRadicalElectrons(m) > 0:
        return "gốc tự do hoặc carben"
    la = sorted({a.GetSymbol() for a in m.GetAtoms()} - NGUYEN_TO_TANG2)
    if la:
        return "nguyên tố ngoài C, H, N, O, S, P, halogen (%s)" % ", ".join(la)
    if str(smiles) in LOAI_TAY_TANG2:
        return "loại tay: " + LOAI_TAY_TANG2[str(smiles)]
    if m.GetNumHeavyAtoms() < SO_NGUYEN_TU_NANG_TOI_THIEU_TANG2:
        if tm_thuc_nghiem_c is None:
            return "dưới %d nguyên tử nặng, không có Tₘ thực nghiệm" % SO_NGUYEN_TU_NANG_TOI_THIEU_TANG2
        if not (tm_thuc_nghiem_c >= 0 or (t_soi_c is not None and t_soi_c >= 100)):
            return "dưới %d nguyên tử nặng, khí hoặc dễ bay hơi (Tₘ dưới 0 °C, sôi dưới 100 °C hay chưa rõ)" % SO_NGUYEN_TU_NANG_TOI_THIEU_TANG2
    manh = Chem.GetMolFrags(m, asMols=True)
    if len(manh) == 2:
        dt = sorted(sum(a.GetFormalCharge() for a in f.GetAtoms()) for f in manh)
        hx = any(f.GetNumHeavyAtoms() == 1 and f.GetAtomWithIdx(0).GetSymbol() in ("Cl", "Br", "I") for f in manh)
        if not ((dt[0] < 0 < dt[1] and dt[0] + dt[1] == 0) or (hx and dt == [0, 0])):
            return "hai mảnh không phải muối (hỗn hợp)"
    if m.HasSubstructMatch(Chem.MolFromSmarts(_ENOL_DON)):
        return "dạng enol"
    if m.HasSubstructMatch(Chem.MolFromSmarts("[OX2H1][CX2]#[#6]")):
        return "dạng ynol"
    global _PAT_TANG2
    if _PAT_TANG2 is None:
        _PAT_TANG2 = [(Chem.MolFromSmarts(s), ly) for s, ly in NHOM_PHAN_UNG_TANG2]
    for p, ly in _PAT_TANG2:
        if m.HasSubstructMatch(p):
            if ly.startswith("amin thơm") and m.HasSubstructMatch(Chem.MolFromSmarts(MIEN_TRU_AMIN_THOM)):
                continue
            return ly
    if m.HasSubstructMatch(Chem.MolFromSmarts(_ITC)) and m.HasSubstructMatch(Chem.MolFromSmarts(_NUC)):
        return "isothiocyanate kèm OH, SH hay NH (tự đóng vòng)"
    if len(m.GetSubstructMatches(Chem.MolFromSmarts(_NITRO))) >= SO_NITRO_TOI_DA_TANG2:
        return "từ %d nhóm nitro trở lên (nguy cơ chất nổ)" % SO_NITRO_TOI_DA_TANG2
    global _PAT_HUONG_THAN
    if _PAT_HUONG_THAN is None:
        _PAT_HUONG_THAN = [(Chem.MolFromSmarts(s), ly) for s, ly in KHUNG_HUONG_THAN_TANG2]
    for p, ly in _PAT_HUONG_THAN:
        if m.HasSubstructMatch(p):
            return "khung dược chất hướng thần hay tiền chất (%s)" % ly
    return ""


def _tm_ts_tang2(inchikey: str, inchikey14: str) -> Tuple[Optional[float], Optional[float]]:
    """(Tₘ thực nghiệm °C hoặc None, nhiệt độ sôi °C hoặc None) cho luật chất nhỏ của tầng 2 (19/12/2026)."""
    if GM.nguon_tm_chat(inchikey, inchikey14) != "thuc_nghiem":
        return None, None
    from src.training_v2 import khoi_tm_hm as TM
    b = TM.bang_tm_hm()
    v = b.get(inchikey) or b.get(inchikey14)
    if not v or v[0] is None:
        return None, None
    global _T_SOI_TANG2
    if _T_SOI_TANG2 is None:
        _T_SOI_TANG2 = bang_t_soi()
    ts = _T_SOI_TANG2.get(inchikey, _T_SOI_TANG2.get(inchikey14))
    return float(v[0]) - 273.15, (None if ts is None else float(ts))


_T_SOI_TANG2: Optional[Dict[str, float]] = None


def _ten_doc_duoc(ten, ma_nguon, inchikey) -> str:
    """Tên tầng 2 cho người đọc (19/12/2026): bỏ thẻ HTML của ChEBI (`1<em>H</em>-azirine`); không có tên thì lấy mã nguồn, rồi InChIKey."""
    import re
    t = "" if pd.isna(ten) else re.sub(r"<[^>]+>", "", str(ten)).strip()
    if t and t.lower() != "nan":
        if (re.search(r"[A-Z]{3}", t) and not re.search(r"[a-z]", t)
                and not re.fullmatch(r"[A-Z]+[:\-]?\d[\w.\-]*", t)):   # v1.11: tên viết hoa toàn bộ (PROPIOLIC ACID); mã như CID:60966 giữ
            t = t.lower()
            t = re.sub(r"(?<![a-z])([nosp])(?=[,'\-])", lambda x: x.group(1).upper(), t)   # locant N-, O-, S-, P-: N,N-dimethyl
            t = re.sub(r"(?<![a-z])([dl])(?=-[a-z(])", lambda x: x.group(1).upper(), t)   # D-, L-
            t = re.sub(r"(?<=\d)h(?=[-,])", "H", t)                                      # 1H-, 2H-
        return t
    m = "" if pd.isna(ma_nguon) else str(ma_nguon).strip()
    return m if m and m.lower() != "nan" else str(inchikey)


def _them_kho_toan_cau(kho: pd.DataFrame) -> pd.DataFrame:
    """Kho ba tầng (v1.9): thêm chất kho toàn cầu v2 chưa có trong kho (khoá `khoa` hay InChIKey14) làm TẦNG 2. Kho v2 đã qua luật NP-like,
    MW ≤ 300, loại epoxide, hydrazine, chất vô cơ, đồng vị; ở đây bỏ thêm ion đứng một mình (như kho VietHerb), chất hơn hai mảnh và chất có
    phân loại hài hoà H334 hay H317 (NP-like của dữ liệu học). Vai: chỉ chất mang điện làm HBA (như kho VietHerb), chất trung tính làm HBD.
    CMR 1A/1B, nhiệt độ sôi áp sau (`them_cmr`, `them_t_soi`) như mọi chất."""
    if not F_KHO_V2.exists():
        raise RuntimeError("thiếu %s: chưa có kho toàn cầu v2 nên chưa dựng được kho ba tầng" % F_KHO_V2)
    v = pd.read_csv(F_KHO_V2, usecols=["inchikey", "inchikey14", "ten", "ma_nguon", "canonical_smiles", "so_manh"], low_memory=False)
    d = _dac_trung_kho_v2()
    if not (v["inchikey"].astype(str).to_numpy() == d["inchikey"].to_numpy()).all():
        raise RuntimeError("%s lệch thứ tự với %s: xoá tệp đặc trưng để dựng lại" % (F_DAC_TRUNG_V2.name, F_KHO_V2.name))
    v = pd.concat([v.reset_index(drop=True), d.drop(columns="inchikey")], axis=1)
    cam = bang_h334_h317()
    giu = (v["so_manh"].fillna(1) <= 2) & ~v["ion_le"].astype(bool) & ~v["khoa"].isin(set(kho["khoa"])) \
        & ~v["inchikey14"].isin(set(kho["inchikey14"])) & ~v["inchikey"].isin(cam) & ~v["inchikey14"].isin(cam) \
        & ~v["inchikey14"].astype(str).str.slice(0, 14).isin(KHOA14_KIEM_SOAT_TANG2)
    v = v[giu].drop_duplicates("khoa").reset_index(drop=True)
    v = v[[ly_do_loai_tang2(s, *_tm_ts_tang2(a, b)) == "" for s, a, b in zip(v["canonical_smiles"], v["inchikey"], v["inchikey14"])]] \
        .reset_index(drop=True)                                     # 19/12/2026: lọc chất không bền của tầng 2
    md = v["mang_dien"].astype(bool)
    ten = [_ten_doc_duoc(a, b, c) for a, b, c in zip(v["ten"], v["ma_nguon"], v["inchikey"])]
    them = pd.DataFrame({"khoa": v["khoa"], "ten": ten, "smiles": v["canonical_smiles"].astype(str),
                         "inchikey": v["inchikey"].astype(str), "so_nhom_cho_h": v["so_nhom_cho_h"].astype(int),
                         "so_vi_tri_lk_h": v["so_vi_tri_lk_h"].astype(int), "inchikey14": v["inchikey14"].astype(str),
                         "so_manh": v["so_manh"].fillna(1).astype(int), "mang_dien": md, "vai_hba": md, "nguon": "toan_cau",
                         "nhanh_du_lieu": "", "so_loai_cay_vn": 0, "cay_vn": "", "ho_thuc_vat": "",
                         "co_tm": [MA._co_tm(a, b) for a, b in zip(v["inchikey"], v["inchikey14"])],
                         "tm_du_doan": [GM.nguon_tm_chat(a, b) == "du_doan" for a, b in zip(v["inchikey"], v["inchikey14"])],
                         "tang": TANG_TOAN_CAU})
    return pd.concat([kho, them], ignore_index=True).sort_values("khoa").reset_index(drop=True)


def bang_tang1_mo_rong() -> pd.DataFrame:
    """Bảng TANG1_MO_RONG.csv (v1.12); thiếu tệp thì RuntimeError, không chạy kho ba tầng thiếu tầng 1 mở rộng."""
    if not F_TANG1_MO_RONG.exists():
        raise RuntimeError("thiếu %s: chạy src/training_v2/dung_tang1_mo_rong.py --ghi" % F_TANG1_MO_RONG)
    return pd.read_csv(F_TANG1_MO_RONG, dtype={"khoa": str, "inchikey": str, "inchikey14": str})


def _mo_rong_tang1(kho: pd.DataFrame) -> pd.DataFrame:
    """v1.12: chất của TANG1_MO_RONG.csv lên tầng 1. Chất đã có trong kho (khoá `khoa`) đổi tầng, giữ mọi cột khác; chất chưa có thì
    thêm dòng như chất tầng 2 (vai HBA chỉ khi mang điện), nguồn `tang1_mo_rong`. Nguồn gốc tầng 1 ghi ở cột `nguon_tang1`."""
    b = bang_tang1_mo_rong()
    if not GM.F_TM_DU_DOAN_TANG1.exists():          # thiếu thì chất mới mất Tₘ dự đoán và rơi khỏi mọi cặp mà không báo (review 20/12)
        raise RuntimeError("thiếu %s: chạy src/training_v2/dung_tang1_mo_rong.py --ghi" % GM.F_TM_DU_DOAN_TANG1)
    kho = kho.copy()
    kho["nguon_tang1"] = np.where(kho["tang"] == TANG_DU_LIEU, "du_lieu", "")
    co = kho["khoa"].isin(set(b["khoa"]))
    nguon = dict(zip(b["khoa"], b["nguon"].astype(str)))
    kho.loc[co, "tang"] = TANG_DU_LIEU
    kho.loc[co, "nguon_tang1"] = kho.loc[co, "khoa"].map(nguon)
    moi = b[~b["khoa"].isin(set(kho["khoa"]))]
    if len(moi):
        md = moi["mang_dien"].astype(str).str.lower().eq("true").to_numpy()
        them = pd.DataFrame({"khoa": moi["khoa"], "ten": moi["ten"].astype(str), "smiles": moi["smiles"].astype(str),
                             "inchikey": moi["inchikey"], "so_nhom_cho_h": moi["so_nhom_cho_h"].astype(int),
                             "so_vi_tri_lk_h": moi["so_vi_tri_lk_h"].astype(int), "inchikey14": moi["inchikey14"],
                             "so_manh": moi["so_manh"].fillna(1).astype(int), "mang_dien": md, "vai_hba": md,
                             "nguon": "tang1_mo_rong", "nhanh_du_lieu": "", "so_loai_cay_vn": 0, "cay_vn": "", "ho_thuc_vat": "",
                             "co_tm": [MA._co_tm(a, c) for a, c in zip(moi["inchikey"], moi["inchikey14"])],
                             "tm_du_doan": [GM.nguon_tm_chat(a, c) == "du_doan" for a, c in zip(moi["inchikey"], moi["inchikey14"])],
                             "tang": TANG_DU_LIEU, "nguon_tang1": moi["nguon"].astype(str)})
        kho = pd.concat([kho, them], ignore_index=True)
    return kho.sort_values("khoa").reset_index(drop=True)


def bang_h334_h317() -> set:
    """Tập InChIKey (đầy đủ và 14) của chất có phân loại hài hoà H334 hay H317 trong GHS_HANG_LOAT.csv; rỗng nếu chưa có tệp."""
    if not F_GHS_HL.exists():
        return set()
    b = pd.read_csv(F_GHS_HL)
    b = b[b["h334_h317_hai_hoa"].astype(str).str.lower() == "true"]
    return set(b["inchikey"].astype(str)) | set(b["inchikey14"].astype(str))


def bang_t_soi() -> Dict[str, float]:
    """{InChIKey đầy đủ hoặc InChIKey14: nhiệt độ sôi °C} từ F_T_SOI; rỗng nếu chưa có tệp. Kho ba tầng (v1.9) bổ sung số của F_T_SOI_V2
    cho chất chưa có trong F_T_SOI (F_T_SOI đã soát tay nên đứng trước)."""
    if not F_T_SOI.exists():
        return {}
    b = pd.read_csv(F_T_SOI)
    ra: Dict[str, float] = {}
    for _, r in b.iterrows():
        v = pd.to_numeric(r.get("t_soi_C"), errors="coerce")
        if pd.notna(v):
            ra[str(r["inchikey"])] = float(v)
            ra.setdefault(str(r["inchikey14"]), float(v))
    if GM.che_do_kho() == "ba_tang":
        if not F_T_SOI_V2.exists():
            raise RuntimeError("thiếu %s: chưa dựng bảng nhiệt độ sôi của kho toàn cầu v2" % F_T_SOI_V2)
        c = pd.read_csv(F_T_SOI_V2, usecols=["inchikey", "inchikey14", "t_soi_C"])
        c = c[c["t_soi_C"].notna()]
        for ik, k14, t in zip(c["inchikey"].astype(str), c["inchikey14"].astype(str), c["t_soi_C"].astype(float)):
            if ik not in ra:
                ra[ik] = t
            ra.setdefault(k14, t)
        if DUNG_TANG1_MO_RONG:                        # v1.12: T sôi của chất tầng 1 mới (cùng bộ tra trang PubChem như kho v2)
            c = bang_tang1_mo_rong()
            c = c[pd.to_numeric(c["t_soi_C"], errors="coerce").notna()]
            for ik, t in zip(c["inchikey"].astype(str), c["t_soi_C"].astype(float)):
                ra.setdefault(ik, t)
    return ra


def them_t_soi(kho: pd.DataFrame) -> None:
    """Thêm cột t_soi_C, de_bay_hoi (chỉ chất trung tính; chất mang điện là muối, không bay hơi) vào kho, tại chỗ."""
    b = bang_t_soi()
    t = [b.get(str(ik), b.get(str(ik14))) if not md else None
         for ik, ik14, md in zip(kho["inchikey"], kho["inchikey14"], kho["mang_dien"])]
    kho["t_soi_C"] = pd.to_numeric(pd.Series(t, index=kho.index, dtype=object), errors="coerce")
    kho["de_bay_hoi"] = (kho["t_soi_C"] < NGUONG_SOI_C).fillna(False).astype(bool)


def can_bang_t_soi() -> None:
    """Lượt sàng lọc PHẢI có bảng nhiệt độ sôi (không chạy thiếu luật loại chất dễ bay hơi)."""
    if not F_T_SOI.exists():
        raise RuntimeError("thiếu %s: chưa dựng bảng nhiệt độ sôi nên chưa loại được chất dễ bay hơi (luật 12/10/2026)" % F_T_SOI)
    can_bang_ghs()


# 13/10/2026 (quyết định của đề tài, sau HAN_CHE G11 (3): N-methylacetamide, N-methylformamide có độc tính sinh sản ở đầu bảng): chất có
# phân loại HÀI HOÀ (CLP Annex VI, qua PubChem) gây ung thư, gây đột biến hoặc độc tính sinh sản LOẠI 1A, 1B (H350, H350i, H340, H360 và
# mọi hậu tố F, D, FD, Fd, Df) không được ghép cặp ở Sàng lọc (bảng chính cả hai vai, DES loại V, chế độ quanh một chất: không làm chất
# ghép, không làm chất cố định). Loại 2 (H341, H351, H361) không tính. Đây là luật PHẠM VI SÀNG LỌC như luật chất dễ bay hơi, KHÔNG đổi
# NP-like của dữ liệu học (H334, H317). Bảng `GHS_KHO.csv` do `src/training_v2/tra_ghs_cmr_kho.py` dựng cho mọi chất có Tm của kho (chỉ
# chất này được dự đoán, xếp hạng); chất không có trong bảng coi như không CMR (đã ghi rõ ở HAN_CHE G14).
F_GHS = GOC_DES / "data" / "processed" / "screening_library" / "GHS_KHO.csv"


def bang_cmr() -> Dict[str, str]:
    """{InChIKey đầy đủ hoặc InChIKey14: mã CMR hài hoà loại 1A/1B} cho chất có cmr_1ab; rỗng nếu chưa có tệp."""
    if not F_GHS.exists():
        return {}
    b = pd.read_csv(F_GHS)
    ra: Dict[str, str] = {}
    for _, r in b[b["cmr_1ab"].astype(str).str.lower() == "true"].iterrows():
        ra[str(r["inchikey"])] = str(r["cmr_hai_hoa"])
        ra.setdefault(str(r["inchikey14"]), str(r["cmr_hai_hoa"]))
    if GM.che_do_kho() == "ba_tang":                  # 17/12/2026 (v1.9): bảng tải hàng loạt của kho toàn cầu, bổ sung cho GHS_KHO
        if not F_GHS_HL.exists():
            raise RuntimeError("thiếu %s: chưa dựng bảng GHS hàng loạt của kho toàn cầu v2" % F_GHS_HL)
        h = pd.read_csv(F_GHS_HL)
        for _, r in h[h["cmr_1ab"].astype(str).str.lower() == "true"].iterrows():
            ra.setdefault(str(r["inchikey"]), str(r["cmr_hai_hoa"]))
            ra.setdefault(str(r["inchikey14"]), str(r["cmr_hai_hoa"]))
        if DUNG_TANG1_MO_RONG:                        # v1.12: GHS của chất tầng 1 mới lấy từ bảng hàng loạt GHS_CANH_BAO lúc dựng tệp
            c = bang_tang1_mo_rong()
            for ik, ma in zip(c.loc[c["cmr_1ab"].astype(str).str.lower() == "true", "inchikey"].astype(str),
                              c.loc[c["cmr_1ab"].astype(str).str.lower() == "true", "cmr_hai_hoa"].astype(str)):
                ra.setdefault(ik, ma)
    return ra


def them_cmr(kho: pd.DataFrame) -> None:
    """Thêm cột ma_cmr (chuỗi mã, rỗng nếu không) và cmr_1ab (bool) vào kho, tại chỗ."""
    b = bang_cmr()
    ma = [b.get(str(ik), b.get(str(ik14), "")) for ik, ik14 in zip(kho["inchikey"], kho["inchikey14"])]
    kho["ma_cmr"] = ma
    kho["cmr_1ab"] = pd.Series([bool(m) for m in ma], index=kho.index, dtype=bool)


def can_ghs_du(kho: pd.DataFrame) -> None:
    """Mọi chất có Tₘ (đo hay dự đoán) của kho phải có dòng trong GHS_KHO.csv (16/12/2026, soát F1): chất chưa tra GHS không được coi là
    "không CMR". Thiếu thì RuntimeError kèm lệnh tra; luật CMR 13/10/2026 giữ nguyên."""
    if not F_GHS.exists():
        can_bang_ghs()
    da_tra = set(pd.read_csv(F_GHS, usecols=["inchikey"])["inchikey"].astype(str))
    can = kho["co_tm"].astype(bool)
    if "tang" in kho.columns:                         # v1.9: tầng 2 (kho toàn cầu) đã được bảng GHS hàng loạt phủ trọn, vắng bảng = chưa có phân loại hài hoà
        can &= kho["tang"] != TANG_TOAN_CAU
        if GM.che_do_kho() == "ba_tang":              # chất tầng 1, 3 có trong kho v2 cũng nằm trong phạm vi bảng hàng loạt (toàn PubChem)
            v2 = set(pd.read_csv(F_KHO_V2, usecols=["inchikey"])["inchikey"].astype(str))
            can &= ~kho["inchikey"].astype(str).isin(v2)
            if DUNG_TANG1_MO_RONG:                    # v1.12: chất tầng 1 mới đã tra GHS hàng loạt lúc dựng TANG1_MO_RONG.csv
                can &= ~kho["inchikey"].astype(str).isin(set(bang_tang1_mo_rong()["inchikey"].astype(str)))
    thieu = sorted(set(kho.loc[can, "inchikey"].astype(str)) - da_tra)
    if thieu:
        raise RuntimeError("%d chất có Tₘ của kho chưa tra GHS (%s): chạy src/training_v2/tra_ghs_cmr_kho.py --ghi rồi chạy lại; không "
                           "coi chất chưa tra là không CMR (luật CMR 13/10/2026)" % (len(thieu), ", ".join(thieu[:3])))


def can_bang_ghs() -> None:
    """Lượt sàng lọc PHẢI có bảng GHS (không chạy thiếu luật CMR, 13/10/2026)."""
    if not F_GHS.exists():
        raise RuntimeError("thiếu %s: chưa dựng bảng GHS nên chưa loại được chất CMR hài hoà loại 1A, 1B (luật 13/10/2026)" % F_GHS)


def dung_cap(kho: pd.DataFrame, trung_tinh_doi: bool = False) -> pd.DataFrame:
    """Cặp (HBA, HBD) của bảng chính. Mặc định: HBA = chất vai_hba MANG ĐIỆN (muối, ion lưỡng tính kiểu betaine); HBD = chất KHÔNG
    mang điện có ≥ 1 nhóm cho H; bỏ cặp trùng chất. 11/10/2026 (quyết định của đề tài, soát lượt 7): cặp hai chất
    trung tính (DES loại V) KHÔNG vào bảng chính mà chỉ sàng lọc ở `chay_loai_v` theo cả hai thứ tự vai, xếp hạng riêng. Trước đó
    HBA = mọi chất vai_hba, nên 81.794 trên 98.690 cặp đủ Tm của bảng chính là cặp hai chất trung tính tính theo MỘT thứ tự vai, trùng
    lượt loại V (đặc trưng không đối xứng khi đổi vai, HAN_CHE A2).
    trung_tinh_doi=True: thêm mọi cặp trung tính × trung tính theo CẢ HAI chiều vai (kiểu Type V, cách cũ, không dùng: loại V đi
    `chay_loai_v`) - rất lớn."""
    hba = kho.index[kho["vai_hba"] & kho["mang_dien"] & ~kho["cmr_1ab"]].to_numpy()   # 13/10/2026: bỏ chất CMR hài hoà 1A/1B
    hbd = kho.index[~kho["mang_dien"] & (kho["so_nhom_cho_h"] >= 1)   # HBD phải có nhóm cho H (hexane, terpen hydrocarbon: không)
                    & ~kho["de_bay_hoi"] & ~kho["cmr_1ab"]].to_numpy()  # 12/10/2026: bỏ chất sôi dưới 150 °C; 13/10: bỏ CMR 1A/1B
    if GM.che_do_kho() == "ba_tang":
        # v1.9, kho ba tầng: chỉ cặp có ít nhất một chất tầng 1, hoặc cả hai chất VietHerb (tầng 3). Dựng từng khối để không phải giữ cả
        # tích Descartes 989 × 92.000 chất (91 triệu cặp).
        t = kho["tang"].to_numpy()
        khoi = []
        for x, y in ((hba[t[hba] == TANG_DU_LIEU], hbd), (hba, hbd[t[hbd] == TANG_DU_LIEU]),
                     (hba[t[hba] == TANG_VIETHERB], hbd[t[hbd] == TANG_VIETHERB])):
            a, b = np.meshgrid(x, y, indexing="ij")
            khoi.append(pd.DataFrame({"i_hba": a.ravel(), "i_hbd": b.ravel()}))
        cap = pd.concat(khoi, ignore_index=True)
    else:
        a, b = np.meshgrid(hba, hbd, indexing="ij")
        cap = pd.DataFrame({"i_hba": a.ravel(), "i_hbd": b.ravel()})
    if trung_tinh_doi:
        tt = kho.index[~kho["mang_dien"] & (kho["so_nhom_cho_h"] >= 1) & ~kho["de_bay_hoi"] & ~kho["cmr_1ab"]].to_numpy()
        a2, b2 = np.meshgrid(tt, tt, indexing="ij")
        cap = pd.concat([cap, pd.DataFrame({"i_hba": a2.ravel(), "i_hbd": b2.ravel()})])
    cap = cap[cap["i_hba"] != cap["i_hbd"]].drop_duplicates().reset_index(drop=True)
    return cap


# ───────────────────────────── vân tay ─────────────────────────────
def tach_thieu_tm(kho: pd.DataFrame, cap: pd.DataFrame):
    """08/10/2026 (đã duyệt): Tₑ của cặp thiếu Tm cấu tử tinh khiết là NGOÀI MIỀN (thí nghiệm che Tm: mọi mô hình Tₑ R² âm), nên
    bước lọc lỏng không làm được → cặp thiếu Tm KHÔNG dự đoán, KHÔNG xếp hạng, chỉ liệt kê ở THIEU_TM.csv. Trả (cặp đủ Tm, cặp thiếu)."""
    co = kho["co_tm"].to_numpy(bool)
    du = co[cap["i_hba"].to_numpy()] & co[cap["i_hbd"].to_numpy()]
    return cap[du].reset_index(drop=True), cap[~du].reset_index(drop=True)


def _ghi_thieu_tm(kho: pd.DataFrame, thieu: pd.DataFrame, f: Path) -> None:
    d = pd.DataFrame({"i_hba": thieu["i_hba"], "i_hbd": thieu["i_hbd"]})
    for vai in ("hba", "hbd"):
        i = d["i_%s" % vai].to_numpy()
        d[vai] = kho["ten"].to_numpy()[i]
        d["co_tm_%s" % vai] = kho["co_tm"].to_numpy()[i]
        for cot in ("so_loai_cay_vn", "nguon", "smiles"):
            d["%s_%s" % (cot, vai)] = kho[cot].to_numpy()[i]
    d.to_csv(f, index=False)


def _bam_tep(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "khong_co"


def _ma_phu() -> dict:
    return {p.name: _bam_tep(p) for p in (Path(MA.__file__), Path(DH.__file__))}



# 18/10/2026: chi doi dau trong chu thich/docstring, AST thuc thi khong doi.
# Bang cu giu nguyen VAN_TAY; chi hai cap bam da doi chieu duoc tuong thich.
# Bat ky ban sua ma nao khac van lam mat hieu luc ket qua cu.
# Bang chung: results/trien_khai_smiles_1810/COMMENT_ONLY_COMPATIBILITY.json.
_MA_PHU_CHU_THICH_1810 = {
    "mien_ap_dung.py": ("2c1ab691ca87f71d", "055bbd976cdb7190"),
    "dung_hang.py": ("6cf8c4af6d49d25a", "c1dec534db248d3c"),
}


def _ma_phu_khop(cu: dict, nay: dict) -> bool:
    """Accept exact hashes or the two audited comment-only transitions."""
    if not isinstance(cu, dict) or not isinstance(nay, dict):
        return False
    if set(cu) != set(_MA_PHU_CHU_THICH_1810) or set(nay) != set(cu):
        return False
    for ten, (truoc, sau) in _MA_PHU_CHU_THICH_1810.items():
        a, b = cu[ten], nay[ten]
        if not all(isinstance(x, str) and len(x) == 16 and
                   all(c in "0123456789abcdef" for c in x) for x in (a, b)):
            return False
        if a != b and (a, b) != (truoc, sau):
            return False
    return True


def _mo_hinh_hien_hanh(nhanh_dung: List[str]) -> dict:
    kh = json.loads(GM.F_CAU_HINH.read_text(encoding="utf-8"))
    mh = {}
    for n in nhanh_dung:
        g = kh.get(n, {})
        tv = []
        for v in g.get("thanh_vien", []):
            kk = json.loads((GOC_DES / v["thu_muc"] / "ke_khai.json").read_text(encoding="utf-8"))
            tv.append([v["thuat_toan"], v["nen"], v["peoe"], kk.get("bam_mo_hinh"), kk.get("bam_du_lieu")])
        mh[n] = {"ten": g.get("ten"), "tam": bool(g.get("tam")), "thanh_vien": tv}
    return mh


def van_tay(kho: pd.DataFrame, tham_so: dict, nhanh_dung: List[str]) -> dict:
    mh = _mo_hinh_hien_hanh(nhanh_dung)
    vt = {"phien_ban": PHIEN_BAN, "ma": _bam_tep(Path(__file__)), "mo_hinh": mh, "mien": _bam_tep(MA.F_HIEU_CHINH),
          "tm_ung_vien": _bam_tep(GM.F_TM_UV),           # 06/10: Tm ứng viên (soát tay) đổi thì Tₑ dự đoán đổi -> vân tay đổi
          # 12/10/2026 chiều: luật chất dễ bay hơi vào vân tay qua cột de_bay_hoi của băm kho (dưới), KHÔNG băm cả tệp nhiệt độ sôi: kết quả
          # chỉ phụ thuộc chất nào bị loại, nên thêm số đo không đổi tập chất bị loại (vd đối chiếu PubChem) thì lượt cũ vẫn hợp lệ
          "t_soi_so_chat_loai": int(kho["de_bay_hoi"].sum()) if "de_bay_hoi" in kho.columns else None,
          "cmr_so_chat_loai": int(kho["cmr_1ab"].sum()) if "cmr_1ab" in kho.columns else None,   # 13/10/2026
          "ma_phu": _ma_phu(),                                                             # 12/10: miền, thứ tự cấu tử
          "kho": hashlib.sha256(pd.util.hash_pandas_object(kho[["khoa", "smiles", "vai_hba", "de_bay_hoi", "cmr_1ab"]], index=False).values
                                .tobytes()).hexdigest()[:16],
          "tham_so": tham_so,
          # 17/12/2026 (v1.9): kho của lượt; kho ba tầng thêm băm ba tệp dữ liệu của chất toàn cầu (kho v2, nhiệt độ sôi, GHS hàng loạt)
          "che_do_kho": GM.che_do_kho(),
          "kho_ba_tang": ({"kho_v2": _bam_tep(F_KHO_V2), "t_soi_v2": _bam_tep(F_T_SOI_V2), "ghs_hang_loat": _bam_tep(F_GHS_HL),
                           "tang1_mo_rong": _bam_tep(F_TANG1_MO_RONG) if DUNG_TANG1_MO_RONG else "khong_dung"}
                          if GM.che_do_kho() == "ba_tang" else "khong_dung"),
          # 16/12/2026: nguồn Tₘ và hai tệp của Tₘ dự đoán vào vân tay, lượt hai chế độ không lẫn nhau
          **_van_tay_tm_hien_hanh()}
    vt["bam"] =hashlib.sha256(json.dumps(vt, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return vt


# ───────────────────────────── dự đoán theo lô ─────────────────────────────
class _TenSmiles:
    """Tra (smiles, ten) theo chỉ số dòng của kho bằng mảng numpy (17/12/2026, v1.9): `kho.iloc[i]` dựng cả dòng 20 cột, chiếm 20 % thời gian
    dựng bảng dự đoán trên kho 90 nghìn chất. Kết quả đúng như `_he(kho.iloc[i], …)` vì `_he` chỉ đọc hai khoá này."""
    _nho: dict = {}

    def __new__(cls, kho: pd.DataFrame):
        k = id(kho)
        m = cls._nho.get(k)
        if m is None or m[0] is not kho or m[1] != len(kho):
            o = super().__new__(cls)
            o.smiles, o.ten = kho["smiles"].to_numpy(), kho["ten"].to_numpy()
            cls._nho = {k: (kho, len(kho), o)}
            return o
        return m[2]

    def __getitem__(self, i) -> dict:
        i = int(i)
        return {"smiles": self.smiles[i], "ten": self.ten[i]}


def _he(a: dict, b: dict, x1: float, T: float, P: Optional[float] = None) -> dict:
    return {"smiles": [a["smiles"], b["smiles"]], "ten": [a["ten"], b["ten"]], "x": [x1, 1.0 - x1], "T": T, "P": P}


def du_doan_lo(nhanh: str, ds_he: List[dict], lo: int = 20000):
    """Dự đoán ở đơn vị thường + thang học; giữ thứ tự ds_he."""
    ys, meta = [], None
    for i in range(0, len(ds_he), lo):
        bang = DH.dung_bang(nhanh, ds_he[i:i + lo])
        kq = GM.du_doan(nhanh, bang)
        ys.append(np.asarray(kq["y"], float))
        meta = {k: kq[k] for k in ("tam", "loai", "cau_hinh")}
    y_hoc = np.concatenate(ys) if ys else np.array([])
    return DH.doi_nguoc_don_vi(nhanh, y_hoc), y_hoc, meta


# ───────────────────────────── miền áp dụng (luật của mien_ap_dung.kiem, tính trước theo cấu tử) ─────────────────────────────
class Mien:
    """Đúng luật `mien_ap_dung.kiem` cho hệ HAI cấu tử khô (kho đã loại kim loại, bảng cấm, cation kiểu IL), nhưng phần theo
    cấu tử (đã gặp, Tanimoto) và phần theo điều kiện (T, P) tính MỘT lần rồi nhớ. Phép kiểm kiem_sang_loc so với bản gốc."""

    def __init__(self, kho: pd.DataFrame):
        self.kho = kho
        self._c: Dict[tuple, tuple] = {}
        self._dk: Dict[tuple, tuple] = {}

    def _ct(self, nhanh: str, i: int):
        k = (nhanh, i)
        if k not in self._c:
            r = self.kho.iloc[i]
            _, _, da_gap = MA._kho_fp(nhanh)
            gap = r["inchikey14"] in da_gap
            sim = 1.0 if gap else MA.giong_nhat(nhanh, r["smiles"])
            self._c[k] = (gap, sim)
        return self._c[k]

    def _dieu_kien(self, nhanh: str, T: float, P: Optional[float]):
        k = (nhanh, T, P)
        if k not in self._dk:
            ref = DH.tham_chieu(nhanh)
            ngoai, can = [], []
            if nhanh != "te":
                t0, t1 = ref["temperature_k"].min(), ref["temperature_k"].max()
                if not t0 <= T <= t1:
                    ngoai.append("T = %.2f K ngoài dải học %.2f–%.2f K" % (T, t0, t1))
            if nhanh == "co2":
                q = ref["pressure_bar"]
                if not q.min() <= P <= q.max():
                    ngoai.append("P = %.3g bar ngoài dải học %.3g–%.3g bar" % (P, q.min(), q.max()))
                elif (q <= P * 1.2).mean() < 0.1:
                    can.append("P = %.3g bar thuộc vùng thưa dữ liệu (%.0f %% điểm ≤ %.3g bar)"
                               % (P, 100 * (q <= P * 1.2).mean(), P * 1.2))
            hc = MA.hieu_chinh(nhanh)
            self._dk[k] = (ngoai, can, hc["nguong_can_than"] if hc else MA.NGUONG_GIONG)
        return self._dk[k]

    def _x_mo_hinh(self, nhanh: str, i1: int, i2: int, x: float) -> float:
        """Phần mol cấu tử 1 theo ĐÚNG thứ tự mô hình thấy (`dung_hang.dao_thu_tu`), từ phần mol của chất i1 khi đưa (i1, i2)."""
        k = ("dao", nhanh, i1, i2)
        if k not in self._c:
            self._c[k] = DH.dao_thu_tu(nhanh, self.kho.at[i1, "smiles"], self.kho.at[i2, "smiles"])
        return 1.0 - x if self._c[k] else x

    def kiem(self, nhanh: str, ia: int, ib: int, T: float, P: Optional[float] = None, x1=None, x1_dao=None) -> dict:
        """x1: phần mol của ia khi đưa (ia, ib); x1_dao (chỉ DES loại V): phần mol của ib khi đưa (ib, ia). None thì bỏ kiểm thành
        phần (chỉ dùng khi đếm theo chất). 12/10/2026: kiểm thành phần đúng `mien_ap_dung.ly_do_thanh_phan` (η, σ, CO₂), theo
        thứ tự cấu tử mô hình thấy như `mien_ap_dung.kiem` đọc từ bảng `dung_bang`."""
        ngoai0, can0, nguong = self._dieu_kien(nhanh, T, P)
        ngoai, can = list(ngoai0), list(can0)
        if x1 is not None and nhanh in MA.NHANH_KIEM_THANH_PHAN:
            xs = [self._x_mo_hinh(nhanh, ia, ib, float(x1))]
            if x1_dao is not None:
                xs.append(self._x_mo_hinh(nhanh, ib, ia, float(x1_dao)))
            ng_tp, ca_tp = MA.ly_do_thanh_phan(nhanh, xs if len(xs) > 1 else xs[0])
            ngoai += [v for v in dict.fromkeys(ng_tp)]
            can += [v for v in dict.fromkeys(ca_tp)]
        if nhanh in MA.NHANH_KIEM_ION:      # 12/10/2026 tối (v1.5): σ của hỗn hợp khô không tạo ion, đúng luật mien_ap_dung.kiem
            k = ("ion", ia, ib)
            if k not in self._c:
                self._c[k] = MA.khong_tao_ion([self.kho.at[ia, "smiles"], self.kho.at[ib, "smiles"]])
            if self._c[k]:
                ngoai.append(MA.LY_DO_KHONG_ION)
        sims = []
        for i in (ia, ib):
            gap, sim = self._ct(nhanh, i)
            sims.append(sim)
            if not gap and sim < nguong:
                can.append("%s lạ với dữ liệu học (Tanimoto lớn nhất %.2f, dưới ngưỡng %.1f)"
                           % (self.kho.at[i, "ten"], sim, nguong))
        ra = {}
        if nhanh == "te":       # 08/10/2026: thiếu Tm → NGOÀI MIỀN, đúng luật mien_ap_dung.kiem (đã duyệt, HAN_CHE C8)
            thieu = [self.kho.at[i, "ten"] for i in (ia, ib) if not self.kho.at[i, "co_tm"]]
            if thieu:
                ngoai.append(MA.LY_DO_THIEU_TM + ", ".join(thieu))
            # 16/12/2026: loại Tₘ của cặp, đúng mien_ap_dung.thong_tin_tm_du_doan
            du = [self.kho.at[i, "ten"] for i in (ia, ib) if bool(self.kho.at[i, "tm_du_doan"])]
            ra = {"cau_tu_tm_du_doan": du, "so_cau_tu_tm_du_doan": len(du), "loai_tm": BT.loai_tm(len(du))}
        do_giong = min(sims)
        muc = "ngoai_mien" if ngoai else ("can_than" if can else "trong_mien")
        return {"muc": muc, "ly_do": ngoai + can, "do_giong_he": round(do_giong, 3),
                "q90_thang_hoc": MA.q90_theo_do_giong(nhanh, do_giong), **ra}


_THU_TU_MUC = {"trong_mien": 0, "can_than": 1, "ngoai_mien": 2}


def _muc_xau_nhat(ds: List[str]) -> str:
    return max(ds, key=lambda m: _THU_TU_MUC[m])


# ───────────────────────────── ①② Tₑ ─────────────────────────────
I_UNG_VIEN_THO = [X_THO.index(a / (a + b)) for a, b in TI_LE_UNG_VIEN]   # 1:1 … 1:4 nằm trong lưới thô, ĐÚNG số thực như X_NGUYEN


def te_tho(kho: pd.DataFrame, cap: pd.DataFrame) -> np.ndarray:
    """Ma trận T hoá lỏng (K) trên 11 tỉ lệ thô, mỗi hàng một cặp. Cột I_UNG_VIEN_THO = T tại 1:1, 1:2, 1:3, 1:4."""
    L = _TenSmiles(kho)
    ds = [_he(L[a], L[b], x, T_TE) for a, b in zip(cap["i_hba"], cap["i_hbd"]) for x in X_THO]
    y, _, _ = du_doan_lo("te", ds)
    return y.reshape(len(cap), len(X_THO))


def te_tinh(kho: pd.DataFrame, cap: pd.DataFrame):
    """Đúng cách của tinh_chat._nhanh_te (không có tỉ lệ hỏi): T_eu, x_eu, T hoá lỏng tại tỉ lệ ứng viên, đường thô."""
    from src.modeling_core.suy_diem_eutectic import suy_eutectic
    xs = list(X_LUOI) + X_NGUYEN
    L = _TenSmiles(kho)
    ds = [_he(L[a], L[b], x, T_TE) for a, b in zip(cap["i_hba"], cap["i_hbd"]) for x in xs]
    y, _, meta = du_doan_lo("te", ds)
    Y = y.reshape(len(cap), len(xs))
    n = len(X_LUOI)
    ra = []
    for k in range(len(cap)):
        t_luoi, t_ng = Y[k, :n], Y[k, n:]
        eu = suy_eutectic(lambda _x, t=t_luoi: t, 0.05, 0.95, 0.01)
        j = int(np.argmin(t_ng))
        nguyen = bool(t_ng[j] < eu["te_eutectic"])
        if nguyen:
            t_eu, x_eu, t_long_eu = float(t_ng[j]), float(X_NGUYEN[j]), float(t_ng[j])
        else:
            i_eu = int(np.argmin(np.abs(X_LUOI - eu["x1_eutectic"])))
            t_eu, x_eu, t_long_eu = float(eu["te_eutectic"]), float(eu["x1_eutectic"]), float(t_luoi[i_eu])
        d = {"T_eu_K": t_eu, "x1_eu": x_eu, "eu_tai_ti_le_nguyen": nguyen,
             "eu_o_bien": cuc_tieu_khong_la_cong_tinh(eu["cuc_tieu_o_bien"], x_eu, nguyen),      # 12/10/2026: thêm ngoài 1:6 đến 6:1
             "T_long_eu_K": t_long_eu, "_t_luoi": t_luoi}
        for a_, b_ in TI_LE_UNG_VIEN:
            d["T_long_%d_%d_K" % (a_, b_)] = float(t_ng[X_NGUYEN.index(a_ / (a_ + b_))])
        ra.append(d)
    return pd.DataFrame(ra), meta


def trang_thai(T_dung: float, t_long: float, bien: float) -> str:
    """Đúng luật tinh_chat: lỏng nếu T ≥ T hoá lỏng; gần ranh giới nếu trong biên RMSE; còn lại có thể rắn."""
    if T_dung >= t_long:
        return "long"
    if T_dung >= t_long - bien:
        return "gan_ranh_gioi"
    return "co_the_ran"


_BIEN_CAP: Dict[tuple, float] = {}
_CO_DH_CHAT: Dict[str, bool] = {}        # 16/12/2026 (soát F5): InChIKey chất mang Tₘ dự đoán → có ΔHfus trong bảng Tₘ hay không

# Khoá vân tay phải trùng hiện hành thì mới xếp hạng lại một lượt đã chạy (soát F2: thêm nguồn Tₘ và băm hai tệp Tₘ dự đoán).
KHOA_VAN_TAY_XEP_LAI = ("kho", "mo_hinh", "mien", "ma_phu", "tm_ung_vien", "nguon_tm", "tm_du_doan", "bien_tm_du_doan")


def _van_tay_tm_hien_hanh() -> dict:
    co = GM.nguon_tm() == "co_du_doan"
    return {"nguon_tm": GM.nguon_tm(), "tm_du_doan": _bam_tep(GM.f_tm_du_doan()) if co else "khong_dung",
            "tm_du_doan_tang1": (_bam_tep(GM.F_TM_DU_DOAN_TANG1) if co and GM.che_do_kho() == "ba_tang"
                                 and GM.F_TM_DU_DOAN_TANG1.exists() else "khong_dung"),
            "bien_tm_du_doan": _bam_tep(BT.F_BIEN) if co else "khong_dung"}


def _van_tay_tm_khop(vt: dict) -> bool:
    """Lượt đã chạy dùng đúng nguồn Tₘ và đúng hai tệp Tₘ dự đoán, tệp biên của tiến trình này (soát F2, 16/12/2026)."""
    return isinstance(vt, dict) and all(vt.get(k) == v for k, v in _van_tay_tm_hien_hanh().items())


def so_tm_du_doan_cap(kho, ia: int, ib: int) -> int:
    """Số cấu tử của cặp mang Tₘ dự đoán (16/12/2026)."""
    return int(bool(kho.at[ia, "tm_du_doan"])) + int(bool(kho.at[ib, "tm_du_doan"]))


def loai_tm_cap(kho, ia: int, ib: int) -> str:
    return BT.loai_tm(so_tm_du_doan_cap(kho, ia, ib))


def bien_cap(kho, ia: int, ib: int) -> float:
    """Biên lỏng (K) của cặp, đúng tinh_chat.bien_te_k: 0 cấu tử Tₘ dự đoán thì biên hiện hành, 1 thì theo ΔHfus thật của chất đó có
    hay không, 2 thì biên mỗi cấu tử (THIET_KE.md mục 5.4). Nhớ đệm theo cặp InChIKey."""
    from nades_agent.tinh_chat import bien_te_k
    du = [i for i in (ia, ib) if bool(kho.at[i, "tm_du_doan"])]
    k = (len(du), str(kho.at[du[0], "inchikey"]) if len(du) == 1 else "")
    if k not in _BIEN_CAP:
        _BIEN_CAP[k] = bien_te_k(len(du), co_dh_cap(kho, ia, ib))
    return _BIEN_CAP[k]


def co_dh_cap(kho, ia: int, ib: int) -> bool:
    """Đúng MỘT cấu tử mang Tₘ dự đoán và cấu tử đó có ΔHfus trong bảng Tₘ (chọn biên mot_cau_tu_co_dh)."""
    du = [i for i in (ia, ib) if bool(kho.at[i, "tm_du_doan"])]
    return len(du) == 1 and _co_dh_chat(kho, du[0])


def _noi_cap_vec(kho, ia, ib) -> np.ndarray:
    """Phần nới (K) của nhiều cặp một lượt, bằng vectơ (soát F5, 16/12/2026): 0 khi không cấu tử nào mang Tₘ dự đoán, biên một cấu tử
    (theo ΔHfus của chất đó) khi một, biên mỗi cấu tử khi hai. Đúng bien_cap từng cặp."""
    from nades_agent.tinh_chat import bien_te_k
    if not kho.index.equals(pd.RangeIndex(len(kho))):
        raise ValueError("_noi_cap_vec cần kho đánh chỉ số 0..n-1 (chỉ số nhãn trùng vị trí)")
    ia, ib = np.asarray(ia, dtype=int), np.asarray(ib, dtype=int)
    td = kho["tm_du_doan"].astype(bool).to_numpy()
    b1 = np.zeros(len(kho))
    for i in np.flatnonzero(td):
        b1[i] = bien_te_k(1, _co_dh_chat(kho, int(i)))
    ta, tb = td[ia], td[ib]
    ra = np.zeros(len(ia))
    mot = ta ^ tb
    ra[mot] = np.where(ta[mot], b1[ia[mot]], b1[ib[mot]])
    hai = ta & tb
    if hai.any():
        ra[hai] = bien_te_k(2, False)
    return ra


def _co_dh_chat(kho, i: int) -> bool:
    """Chất i (mang Tₘ dự đoán) có ΔHfus trong bảng Tₘ hay không, nhớ đệm theo InChIKey."""
    from nades_agent.tinh_chat import _tm_hm
    ik = str(kho.at[i, "inchikey"])
    if ik not in _CO_DH_CHAT:
        _CO_DH_CHAT[ik] = _tm_hm(kho.loc[i].to_dict())[1] is not None
    return _CO_DH_CHAT[ik]


def _bien_tm_du_doan_ts():
    """Ba biên lỏng của cặp dùng Tₘ dự đoán, ghi vào tham số lượt (16/12/2026). Chế độ thuc_nghiem thì "khong_dung"."""
    if GM.nguon_tm() != "co_du_doan":
        return "khong_dung"
    if BT.chon(1, True) is None:
        raise FileNotFoundError("thiếu %s: chưa có biên cho cặp dùng Tₘ dự đoán" % BT.F_BIEN)
    return {"mot_cau_tu_co_dh": BT.chon(1, True)["bien_K"], "mot_cau_tu_khong_dh": BT.chon(1, False)["bien_K"],
            "moi_cau_tu": BT.chon(2, False)["bien_K"]}


def _cot_tm_cap(kho, ia: int, ib: int) -> dict:
    """Cột loại Tₘ, biên lỏng của cặp cho bảng ứng viên (16/12/2026, "Gộp một bảng, có ký hiệu")."""
    so = so_tm_du_doan_cap(kho, ia, ib)
    return {"tang_hba": int(kho.at[ia, "tang"]), "tang_hbd": int(kho.at[ib, "tang"]),     # 17/12/2026 (v1.9): tầng kho của hai cấu tử
            "loai_tm": BT.loai_tm(so), "bien_te_K": round(bien_cap(kho, ia, ib), 6),
            "r2_thuc_dung_tm": (round(float(BT.chon(so, co_dh_cap(kho, ia, ib))["r2_thuc_dung"]), 6) if so else None)}


def _nhan_ti_le(x1: float) -> str:
    for a_, b_ in TI_LE_UNG_VIEN:
        if abs(x1 - a_ / (a_ + b_)) < 1e-9:
            return "%d:%d" % (a_, b_)
    fr = Fraction(x1).limit_denominator(20)
    return ("cộng tinh %d:%d" % (fr.numerator, fr.denominator - fr.numerator)) if fr.denominator > fr.numerator \
        else "cộng tinh x1=%.2f" % x1     # 07/10/2026: nhãn hiện cho người dùng theo thuật ngữ chuẩn (trước: "eutectic …")


# ───────────────────────────── cặp đã có số đo ─────────────────────────────
def _cap_da_do() -> set:
    s = set()
    for n in ("te", "co2", "visc", "cond"):
        d = DH.tham_chieu(n)
        for a, b in d[["id_vai_tro_1", "id_vai_tro_2"]].dropna().astype(str).itertuples(index=False):
            s.add(frozenset((a, b)))
    return s


# ───────────────────────────── ③④ η và mục tiêu cho danh sách (cặp, tỉ lệ) ─────────────────────────────
def _danh_gia(kho, mien, da_do, cac: List[tuple], huong: str, T_dung: float, eta_max: float, P_bar: float, bien: float,
              meta_te) -> List[dict]:
    """cac: [(ia, ib, x1, T hoá lỏng, nguồn T)]. Chỉ tỉ lệ LỎNG ở T dùng đi tiếp; η ≤ ngưỡng mới dự đoán mục tiêu."""
    nhanh_muc = HUONG[huong][0]
    long_ = [c for c in cac if trang_thai(T_dung, c[3], bien) == "long"]
    if not long_:
        return []
    L = _TenSmiles(kho)
    eta, _, meta_eta = du_doan_lo("visc", [_he(L[c[0]], L[c[1]], c[2], T_dung) for c in long_])
    qua = [(c, e) for c, e in zip(long_, eta) if e <= eta_max]
    if not qua:
        return []
    ds = [_he(L[c[0]], L[c[1]], c[2], T_dung, P_bar if huong == "co2" else None) for c, _ in qua]
    muc, muc_hoc, meta_muc = du_doan_lo(nhanh_muc, ds)
    muc_ben = du_doan_lo(nhanh_muc, [dict(h, P=P_DOI_CHIEU) for h in ds])[0] if huong == "co2" else [None] * len(qua)
    ra = []
    for (c, e), m, mh, mb in zip(qua, muc, muc_hoc, muc_ben):
        ia, ib = int(c[0]), int(c[1])
        mi = {n: mien.kiem(n, ia, ib, T_dung if n != "te" else T_TE, P_bar if n == "co2" else None, x1=float(c[2]))
              for n in ("te", "visc", nhanh_muc)}
        q90 = mi[nhanh_muc]["q90_thang_hoc"]
        kh90 = DH.doi_nguoc_don_vi(nhanh_muc, np.array([mh - q90, mh + q90])) if q90 is not None else None
        ra.append({"i_hba": ia, "i_hbd": ib, "hba": kho.at[ia, "ten"], "hbd": kho.at[ib, "ten"],
                   "ti_le": _nhan_ti_le(float(c[2])), "x1_hba": round(float(c[2]), 4),
                   "T_hoa_long_K": round(float(c[3]), 2), "nguon_T": c[4],
                   "eta_mPas": round(float(e), 3), "muc_tieu": float(m),
                   "muc_tieu_doi_chieu": (float(mb) if mb is not None else None),
                   "khoang_90_lo": (float(kh90[0]) if kh90 is not None else None),
                   "khoang_90_hi": (float(kh90[1]) if kh90 is not None else None),
                   "mien_te": mi["te"]["muc"], "mien_visc": mi["visc"]["muc"], "mien_muc_tieu": mi[nhanh_muc]["muc"],
                   "mien_chung": _muc_xau_nhat([mi[n]["muc"] for n in mi]),
                   "ly_do_mien": " | ".join(sorted({x for n in mi for x in mi[n]["ly_do"]})),
                   "do_giong_he": min(mi[n]["do_giong_he"] for n in mi),
                   "cap_da_co_so_do": frozenset((kho.at[ia, "khoa"], kho.at[ib, "khoa"])) in da_do,
                   "mo_hinh_tam": bool((meta_te or {}).get("tam") or meta_eta["tam"] or meta_muc["tam"]),
                   **_cot_tm_cap(kho, ia, ib)})
    return ra


# ───────────────────────────── chạy ─────────────────────────────
def chay(huong: str = "dien_ly", T_dung: Optional[float] = None, eta_max: float = 100.0, P_bar: Optional[float] = None,
         gioi_han_cap: Optional[int] = None, hat_giong_mau: int = 0, trung_tinh_doi: bool = False, top_n: int = 50,
         top_k_eutectic: Optional[int] = None, manh: int = 2000, in_ra=print) -> dict:
    """Quét theo mảnh, lưu sau mỗi mảnh (nối tiếp được). Tỉ lệ ứng viên trong vòng quét: 1:1, 1:2, 1:3, 1:4 (T hoá lỏng lấy
    ĐÚNG từ lưới thô, cùng số thực với công cụ Tính chất) và tỉ lệ cộng tinh dự đoán.
    11/10/2026 (tác giả đồng ý, soát lượt 7): top_k_eutectic=None (mặc định) tính điểm cộng tinh (`te_tinh`, ~114 dự đoán mỗi cặp) cho MỌI
    cặp qua lọc thô ngay trong mảnh và xét tỉ lệ cộng tinh như một tỉ lệ ứng viên nữa, đúng cách chế độ quanh một chất; sau khi bảng
    chính chỉ còn chất nhận mang điện (16.896 cặp đủ Tm) chi phí còn dưới 2 triệu dự đoán. Đặt số K thì làm theo cách cũ (trước
    11/10, K = 500): chỉ K cặp đầu bảng (sau khi đã lỏng ở 1:1…1:4, đạt η, trong miền) được tính điểm cộng tinh rồi xếp hạng lại.
    11/10/2026 (soát lượt 8): cả hai cách đều KHÔNG thêm tỉ lệ cộng tinh khi cực tiểu ở biên lưới (`eu_o_bien`); `manh` vào vân tay;
    mỗi mảnh ghi `dem_<s>.json` (qua_loc_tho, cap_long_o_T_dung), tóm tắt cộng lại thành so_cap_qua_loc_tho, so_cap_long_o_T_dung
    (mảnh cũ thiếu tệp đếm thì hai khoá là None)."""
    if huong not in HUONG:
        raise ValueError("hướng phải là %s" % list(HUONG))
    can_bang_t_soi()
    T_dung = T_MAC_DINH[huong] if T_dung is None else T_dung
    P_bar = P_MAC_DINH.get(huong, 5.0) if P_bar is None else P_bar
    nhanh_muc, ten_muc, don_vi_muc = HUONG[huong]
    from nades_agent.tinh_chat import bien_te_k
    bien = bien_te_k()
    t0 = time.time()
    kho = dung_kho()
    can_ghs_du(kho)                      # 16/12/2026 (soát F1)
    cap_all = dung_cap(kho, trung_tinh_doi)
    cap = cap_all
    if gioi_han_cap and gioi_han_cap < len(cap_all):
        cap = cap_all.sample(n=gioi_han_cap, random_state=hat_giong_mau).sort_values(["i_hba", "i_hbd"]).reset_index(drop=True)
    cap, cap_thieu = tach_thieu_tm(kho, cap)                     # 08/10/2026: chỉ cặp đủ Tm cả hai chất được dự đoán, xếp hạng
    eta_luu = max(eta_max, ETA_LUU)
    tham_so = {"huong": huong, "T_dung": T_dung, "eta_luu": eta_luu, "P_bar": P_bar if huong == "co2" else None,
               "trung_tinh_doi": trung_tinh_doi, "gioi_han_cap": gioi_han_cap, "hat_giong_mau": hat_giong_mau,
               "nguong_tho_K": NGUONG_THO_K, "bien_te_K": bien, "top_k_eutectic": top_k_eutectic, "chi_cap_du_tm": True,
               "bien_tm_du_doan_K": _bien_tm_du_doan_ts(),
               "manh": manh}                                 # 11/10/2026 (soát lượt 8): tên mảnh theo chỉ số đầu → manh phải vào vân tay
    vt = van_tay(kho, tham_so, ["te", "visc", nhanh_muc])
    thu_muc = THU_MUC_KQ / ("%s_%.0fK_%s" % (huong, T_dung, vt["bam"]))
    (thu_muc / "manh").mkdir(parents=True, exist_ok=True)
    (thu_muc / "VAN_TAY.json").write_text(json.dumps(vt, ensure_ascii=False, indent=1), encoding="utf-8")
    kho.to_csv(thu_muc / "KHO_CAU_TU.csv", index=False)
    _ghi_thieu_tm(kho, cap_thieu, thu_muc / "THIEU_TM.csv")
    in_ra("kho %d chất (HBA mang điện %d · trung tính %d · có Tm %d) · %d cặp khả dĩ · chạy %d cặp đủ Tm (%d cặp thiếu Tm ghi"
          " THIEU_TM.csv, không xếp hạng) · vân tay %s"           # 11/10/2026 (soát lượt 8): bảng chính chỉ dùng HBA mang điện
          % (len(kho), int((kho["vai_hba"] & kho["mang_dien"]).sum()), int((~kho["mang_dien"]).sum()), int(kho["co_tm"].sum()),
             len(cap_all), len(cap), len(cap_thieu), vt["bam"]))
    if huong == "co2" and T_dung > 348.23:
        in_ra("⚠ T dùng %.2f K > 348,23 K (trần dữ liệu CO₂): mọi ứng viên sẽ ngoài miền CO₂" % T_dung)
    mien = Mien(kho)
    da_do = _cap_da_do()
    meta_te0 = {"tam": bool(GM.nap("te").get("tam"))}
    cac_manh, dem_manh = [], []
    for s in range(0, len(cap), manh):
        f = thu_muc / "manh" / ("manh_%06d.csv" % s)
        f_dem = thu_muc / "manh" / ("dem_%06d.json" % s)          # 11/10/2026 (soát lượt 8 B03): số cặp của bước lọc thô và bước lỏng
        if f.exists():
            cac_manh.append(_doc_manh(f))
            dem_manh.append(json.loads(f_dem.read_text(encoding="utf-8")) if f_dem.exists() else None)
            continue
        c = cap.iloc[s:s + manh].reset_index(drop=True)
        Y = te_tho(kho, c)                                       # ① T hoá lỏng trên lưới thô
        qua = [k for k in range(len(c)) if Y[k].min() <= T_dung + NGUONG_THO_K]
        cac = []
        for k in qua:
            for j, (a_, b_) in zip(I_UNG_VIEN_THO, TI_LE_UNG_VIEN):
                cac.append((int(c.at[k, "i_hba"]), int(c.at[k, "i_hbd"]), a_ / (a_ + b_), float(Y[k, j]), "du_doan"))
        te = None
        if top_k_eutectic is None and qua:                       # ②' điểm cộng tinh cho MỌI cặp qua lọc thô (11/10/2026)
            cq = c.iloc[qua].reset_index(drop=True)
            te, _ = te_tinh(kho, cq)
            te = pd.concat([cq, te.drop(columns="_t_luoi")], axis=1)
            # 11/10/2026 (soát lượt 8 B04): cực tiểu ở biên lưới không phải điểm cộng tinh (cùng luật tiêu chí Tₑ của chế độ quanh một
            # chất) → không thêm tỉ lệ đó làm ứng viên; T_eu_K, eu_o_bien vẫn ghi vào mảnh
            cac += [(int(r["i_hba"]), int(r["i_hbd"]), float(r["x1_eu"]), float(r["T_long_eu_K"]), "du_doan_eutectic")
                    for _, r in te.iterrows() if not bool(r["eu_o_bien"])
                    and not any(abs(r["x1_eu"] - a_ / (a_ + b_)) < 1e-9 for a_, b_ in TI_LE_UNG_VIEN)]
        dem = {"so_cap": int(len(c)), "qua_loc_tho": int(len(qua)),       # đếm SAU khi đã thêm dòng tỉ lệ cộng tinh
               "cap_long_o_T_dung": int(len({(c_[0], c_[1]) for c_ in cac if trang_thai(T_dung, c_[3], bien) == "long"}))}
        df = pd.DataFrame(_danh_gia(kho, mien, da_do, cac, huong, T_dung, eta_luu, P_bar, bien, meta_te0))
        if te is not None and len(df):
            df = df.merge(te[["i_hba", "i_hbd", "T_eu_K", "x1_eu", "eu_o_bien"]], on=["i_hba", "i_hbd"], how="left")
        _ghi_thay(f_dem, json.dumps(dem))                         # tệp đếm ghi TRƯỚC mảnh: có mảnh thì có tệp đếm
        tam = f.with_suffix(".tmp")
        df.to_csv(tam, index=False)
        tam.replace(f)
        cac_manh.append(df)
        dem_manh.append(dem)
        in_ra("  mảnh %d–%d: %d dòng (cặp × tỉ lệ) đạt lỏng và η ≤ %.0f · %.0f s"
              % (s, s + len(c) - 1, len(df), eta_luu, time.time() - t0))
    tat_ca = pd.concat([m for m in cac_manh if len(m)], ignore_index=True) if any(len(m) for m in cac_manh) else pd.DataFrame()
    if len(tat_ca):
        tat_ca = tat_ca[tat_ca["eta_mPas"] <= eta_max].reset_index(drop=True)      # ngưỡng η của LẦN XẾP HẠNG này
    # ②' (cách cũ, chỉ khi đặt top_k_eutectic) điểm cộng tinh cho top K cặp: báo T_eu, x_eu và xét thêm tỉ lệ cộng tinh
    if len(tat_ca) and top_k_eutectic is not None:
        # 07/10/2026: chọn K cặp đầu theo ĐÚNG cách xếp hạng cuối (_xep_cap), không theo mục tiêu cao nhất
        dau = _xep_cap(tat_ca[tat_ca["mien_chung"] != "ngoai_mien"]).head(top_k_eutectic)[["i_hba", "i_hbd"]].reset_index(drop=True)
        if len(dau):
            te, meta_te = te_tinh(kho, dau)
            te = pd.concat([dau, te.drop(columns="_t_luoi")], axis=1)
            them = [(int(r["i_hba"]), int(r["i_hbd"]), float(r["x1_eu"]), float(r["T_long_eu_K"]), "du_doan_eutectic")
                    for _, r in te.iterrows()
                    if not bool(r["eu_o_bien"])                  # 11/10/2026 (soát lượt 8 B04): cực tiểu ở biên lưới thì không thêm
                    and not any(abs(r["x1_eu"] - a_ / (a_ + b_)) < 1e-9 for a_, b_ in TI_LE_UNG_VIEN)]
            moi = pd.DataFrame(_danh_gia(kho, mien, da_do, them, huong, T_dung, eta_max, P_bar, bien, meta_te))
            tat_ca = pd.concat([tat_ca] + ([moi] if len(moi) else []), ignore_index=True)
            tat_ca = tat_ca.merge(te[["i_hba", "i_hbd", "T_eu_K", "x1_eu", "eu_o_bien"]], on=["i_hba", "i_hbd"], how="left")
            in_ra("  điểm cộng tinh cho %d cặp đầu bảng: thêm %d dòng tỉ lệ cộng tinh đạt" % (len(dau), len(moi)))
    du_dem = all(x is not None for x in dem_manh)            # mảnh cũ (trước 11/10 soát lượt 8) không có tệp đếm → None, không lỗi
    return _xep_hang(kho, tat_ca, thu_muc, vt, huong, ten_muc, don_vi_muc, T_dung, eta_max, P_bar, top_n, len(cap),
                     len(cap_all), time.time() - t0, in_ra,
                     bo_sung={"so_cap_thieu_tm_khong_xep_hang": int(len(cap_thieu)), "tep_thieu_tm": "THIEU_TM.csv",
                              "so_cap_qua_loc_tho": sum(x["qua_loc_tho"] for x in dem_manh) if du_dem else None,
                              "so_cap_long_o_T_dung": sum(x["cap_long_o_T_dung"] for x in dem_manh) if du_dem else None})


def _doc_manh(f: Path) -> pd.DataFrame:
    """Đọc lại một mảnh đã xong; mảnh không có dòng nào đạt (tệp gần rỗng) thành bảng rỗng.
    12/10/2026: float_precision="round_trip" để số đọc lại TRÙNG TỪNG BIT số đã ghi (bộ đọc mặc định có thể lệch 1 ulp, kiem_sang_loc_gia
    phép 3 bắt được T_eu_K lệch 2,8e-14 K giữa lượt chạy liền và lượt nối tiếp)."""
    try:
        return pd.read_csv(f, float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _bo_te_o_bien(df: pd.DataFrame) -> pd.DataFrame:
    """11/10/2026 (soát lượt 8, Claude chính chọn cách a): cực tiểu ở biên khoảng quét không phải điểm cộng tinh nên không báo T_eu_K:
    dòng có eu_o_bien để trống T_eu_K, x1_eu trong bảng xuất ra (XEP_HANG, TOP, TOP_THEO_HO, NGOAI_MIEN) và kết quả trả
    (`tra_ket_qua`). Mảnh nội bộ giữ nguyên số để kiểm; cột eu_o_bien giữ lại trong tệp (không nằm trong COT_DE_XUAT)."""
    if not len(df) or "eu_o_bien" not in df.columns:
        return df
    m = df["eu_o_bien"].astype(str).str.strip().str.lower().eq("true").to_numpy()
    if not m.any():
        return df
    df = df.copy()
    for c in ("T_eu_K", "x1_eu"):
        if c in df.columns:
            df[c] = df[c].astype(float)
            df.loc[m, c] = np.nan
    return df


def _ghi_thay(f: Path, chu: str) -> None:
    """Ghi tệp .tmp rồi thay (như mảnh), để tệp dở dang không bao giờ mang tên chính thức."""
    tam = f.with_suffix(".tmp")
    tam.write_text(chu, encoding="utf-8")
    tam.replace(f)


def _pareto(eta: np.ndarray, muc: np.ndarray) -> np.ndarray:
    """Hạng Pareto (1 = không bị trội): η càng thấp càng tốt, mục tiêu càng cao càng tốt. j trội i khi η_j ≤ η_i, mục tiêu_j ≥
    mục tiêu_i và hơn hẳn ở ít nhất một mặt; hai điểm trùng hệt không trội nhau. Hạng = 1 + hạng lớn nhất trong các điểm trội nó.
    07/10/2026: thay vòng lặp O(n²) mỗi lớp bằng quét một lượt O(n log n) (xếp hạng nay trên từng (cặp, tỉ lệ), nhiều dòng hơn);
    kết quả trùng bản cũ, phép kiểm 9 của kiem_thu/kiem_sang_loc.py so với cách đếm vét cạn."""
    from bisect import bisect_right
    n = len(eta)
    hang = np.zeros(n, int)
    thu_tu = np.lexsort((-np.asarray(muc, float), np.asarray(eta, float)))   # η tăng, cùng η thì mục tiêu giảm
    am_max = []          # am_max[k] = −(mục tiêu lớn nhất của các điểm hạng k+1 đã duyệt); không giảm theo k
    truoc = None
    for i in thu_tu:
        e, m = float(eta[i]), float(muc[i])
        if truoc is not None and e == truoc[0] and m == truoc[1]:
            hang[i] = truoc[2]           # trùng hệt điểm trước: cùng tập điểm trội, cùng hạng
            continue
        # mọi điểm đã duyệt có η ≤ e (cùng η thì mục tiêu lớn hơn hẳn) → trội i khi mục tiêu ≥ m
        k = bisect_right(am_max, -m)     # số lớp có điểm mục tiêu ≥ m
        if k == len(am_max):
            am_max.append(-m)
        else:
            am_max[k] = -m
        hang[i] = k + 1
        truoc = (e, m, k + 1)
    return hang


def _xep_cap(df: pd.DataFrame) -> pd.DataFrame:
    """đã duyệt 07/10/2026: xếp Pareto trên MỌI dòng (cặp, tỉ lệ), rồi mỗi cặp giữ tỉ lệ có hạng tốt nhất (cùng hạng thì mục tiêu
    cao hơn, rồi η thấp hơn). Thứ tự trả về là thứ tự đề xuất: hạng Pareto tăng, trong cùng hạng mục tiêu giảm.
    Trước 07/10: mỗi cặp lấy tỉ lệ có mục tiêu cao nhất RỒI mới xếp Pareto, nên một tỉ lệ khác của cùng cặp ít nhớt hơn nhiều mà mục
    tiêu chỉ thấp hơn chút không bao giờ được xét."""
    if not len(df):
        return df.assign(hang_pareto=pd.Series(dtype=int)).reset_index(drop=True)
    d = df.reset_index(drop=True).copy()
    d["hang_pareto_theo_dong"] = _pareto(d["eta_mPas"].to_numpy(float), d["muc_tieu"].to_numpy(float))
    d = d.sort_values(["hang_pareto_theo_dong", "muc_tieu", "eta_mPas"], ascending=[True, False, True], kind="mergesort")
    d = d.drop_duplicates(["i_hba", "i_hbd"]).reset_index(drop=True)
    # hạng theo dòng nhảy cóc sau khi mỗi cặp giữ một dòng (lớp chỉ gồm tỉ lệ bị bỏ thì không còn) → đánh số lại liên tiếp để đọc;
    # hạng 1 không đổi (cặp có một tỉ lệ không bị (cặp, tỉ lệ) nào trội), thứ tự không đổi
    d["hang_pareto"] = d["hang_pareto_theo_dong"].rank(method="dense").astype(int)
    return d


# 19/10/2026 (quyết định của đề tài, loại cả cặp, áp cả chế độ toàn kho lẫn quanh một chất): trước đó Pareto xếp trên MỌI
#   dòng rồi mới kiểm quy luật vật lý theo thứ hạng, nên cặp vi phạm vẫn trội và đẩy cặp hợp lệ xuống hạng sau (lượt v1.7 CO₂ 40 °C:
#   choline bromide với N-methyldiethanolamine, độ tan CO₂ tăng theo T, đẩy dimethyl-di(2-hydroxyethyl)ammonium chloride với
#   N-methyldiethanolamine cộng tinh 1:6 xuống hạng 2). Nay cặp vi phạm ở tỉ lệ được chọn bị bỏ khỏi MỌI tỉ lệ rồi xếp Pareto lại.
LUAT_XEP_HANG = ("Pareto xếp lại sau kiểm quy luật vật lý (19/10/2026): cặp vi phạm ở tỉ lệ được chọn bị bỏ khỏi mọi tỉ lệ, các cặp "
                 "còn lại được xếp Pareto lại, lặp tới khi mọi ứng viên trong danh sách đề xuất đều đã qua kiểm")


def xep_loai_vat_ly(df: pd.DataFrame, kiem, top_n: int, khoa_ho=None, xet_toi_da: Optional[int] = None,
                    xet_ho_toi_da: Optional[int] = None) -> dict:
    """Xếp Pareto (`_xep_cap`) rồi kiểm quy luật vật lý theo thứ hạng; gặp cặp vi phạm thì bỏ CẢ CẶP (mọi tỉ lệ) khỏi bảng và xếp lại,
    lặp tới khi một vòng không còn phát hiện cặp vi phạm mới. Mỗi vòng duyệt tối đa `xet_toi_da` (mặc định 10 × top_n) dòng cho danh
    sách đầu bảng, và nếu có `khoa_ho` (hàm dòng → tổ hợp họ) thì duyệt tiếp danh sách theo họ: mỗi tổ hợp họ giữ dòng đầu tiên đã qua
    kiểm, xét tối đa `xet_ho_toi_da` (mặc định 20 × top_n) tổ hợp. `kiem(dòng)` trả (chuỗi vi phạm làm loại, chuỗi cờ); mỗi (cặp, tỉ lệ)
    chỉ kiểm một lần. Trả dict: xep_hang_dau (bảng xếp trước kiểm), xep_hang (bảng cuối, đã bỏ cặp vi phạm), dat, dat_ho, vi_pham (danh
    sách dict có vat_ly, co_vat_ly, tim_thay_o, vong), so_vong, so_kiem."""
    xet_toi_da = 10 * top_n if xet_toi_da is None else xet_toi_da
    xet_ho_toi_da = 20 * top_n if xet_ho_toi_da is None else xet_ho_toi_da
    df = df.reset_index(drop=True)
    cap_dong = list(zip(df["i_hba"].astype(int), df["i_hbd"].astype(int))) if len(df) else []
    da_kiem, loai, vong, dau = {}, {}, 0, None

    def _kiem(r):
        k = (int(r["i_hba"]), int(r["i_hbd"]), round(float(r["x1_hba"]), 9))
        if k not in da_kiem:
            da_kiem[k] = kiem(r)
        return da_kiem[k]

    while True:
        vong += 1
        xh = _xep_cap(df[np.array([k not in loai for k in cap_dong], bool)] if loai else df)
        if dau is None:
            dau = xh
        moi = False
        dat = []
        for _, r in xh.head(xet_toi_da).iterrows():
            vp, co = _kiem(r)
            if vp:
                loai[(int(r["i_hba"]), int(r["i_hbd"]))] = dict(r, vat_ly=vp, co_vat_ly=co, tim_thay_o="danh_sach_dau", vong=vong)
                moi = True
                continue
            dat.append(dict(r, vat_ly=vp, co_vat_ly=co))
            if len(dat) >= top_n:
                break
        dat_ho = []
        if khoa_ho is not None and not moi:          # danh sách đầu bảng đã ổn định mới lập danh sách theo họ
            ho_da_co, n_xet = set(), 0
            for _, r in xh.iterrows():
                k = khoa_ho(r)
                if k in ho_da_co:
                    continue
                n_xet += 1
                vp, co = _kiem(r)
                if vp:
                    loai[(int(r["i_hba"]), int(r["i_hbd"]))] = dict(r, vat_ly=vp, co_vat_ly=co, tim_thay_o="danh_sach_theo_ho",
                                                                    vong=vong)
                    moi = True
                else:
                    ho_da_co.add(k)
                    dat_ho.append(dict(r, vat_ly=vp, co_vat_ly=co))
                if len(dat_ho) >= top_n or n_xet >= xet_ho_toi_da:
                    break
        if not moi:
            return {"xep_hang_dau": dau, "xep_hang": xh, "dat": dat, "dat_ho": dat_ho, "vi_pham": list(loai.values()),
                    "so_vong": vong, "so_kiem": len(da_kiem)}


def _sap_cot(df: pd.DataFrame, thu_tu: List[str]) -> pd.DataFrame:
    """Đặt các cột của `thu_tu` (có trong bảng) lên trước theo đúng thứ tự đó, các cột còn lại giữ thứ tự cũ phía sau."""
    if not len(df.columns):
        return df
    dau = [c for c in thu_tu if c in df.columns]
    return df[dau + [c for c in df.columns if c not in dau]]


def _xep_hang(kho, tat_ca, thu_muc, vt, huong, ten_muc, don_vi_muc, T_dung, eta_max, P_bar, top_n, n_cap, n_cap_all, giay,
              in_ra, tien_to: str = "", bo_sung: Optional[dict] = None) -> dict:
    tom = {"huong": huong, "tinh_chat_muc_tieu": ten_muc, "don_vi": don_vi_muc, "T_dung_K": T_dung, "eta_max_mPas": eta_max,
           "P_bar": P_bar if huong == "co2" else None, "so_cap_chay": n_cap, "so_cap_kha_di": n_cap_all, "giay": round(giay, 1),
           "van_tay": vt["bam"], "thu_muc": str(thu_muc), "mo_hinh_tam": bool(len(tat_ca) and tat_ca["mo_hinh_tam"].any())}
    tom.update(bo_sung or {})
    tat_ca = _bo_te_o_bien(tat_ca)     # 11/10/2026 (soát lượt 8): cực tiểu ở biên không phải điểm cộng tinh nên không báo T_eu_K
    if not len(tat_ca):
        tom["so_cap_dat"] = 0
        (thu_muc / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))).write_text(json.dumps(tom, ensure_ascii=False, indent=1), encoding="utf-8")
        return tom
    # mỗi cặp một dòng. Trong miền hoặc cẩn trọng: Pareto trên từng (cặp, tỉ lệ), giữ tỉ lệ có hạng tốt nhất (_xep_cap, 07/10/2026).
    # Ngoài miền: không xếp hạng, giữ tỉ lệ có mục tiêu cao nhất để tra cứu.
    so_cap_dat = int(len(tat_ca[["i_hba", "i_hbd"]].drop_duplicates()))
    trong_dong = tat_ca[tat_ca["mien_chung"] != "ngoai_mien"].reset_index(drop=True)
    ngoai = (tat_ca[tat_ca["mien_chung"] == "ngoai_mien"].sort_values("muc_tieu", ascending=False, kind="mergesort")
             .drop_duplicates(["i_hba", "i_hbd"]).reset_index(drop=True))
    if "ho_hoa_hoc" not in kho.columns:            # 08/10/2026: họ hoá học (src/common/chem_family) cho danh sách theo họ
        from src.common.chem_family import classify_family
        kho["ho_hoa_hoc"] = [classify_family(x) for x in kho["smiles"]]
    # 19/10/2026: cột kho và long_o_298K gắn vào từng (cặp, tỉ lệ) TRƯỚC khi xếp hạng, vì danh sách theo họ nay nằm trong vòng xếp lại;
    #   thứ tự cột của bảng xuất giữ như trước (`_sap_cot`)
    cot_goc = list(tat_ca.columns)
    for cot in ("so_loai_cay_vn", "ho_thuc_vat", "nguon", "nhanh_du_lieu", "smiles", "co_tm", "ho_hoa_hoc",
                "tm_du_doan"):                                   # 16/12/2026: tm_du_doan_hba, tm_du_doan_hbd
        for vai in ("hba", "hbd"):
            for d in (trong_dong, ngoai):
                if len(d):
                    d["%s_%s" % (cot, vai)] = kho.loc[d["i_%s" % vai].to_numpy(), cot].to_numpy()
    if T_dung > T_PHONG:          # 08/10/2026: lượt ở trên nhiệt độ phòng (CO₂ 40 °C) ghi kèm hỗn hợp còn lỏng khi để ở 25 °C không
        for d in (trong_dong, ngoai):
            if len(d):
                d["long_o_298K"] = d["T_hoa_long_K"].to_numpy(float) <= T_PHONG
    thu_tu_cot = cot_goc + ["hang_pareto_theo_dong", "hang_pareto"] + [c for c in trong_dong.columns if c not in cot_goc]
    # ⑥ kiểm vật lý theo thứ hạng tới khi đủ top N cặp ĐẠT (xét tối đa 10 × N dòng mỗi vòng); cặp vi phạm ghi tệp riêng, không vào đề
    #   xuất. 08/10/2026 (đã duyệt): đường lỏng hạ quá giới hạn tập hợp ở đầu giàu một cấu tử (x ≥ 0,9, xa tỉ lệ ứng viên) chỉ GẮN
    #   CỜ (cột co_vat_ly), không loại; vượt Tm cao nhất và sai chiều theo T, P quanh điều kiện dùng vẫn LOẠI (cột vat_ly).
    # 08/10/2026 (tác giả, đề cương Câu hỏi 3 "đa dạng"): danh sách THEO HỌ - theo thứ hạng, mỗi tổ hợp (họ chất nhận, họ chất cho) giữ
    #   ứng viên đầu tiên ĐÃ QUA kiểm vật lý; xét tối đa 20 × N tổ hợp để không quét cả bảng.
    # 19/10/2026 (LUAT_XEP_HANG, `xep_loai_vat_ly`): cặp vi phạm bị bỏ cả cặp rồi xếp Pareto lại, nên không còn đẩy cặp hợp lệ xuống
    #   hạng sau; XEP_HANG_DAY_DU là bảng cuối (đã bỏ mọi cặp vi phạm đã phát hiện, các cặp chưa kiểm vẫn giữ).
    kq = xep_loai_vat_ly(trong_dong, lambda r: _kiem_vat_ly(kho, r, T_dung, huong, P_bar), top_n,
                         khoa_ho=lambda r: (r["ho_hoa_hoc_hba"], r["ho_hoa_hoc_hbd"]))
    dau, trong = kq["xep_hang_dau"], _sap_cot(kq["xep_hang"], thu_tu_cot)
    dat, dat_ho, vi_pham = kq["dat"], kq["dat_ho"], kq["vi_pham"]
    vp_dau = [x for x in vi_pham if x["tim_thay_o"] == "danh_sach_dau"]
    # số đếm TRƯỚC kiểm vật lý (cặp trong miền, còn lỏng ở 25 °C, Spearman 5 bar so với 1 bar) tính trên bảng xếp lần đầu, như trước
    if T_dung > T_PHONG:
        tom["so_cap_long_o_298K"] = int(dau["long_o_298K"].sum()) if len(dau) else 0
    if huong == "co2" and len(dau) > 2:
        from scipy.stats import spearmanr
        tom["P_doi_chieu_bar"] = P_DOI_CHIEU
        tom["do_ben_thu_hang_P_spearman"] = round(float(spearmanr(dau["muc_tieu"], dau["muc_tieu_doi_chieu"]).correlation), 3)
    top = _sap_cot(pd.DataFrame(dat), thu_tu_cot)
    tom.update(_giai_thich_top(top, huong, T_dung, P_bar, thu_muc, tien_to, eta_max))
    if "ho_hoa_hoc_hba" in top.columns:
        tom.update({"so_to_hop_ho_trong_top": int(len(top[["ho_hoa_hoc_hba", "ho_hoa_hoc_hbd"]].drop_duplicates())),
                    "so_ho_chat_nhan_trong_top": int(top["ho_hoa_hoc_hba"].nunique()),
                    "so_ho_chat_cho_trong_top": int(top["ho_hoa_hoc_hbd"].nunique()),
                    "so_to_hop_ho_kha_di": int(len(trong[["ho_hoa_hoc_hba", "ho_hoa_hoc_hbd"]].drop_duplicates())),
                    "so_ung_vien_theo_ho": len(dat_ho)})
    _sap_cot(pd.DataFrame(dat_ho), thu_tu_cot).to_csv(thu_muc / ("%sTOP_THEO_HO_eta%g.csv" % (tien_to, eta_max)), index=False)
    trong.to_csv(thu_muc / ("%sXEP_HANG_DAY_DU_eta%g.csv" % (tien_to, eta_max)), index=False)
    ngoai.to_csv(thu_muc / ("%sNGOAI_MIEN_eta%g.csv" % (tien_to, eta_max)), index=False)
    top.to_csv(thu_muc / ("%sTOP_%d_eta%g.csv" % (tien_to, top_n, eta_max)), index=False)
    _sap_cot(pd.DataFrame(vi_pham), thu_tu_cot).to_csv(thu_muc / ("%sTRAI_VAT_LY_eta%g.csv" % (tien_to, eta_max)), index=False)
    # so_cap_xet_vat_ly, so_cap_trai_vat_ly giữ nghĩa cũ: cặp kiểm ở danh sách đầu bảng; cặp vi phạm chỉ gặp khi lập danh sách theo họ
    #   đếm riêng, TRAI_VAT_LY ghi cả hai (cột tim_thay_o)
    tom.update({"so_cap_xet_vat_ly": len(dat) + len(vp_dau), "so_cap_trai_vat_ly": len(vp_dau), "so_cap_top_dat_vat_ly": len(dat),
                "so_cap_trai_vat_ly_theo_ho": len(vi_pham) - len(vp_dau), "so_cap_bo_vi_trai_vat_ly": len(vi_pham),
                "so_cap_top_co_canh_bao_duong_long": sum(1 for x in dat if x.get("co_vat_ly"))})
    tom.update({"so_cap_dat": so_cap_dat, "so_cap_trong_mien_hoac_can_than": int(len(dau)),
                "so_cap_ngoai_mien": int(len(ngoai)), "so_cap_hang_pareto_1": int((trong.get("hang_pareto") == 1).sum())
                if len(trong) else 0,
                "so_cap_xep_hang": int(len(trong)),
                "so_cap_hang_pareto_1_truoc_kiem_vat_ly": int((dau.get("hang_pareto") == 1).sum()) if len(dau) else 0,
                "luat_xep_hang": LUAT_XEP_HANG, "so_vong_xep_lai": kq["so_vong"], "so_lan_kiem_vat_ly": kq["so_kiem"],
                "ma_xep_hang": _bam_tep(Path(__file__))})
    (thu_muc / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))).write_text(json.dumps(tom, ensure_ascii=False, indent=1), encoding="utf-8")
    in_ra("XONG: %d cặp đạt · %d trong miền hoặc cẩn trọng · %d ngoài miền · thư mục %s"
          % (so_cap_dat, len(trong), len(ngoai), thu_muc))
    return tom


def _giai_thich_top(top: pd.DataFrame, huong: str, T_dung: float, P_bar: Optional[float], thu_muc: Path, tien_to: str,
                    eta_max: float) -> dict:
    """08/10/2026: SHAP từng ứng viên TOP cho Tₑ, η và tính chất mục tiêu ở đúng tỉ lệ, T, P đã xếp hạng (giai_thich.py). Ghi
    GIAI_THICH_SHAP_eta<η>.json và cột tóm tắt vào `top`; lỗi thì ghi vào tóm tắt, KHÔNG làm hỏng lượt sàng lọc."""
    if not len(top) or not {"smiles_hba", "smiles_hbd", "x1_hba"} <= set(top.columns):
        return {}
    try:
        from nades_agent import giai_thich as GT
        nhanh_muc = HUONG[huong][0]
        cap = [({"smiles": r["smiles_hba"], "ten": r["hba"]}, {"smiles": r["smiles_hbd"], "ten": r["hbd"]}, float(r["x1_hba"]))
               for _, r in top.iterrows()]
        kq = {"te": GT.giai_thich("te", [_he(a, b, x, T_TE) for a, b, x in cap]),
              "visc": GT.giai_thich("visc", [_he(a, b, x, T_dung) for a, b, x in cap]),
              nhanh_muc: GT.giai_thich(nhanh_muc, [_he(a, b, x, T_dung, P_bar if huong == "co2" else None) for a, b, x in cap])}
        ra = [{"hba": a["ten"], "hbd": b["ten"], "x1_hba": x, **{n: kq[n][i] for n in kq}} for i, (a, b, x) in enumerate(cap)]
        (thu_muc / ("%sGIAI_THICH_SHAP_eta%g.json" % (tien_to, eta_max))).write_text(
            json.dumps({"ghi_chu": "SHAP giải thích MÔ HÌNH (thang học), không phải cơ chế hoá lý", "ung_vien": ra},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        top["shap_te"] = [GT.tom_tat_chu(g) for g in kq["te"]]
        top["shap_eta"] = [GT.tom_tat_chu(g) for g in kq["visc"]]
        top["shap_muc_tieu"] = [GT.tom_tat_chu(g) for g in kq[nhanh_muc]]
        return {"giai_thich_shap": "%sGIAI_THICH_SHAP_eta%g.json" % (tien_to, eta_max)}
    except Exception as e:                       # noqa: BLE001 - giải thích là phần phụ, không chặn kết quả xếp hạng
        return {"loi_giai_thich_shap": "%s: %s" % (type(e).__name__, e)}


LOI_CHI_GAN_CO = ("hạ điểm nóng chảy quá giới hạn tập hợp",)     # 08/10/2026: loại vi phạm chỉ gắn cờ, không loại ứng viên


def _tach_loai_co(vi_pham: List[str]):
    """(loại, cờ): vi phạm làm LOẠI ứng viên và vi phạm chỉ GẮN CỜ."""
    co = [v for v in vi_pham if any(k in v for k in LOI_CHI_GAN_CO)]
    return [v for v in vi_pham if v not in co], co


def _kiem_mot_thu_tu(ca: dict, cb: dict, x1: float, T_dung: float, huong: str, P_bar: float):
    """Đường lỏng (giới hạn tập hợp, vượt Tm) + η và mục tiêu theo T (+ CO₂ theo P) cho MỘT thứ tự vai (ca là cấu tử 1).
    Trả (loại, cờ) theo `_tach_loai_co`."""
    from nades_agent.tinh_chat import _tm_hm, bien_te_k
    t_luoi = du_doan_lo("te", [_he(ca, cb, x, T_TE) for x in X_LUOI])[0]
    tm = [_tm_hm(c) for c in (ca, cb)]
    # 16/12/2026 (THIET_KE.md mục 5.4b): cặp có cấu tử mang Tₘ dự đoán nới phép "vượt Tm cao nhất" thêm đúng biên lỏng của cặp
    du = [c for c in (ca, cb) if bool(c.get("tm_du_doan"))]
    noi = bien_te_k(len(du), len(du) == 1 and _tm_hm(du[0])[1] is not None) if du else 0.0
    dl = VL.duong_long(X_LUOI, t_luoi, [v[0] for v in tm], [v[1] for v in tm], [int(ca["so_manh"]), int(cb["so_manh"])], noi_K=noi)
    vp = list(dl["vi_pham"])
    co_noi = list(dl.get("co_trong_bien_tm_du_doan", []))
    for n in ("visc", HUONG[huong][0]):
        ref = DH.tham_chieu(n)
        P = P_bar if n == "co2" else None
        kq = VL.theo_nhiet_do(n, lambda ts: du_doan_lo(n, [_he(ca, cb, x1, t, P) for t in ts])[0],
                              T_dung, ref["temperature_k"].min(), ref["temperature_k"].max())
        if kq.get("kiem") and not kq.get("dat"):
            vp.append("%s ở các đoạn %s K" % (kq["quy_luat"], kq["doan_vi_pham"]))
    if huong == "co2":
        ref = DH.tham_chieu("co2")
        kq = VL.theo_ap_suat(lambda ps: du_doan_lo("co2", [_he(ca, cb, x1, T_dung, p) for p in ps])[0],
                             P_bar, ref["pressure_bar"].min(), ref["pressure_bar"].max())
        if kq.get("kiem") and not kq.get("dat"):
            vp.append("%s ở các đoạn %s bar" % (kq["quy_luat"], kq["doan_vi_pham"]))
    loai, co = _tach_loai_co(vp)
    return loai, co + co_noi


def _kiem_vat_ly(kho, r, T_dung, huong, P_bar):
    """Trả (chuỗi vi phạm làm LOẠI, chuỗi CỜ cảnh báo); '' = không có. Cặp loại V: kiểm CẢ HAI thứ tự vai, ghi rõ thứ tự."""
    ca, cb = kho.iloc[int(r["i_hba"])].to_dict(), kho.iloc[int(r["i_hbd"])].to_dict()
    vp, co = _kiem_mot_thu_tu(ca, cb, float(r["x1_hba"]), T_dung, huong, P_bar)
    if bool(r.get("loai_v", False)):
        vp2, co2 = _kiem_mot_thu_tu(cb, ca, float(r["x1_hbd_thu_tu_dao"]), T_dung, huong, P_bar)
        vp = ["(thứ tự %s, %s) %s" % (ca["ten"], cb["ten"], v) for v in vp] + \
             ["(thứ tự %s, %s) %s" % (cb["ten"], ca["ten"], v) for v in vp2]
        co = ["(thứ tự %s, %s) %s" % (ca["ten"], cb["ten"], v) for v in co] + \
             ["(thứ tự %s, %s) %s" % (cb["ten"], ca["ten"], v) for v in co2]
    return " | ".join(vp), " | ".join(co)


# ───────────────────────────── ⑦ ghép trung tính × trung tính (DES loại V), đã duyệt 06/10/2026 ─────────────────────────────
R_KJ = 8.314462618e-3                 # kJ/(mol·K)
WALDEN_DS_KJ = 0.0565                 # kJ/(mol·K): quy tắc Walden ΔS nóng chảy ≈ 56,5 J/(mol·K) - CHỈ dùng khi thiếu ΔHfus
# 21/10/2026 (quyết định của đề tài, results/doc_bai_moi_2110/nhom_1_te_nong_chay.md thẻ Yalkowsky): Walden
#   56,5 J/(mol·K) đúng cho phân tử cứng nhưng ước thấp chất mạch dài. Trên 70 chất mạch không vòng từ 6 nguyên tử có ΔHfus đo trong kho,
#   ΔS đo có trung vị 112,7 J/(mol·K), sai số trung bình của Walden 89,2, của Yalkowsky 33,6. Yalkowsky 1979 (Ind. Eng. Chem. Fundam.
#   18, 108-111): ΔS = 13,5 + 2,5(n − 5) cal/(mol·K) với n là số nguyên tử của mạch mềm dài nhất, n ≤ 5 thì giữ giá trị phân tử cứng.
#   Phân tử cứng giữ đúng WALDEN_DS_KJ như trước, chỉ chất mạch từ 6 nguyên tử đổi.
YALKOWSKY_DS_MACH_KJ = 2.5 * 4.184e-3   # kJ/(mol·K) cho mỗi nguyên tử mạch vượt quá 5


def so_nguyen_tu_mach(smiles) -> int:
    """Số nguyên tử nặng của đường dài nhất đi qua các nguyên tử KHÔNG thuộc vòng (xấp xỉ n của Yalkowsky 1979)."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return 0
    ri = m.GetRingInfo()
    ngoai = {a.GetIdx() for a in m.GetAtoms() if not ri.NumAtomRings(a.GetIdx())}
    ke = {i: [n.GetIdx() for n in m.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in ngoai] for i in ngoai}

    def xa_nhat(goc):
        kc, hang = {goc: 1}, [goc]
        while hang:
            u = hang.pop()
            for v in ke[u]:
                if v not in kc:
                    kc[v] = kc[u] + 1
                    hang.append(v)
        x = max(kc, key=kc.get)
        return x, kc[x], set(kc)

    tot, da = 0, set()
    for g in ngoai:
        if g in da:
            continue
        a, _, thanh_phan = xa_nhat(g)
        da |= thanh_phan
        tot = max(tot, xa_nhat(a)[1])
    return tot


def ds_nong_chay_uoc_kJ(smiles) -> float:
    """ΔS nóng chảy ước (kJ/(mol·K)) khi thiếu ΔHfus: Walden cho phân tử cứng, cộng phần mạch mềm theo Yalkowsky 1979."""
    return WALDEN_DS_KJ + YALKOWSKY_DS_MACH_KJ * max(so_nguyen_tu_mach(smiles) - 5, 0)


NGUONG_LY_TUONG_K = 30.0              # giữ cặp có T eutectic LÝ TƯỞNG ≤ T dùng + 30 K (DES loại V lệch âm khỏi lý tưởng)
# 13/10/2026 chiều (HAN_CHE G15, quyết định của đề tài): DES loại V lệch âm khỏi lý tưởng nhưng có giới hạn. Trên 2.724 điểm Tₑ
#   thực nghiệm của hỗn hợp hai chất trung tính, nhiệt độ hoá lỏng đo được lệch so với đường lỏng lý tưởng tại đúng thành phần có trung
#   vị -1 K, phân vị 5 % -17 K, chỉ 1,8 % điểm thấp hơn quá 50 K. Thành phần loại V mà mô hình dự đoán lỏng thấp hơn đường lỏng lý tưởng
#   quá ngưỡng này là ngoại suy trái vật lý (vd glycine với DMSO 1:4 dự đoán 297,8 K, lý tưởng 432,7 K: glycine gần như không tan trong
#   DMSO) nên bị loại trước khi dự đoán độ nhớt, ở cả chế độ toàn kho và chế độ quanh một chất.
NGUONG_DUOI_LY_TUONG_K = 50.0
X_LOAI_V = [x for x in X_THO if 0.2 - 1e-9 <= x <= 0.8 + 1e-9 and x not in (0.4, 0.6)]   # 0,2 · 0,25 · 1/3 · 0,5 · 2/3 · 0,75 · 0,8
NGUONG_LECH_ETA_LOG10 = 0.3           # η: hai thứ tự vai lệch quá 0,3 log10 (gấp 2 lần) thì gắn cờ (η chưa có khoảng 90 % hiệu chỉnh)
# 12/10/2026 (soát lượt 10): ngưỡng đặt 06/10 khi η chưa hiệu chỉnh; nay MIEN_AP_DUNG.json có q90 η 0,466 log10 (E1__rdkit_only_peoe),
#   ngưỡng giữ 0,3, có đổi hay không là việc của tác giả.


def _chi_so_tho(x: float) -> int:
    """Vị trí của x trong lưới thô theo dung sai 1e-9 - dùng ĐÚNG số thực của lưới (1 − 1/3 ≠ 2/3 trong máy)."""
    for j, v in enumerate(X_THO):
        if abs(v - x) < 1e-9:
            return j
    raise ValueError("x = %r không có trong lưới thô" % x)


def tm_hm_kho(kho: pd.DataFrame) -> pd.DataFrame:
    """Tm (K), ΔHfus (kJ/mol) từ ĐÚNG bảng mô hình dùng lúc dự đoán; thiếu ΔH thì ước theo Walden có hiệu chỉnh mạch mềm Yalkowsky
    (`ds_nong_chay_uoc_kJ`, 21/10/2026) và gắn cờ hm_uoc_walden."""
    from src.training_v2 import khoi_tm_hm as TM
    GM.bo_sung_tm_ung_vien()
    b = TM.bang_tm_hm()
    ra = []
    for _, r in kho.iterrows():
        v = b.get(r["inchikey"]) or b.get(r["inchikey14"]) or (None, None)
        tm, hm = v[0], v[1]
        uoc = tm is not None and (hm is None or not np.isfinite(hm) or hm <= 0)
        ra.append({"tm_K": tm, "hm_kJ": (ds_nong_chay_uoc_kJ(r["smiles"]) * tm if uoc else hm), "hm_uoc_walden": bool(uoc)})
    return pd.DataFrame(ra, index=kho.index)


def t_eu_ly_tuong(tm_a, hm_a, tm_b, hm_b) -> np.ndarray:
    """T eutectic của dung dịch LÝ TƯỞNG (Schröder–van Laar), vector hoá theo cặp:
    đường lỏng của i: 1/T = 1/Tm,i − R·ln(x_i)/ΔH_i; T eutectic = min theo x của max(T_A(x), T_B(1 − x))."""
    x = np.linspace(0.01, 0.99, 99)[None, :]
    tm_a, hm_a, tm_b, hm_b = (np.asarray(v, float)[:, None] for v in (tm_a, hm_a, tm_b, hm_b))
    ta = 1.0 / (1.0 / tm_a - R_KJ * np.log(x) / hm_a)
    tb = 1.0 / (1.0 / tm_b - R_KJ * np.log(1.0 - x) / hm_b)
    return np.maximum(ta, tb).min(axis=1)


def t_long_ly_tuong(tm_a, hm_a, tm_b, hm_b, x_a):
    """Đường lỏng của dung dịch LÝ TƯỞNG tại ĐÚNG phần mol x_a của A (13/10/2026, G15): max(T_A(x_a), T_B(1 − x_a)), cùng phương
    trình Schröder–van Laar với `t_eu_ly_tuong`. Nhận số hoặc mảng; thiếu Tm, ΔH hay x ngoài (0, 1) thì trả NaN."""
    tm_a, hm_a, tm_b, hm_b, x_a = (np.asarray(v, float) for v in (tm_a, hm_a, tm_b, hm_b, x_a))
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = 1.0 / (1.0 / tm_a - R_KJ * np.log(x_a) / hm_a)
        tb = 1.0 / (1.0 / tm_b - R_KJ * np.log(1.0 - x_a) / hm_b)
        t = np.maximum(ta, tb)
    return np.where((x_a > 0) & (x_a < 1) & np.isfinite(t), t, np.nan)


def lech_duoi_ly_tuong(t_du_doan, t_ly_tuong, noi_K: float = 0.0) -> bool:
    """True khi nhiệt độ hoá lỏng dự đoán thấp hơn đường lỏng lý tưởng quá NGUONG_DUOI_LY_TUONG_K (G15). Thiếu số lý tưởng thì False.
    noi_K (16/12/2026, THIET_KE.md mục 5.4b): cặp có cấu tử mang Tₘ dự đoán nới ngưỡng thêm đúng biên lỏng của cặp."""
    return bool(np.isfinite(t_ly_tuong) and float(t_du_doan) < float(t_ly_tuong) - NGUONG_DUOI_LY_TUONG_K - noi_K)


# 14/10/2026 sáng (quyết định của đề tài, HAN_CHE G17):
#   cặp hai chất trung tính mà một chất có nhóm amin bậc một hoặc bậc hai, chất kia có nhóm ketone hoặc aldehyde là cặp PHẢN ỨNG (tạo
#   imin, enamin, giải phóng nước) chứ không phải DES. Bỏ ở bước XẾP HẠNG (mảnh dự đoán giữ nguyên, nên lượt v1.7 xếp hạng lại được từ
#   mảnh đã lưu, `xep_hang_lai`). Amin: N ba liên kết, có 1–2 H, không mang điện, không phải amide, thioamide, sulfonamide, hydrazine,
#   hydroxylamine, cyanamide (gồm cả amin thơm như aniline, amino acid). Cacbonyl: ketone (C=O nối hai C), aldehyde, formaldehyde;
#   acid, ester, amide không tính. Bảng ứng viên đọc được chỉ khi tóm tắt có khoá `luat_g17`.
SMARTS_AMIN_G17 = "[NX3;H2,H1;+0;!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16]);!$(NC#N)]"
SMARTS_CACBONYL_G17 = ("[#6][CX3](=O)[#6]", "[CX3H1](=O)[#6]", "[CX3H2]=O")
# 14/10/2026 06:5x (quyết định của đề tài), mở rộng G17:
#   (b) amin BÉO bậc một, bậc hai (N chỉ nối C no hoặc H) với ester, kể cả lacton: phản ứng aminolysis tạo amide và rượu, chậm ở nhiệt độ
#       phòng nhưng đáng kể khi nung giải hấp CO₂; amin bậc ba và amin thơm (aniline) không xét;
#   (c) amin BÉO bậc một đến bậc ba với acid carboxylic: pKa của axit liên hợp amin béo khoảng 10–11, của acid carboxylic khoảng 4–5, chênh
#       khoảng 6 đơn vị nên proton chuyển gần hết, hỗn hợp là muối amoni (chất lỏng ion proton) chứ không phải DES loại V, ngoài miền
#       dữ liệu Tₑ (không có chất lỏng ion). Base yếu (azole, pyridine, aniline: pKa axit liên hợp dưới 7) với acid vẫn giữ (G12).
#   Amino acid (chất có cả amin béo và acid carboxylic, là ion lưỡng tính) KHÔNG xét ở (b), (c), để giữ các NADES kinh điển như
#   L-proline với lactic acid; (a) vẫn xét amino acid như bản G17 đã duyệt.
SMARTS_AMIN_BEO_12_G17 = "[NX3;H2,H1;+0;!$(N~[!#6;!#1]);!$(N[#6;!X4])]"
SMARTS_AMIN_BEO_G17 = "[NX3;+0;!$(N~[!#6;!#1]);!$(N[#6;!X4])]"
SMARTS_ESTER_G17 = "[#6][CX3](=O)[OX2][#6]"
SMARTS_ACID_G17 = "[CX3](=O)[OX2H1]"
LUAT_G17 = ("G17 (14/10/2026): DES loại V bỏ cặp phản ứng: (a) amin bậc một, bậc hai với ketone, aldehyde (tạo imin, enamin); "
            "(b) amin béo bậc một, bậc hai với ester (tạo amide); (c) amin béo với acid carboxylic (trao proton tạo muối amoni); "
            "amino acid không xét ở (b), (c)")
_NHOM_G17 = {}


def nhom_g17(kho: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Cờ nhóm chức theo VỊ TRÍ dòng của kho (nhớ đệm theo băm SMILES): amin12 (bậc một, bậc hai, mọi loại), cacbonyl (ketone, aldehyde),
    amin_beo12, amin_beo (bậc một đến ba), ester, acid, amino_acid (có amin béo và acid carboxylic)."""
    from rdkit import Chem
    k = hashlib.sha256("|".join(kho["smiles"].astype(str)).encode("utf-8")).hexdigest()
    if k not in _NHOM_G17:
        mau = {"amin12": [SMARTS_AMIN_G17], "cacbonyl": list(SMARTS_CACBONYL_G17), "amin_beo12": [SMARTS_AMIN_BEO_12_G17],
               "amin_beo": [SMARTS_AMIN_BEO_G17], "ester": [SMARTS_ESTER_G17], "acid": [SMARTS_ACID_G17]}
        pm = {t: [Chem.MolFromSmarts(x) for x in ds] for t, ds in mau.items()}
        ra = {t: [] for t in mau}
        for s in kho["smiles"].astype(str):
            m = Chem.MolFromSmiles(s)
            for t, ps in pm.items():
                ra[t].append(bool(m is not None and any(m.HasSubstructMatch(p) for p in ps)))
        ra = {t: np.array(v, dtype=bool) for t, v in ra.items()}
        ra["amino_acid"] = ra["amin_beo"] & ra["acid"]
        _NHOM_G17[k] = ra
    return _NHOM_G17[k]


def xung_g17(nh: Dict[str, np.ndarray], a: np.ndarray, b: np.ndarray) -> Dict[str, np.ndarray]:
    """Cặp (a, b) theo vị trí kho thuộc nhóm phản ứng nào của G17 (đối xứng hai thứ tự)."""
    aa = nh["amino_acid"]
    def hai(x, y):
        return (x[a] & y[b]) | (y[a] & x[b])
    return {"xeton": hai(nh["amin12"], nh["cacbonyl"]),
            "ester": hai(nh["amin_beo12"] & ~aa, nh["ester"] & ~aa),
            "acid": hai(nh["amin_beo"] & ~aa, nh["acid"] & ~aa)}


def bo_cap_g17(kho: pd.DataFrame, tat_ca: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Bỏ dòng (cặp × thành phần) DES loại V thuộc ba nhóm cặp phản ứng của G17. Chỉ số i_hba, i_hbd là vị trí dòng của kho."""
    dem = {"luat_g17": LUAT_G17, "so_cap_bo_g17": 0, "so_dong_bo_g17": 0, "so_cap_bo_g17_theo_nhom": {"xeton": 0, "ester": 0, "acid": 0}}
    if not len(tat_ca):
        return tat_ca, dem
    a, b = tat_ca["i_hba"].to_numpy(int), tat_ca["i_hbd"].to_numpy(int)
    x = xung_g17(nhom_g17(kho), a, b)
    bo = x["xeton"] | x["ester"] | x["acid"]
    cap = tat_ca[["i_hba", "i_hbd"]]
    dem["so_cap_bo_g17"] = int(len(cap[bo].drop_duplicates()))
    dem["so_dong_bo_g17"] = int(bo.sum())
    dem["so_cap_bo_g17_theo_nhom"] = {t: int(len(cap[v].drop_duplicates())) for t, v in x.items()}
    return tat_ca[~bo].reset_index(drop=True), dem


def _cap_loai_v_ba_tang(kho: pd.DataFrame, ung: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Cặp loại V của kho ba tầng (v1.9, SO_GHI.md 17/12): MỘT phía luôn là chất tầng 1 (ghép với mọi chất của `ung`), cộng mọi cặp hai chất
    VietHerb (tầng 3) để so được với lượt luận văn. Cặp không thứ tự, lấy một lần, chỉ số nhỏ đứng trước (như triu_indices)."""
    t = kho["tang"].to_numpy()
    u1 = ung[t[ung] == TANG_DU_LIEU]
    u3 = ung[t[ung] == TANG_VIETHERB]
    ias, ibs = [], []
    for a in u1:
        b = ung[ung != a]
        b = b[(t[b] != TANG_DU_LIEU) | (b > a)]          # cặp hai chất tầng 1 chỉ lấy ở chất có chỉ số nhỏ hơn
        ias.append(np.minimum(a, b).astype(np.int32))
        ibs.append(np.maximum(a, b).astype(np.int32))
    x, y = np.triu_indices(len(u3), k=1)
    ias.append(u3[x].astype(np.int32))
    ibs.append(u3[y].astype(np.int32))
    return np.concatenate(ias), np.concatenate(ibs)


def dung_cap_loai_v(kho: pd.DataFrame, T_dung: float) -> Tuple[pd.DataFrame, int, int]:
    """Cặp KHÔNG thứ tự (A, B): cả hai trung tính, có Tm, có ít nhất một vị trí liên kết hydro (12/10/2026 khuya, v1.5,
    `_so_vi_tri_lk_h`); ít nhất một chất có nhóm cho H; T eutectic lý tưởng ≤ T dùng + 30 K.
    Trả (bảng cặp, số chất trung tính có Tm dùng được, số cặp có ít nhất một chất cho H) - 12/10/2026 (soát lượt 9 B08) sửa chú thích kiểu trả."""
    th = tm_hm_kho(kho)
    ung = kho.index[(~kho["mang_dien"]) & th["tm_K"].notna() & ~kho["de_bay_hoi"]     # 12/10/2026: bỏ chất sôi < 150 °C
                    & (kho["so_vi_tri_lk_h"] >= 1)                                   # 12/10/2026 khuya: bỏ chất không vị trí liên kết hydro
                    & ~kho["cmr_1ab"]].to_numpy()                                     # 13/10/2026: bỏ chất CMR hài hoà 1A/1B
    if GM.che_do_kho() == "ba_tang":
        ia, ib = _cap_loai_v_ba_tang(kho, ung)
    else:
        a, b = np.triu_indices(len(ung), k=1)
        ia, ib = ung[a], ung[b]
    ch = kho["so_nhom_cho_h"].to_numpy()
    cho = (ch[ia] >= 1) | (ch[ib] >= 1)
    ia, ib = ia[cho], ib[cho]
    t_eu = np.concatenate([t_eu_ly_tuong(th.loc[ia[s:s + 20000], "tm_K"], th.loc[ia[s:s + 20000], "hm_kJ"],
                                         th.loc[ib[s:s + 20000], "tm_K"], th.loc[ib[s:s + 20000], "hm_kJ"])
                           for s in range(0, len(ia), 20000)]) if len(ia) else np.array([])
    # 16/12/2026 (THIET_KE.md mục 5.4b): cặp có cấu tử mang Tₘ dự đoán nới ngưỡng 30 K thêm đúng biên lỏng của cặp
    noi = _noi_cap_vec(kho, ia, ib) if len(ia) else np.array([])
    giu = t_eu <= T_dung + NGUONG_LY_TUONG_K + noi
    return pd.DataFrame({"i_a": ia[giu], "i_b": ib[giu], "T_eu_ly_tuong_K": np.round(t_eu[giu], 2),
                         "hm_uoc_a": th.loc[ia[giu], "hm_uoc_walden"].to_numpy(),
                         "hm_uoc_b": th.loc[ib[giu], "hm_uoc_walden"].to_numpy(), "noi_K": noi[giu]}), int(len(ung)), int(cho.sum())


def _nhan_ab(x_a: float) -> str:
    fr = Fraction(x_a).limit_denominator(10)
    return "%d:%d" % (fr.numerator, fr.denominator - fr.numerator)


def _danh_gia_loai_v(kho, mien, da_do, cac: List[tuple], huong, T_dung, eta_luu, P_bar, meta_te) -> List[dict]:
    """cac: [(i_a, i_b, x_a, x_b_luoi, T_AB, T_BA, T_eu_ly_tuong, hm_uoc[, T_long_ly_tuong])] - chỉ thành phần LỎNG ở CẢ HAI thứ tự
    và (từ 13/10/2026, G15) không thấp hơn đường lỏng lý tưởng quá NGUONG_DUOI_LY_TUONG_K.
    η và mục tiêu: trung bình HAI thứ tự trên thang học rồi đổi ngược; gắn cờ khi hai thứ tự lệch nhiều."""
    if not cac:
        return []
    nhanh_muc = HUONG[huong][0]
    L = _TenSmiles(kho)
    he_ab = [_he(L[c[0]], L[c[1]], c[2], T_dung) for c in cac]
    he_ba = [_he(L[c[1]], L[c[0]], c[3], T_dung) for c in cac]
    _, eh_ab, meta_eta = du_doan_lo("visc", he_ab)
    _, eh_ba, _ = du_doan_lo("visc", he_ba)
    eta = DH.doi_nguoc_don_vi("visc", (eh_ab + eh_ba) / 2.0)
    qua = [k for k in range(len(cac)) if eta[k] <= eta_luu]
    if not qua:
        return []
    P = P_bar if huong == "co2" else None
    _, mh_ab, meta_muc = du_doan_lo(nhanh_muc, [dict(he_ab[k], P=P) for k in qua])
    _, mh_ba, _ = du_doan_lo(nhanh_muc, [dict(he_ba[k], P=P) for k in qua])
    mh = (mh_ab + mh_ba) / 2.0
    muc = DH.doi_nguoc_don_vi(nhanh_muc, mh)
    if huong == "co2":
        _, b_ab, _ = du_doan_lo(nhanh_muc, [dict(he_ab[k], P=P_DOI_CHIEU) for k in qua])
        _, b_ba, _ = du_doan_lo(nhanh_muc, [dict(he_ba[k], P=P_DOI_CHIEU) for k in qua])
        ben = DH.doi_nguoc_don_vi(nhanh_muc, (b_ab + b_ba) / 2.0)
    else:
        ben = [None] * len(qua)
    ra = []
    for j, k in enumerate(qua):
        c = cac[k]
        ia, ib = int(c[0]), int(c[1])
        mi = {n: mien.kiem(n, ia, ib, T_dung if n != "te" else T_TE, P_bar if n == "co2" else None,
                           x1=float(c[2]), x1_dao=float(c[3]))     # 12/10/2026: thành phần của CẢ HAI thứ tự vai
              for n in ("te", "visc", nhanh_muc)}
        q90 = mi[nhanh_muc]["q90_thang_hoc"]
        kh90 = DH.doi_nguoc_don_vi(nhanh_muc, np.array([mh[j] - q90, mh[j] + q90])) if q90 is not None else None
        lech_eta = float(abs(eh_ab[k] - eh_ba[k]))
        lech_muc = float(abs(mh_ab[j] - mh_ba[j]))
        co_lech = lech_eta > NGUONG_LECH_ETA_LOG10 or (q90 is not None and lech_muc > q90)
        ra.append({"i_hba": ia, "i_hbd": ib, "hba": kho.at[ia, "ten"], "hbd": kho.at[ib, "ten"], "loai_v": True,
                   "ti_le": "A:B = " + _nhan_ab(float(c[2])), "x1_hba": round(float(c[2]), 4), "x1_hbd_thu_tu_dao": float(c[3]),
                   "T_hoa_long_K": round(max(c[4], c[5]), 2), "T_long_AB_K": round(float(c[4]), 2),
                   "T_long_BA_K": round(float(c[5]), 2), "T_eu_ly_tuong_K": float(c[6]), "hm_uoc_walden": bool(c[7]),
                   "T_long_ly_tuong_K": (round(float(c[8]), 2) if len(c) > 8 and np.isfinite(c[8]) else None),   # G15
                   "nguon_T": "du_doan_hai_thu_tu", "eta_mPas": round(float(eta[k]), 3), "muc_tieu": float(muc[j]),
                   "muc_tieu_doi_chieu": (float(ben[j]) if ben[j] is not None else None),
                   "khoang_90_lo": (float(kh90[0]) if kh90 is not None else None),
                   "khoang_90_hi": (float(kh90[1]) if kh90 is not None else None),
                   "lech_thu_tu_eta_log10": round(lech_eta, 3), "lech_thu_tu_muc_thang_hoc": round(lech_muc, 3),
                   "co_lech_thu_tu": bool(co_lech),
                   "mien_te": mi["te"]["muc"], "mien_visc": mi["visc"]["muc"], "mien_muc_tieu": mi[nhanh_muc]["muc"],
                   "mien_chung": _muc_xau_nhat([mi[n]["muc"] for n in mi]),
                   "ly_do_mien": " | ".join(sorted({x for n in mi for x in mi[n]["ly_do"]})),
                   "do_giong_he": min(mi[n]["do_giong_he"] for n in mi),
                   "cap_da_co_so_do": frozenset((kho.at[ia, "khoa"], kho.at[ib, "khoa"])) in da_do,
                   "mo_hinh_tam": bool((meta_te or {}).get("tam") or meta_eta["tam"] or meta_muc["tam"]),
                   **_cot_tm_cap(kho, ia, ib)})
    return ra


def chay_loai_v(huong: str = "dien_ly", T_dung: Optional[float] = None, eta_max: float = 100.0, P_bar: Optional[float] = None,
                gioi_han_cap: Optional[int] = None, hat_giong_mau: int = 0, top_n: int = 50, manh: int = 2000,
                in_ra=print) -> dict:
    """DES loại V (trung tính × trung tính), xếp hạng RIÊNG. Vì đặc trưng không đối xứng khi đổi vai (HAN_CHE A2), mỗi cặp chạy
    CẢ HAI thứ tự: lỏng chỉ khi cả hai thứ tự cho lỏng (lấy T hoá lỏng lớn hơn); η, mục tiêu = trung bình hai thứ tự (thang học).
    11/10/2026 (soát lượt 8): `manh` vào vân tay; mỗi mảnh ghi `dem_<s>.json`, tóm tắt có so_cap_long_o_T_dung (số cặp có ít nhất một
    thành phần lỏng ở CẢ HAI thứ tự; không có bước lọc thô nên không có so_cap_qua_loc_tho)."""
    if huong not in HUONG:
        raise ValueError("hướng phải là %s" % list(HUONG))
    can_bang_t_soi()
    T_dung = T_MAC_DINH[huong] if T_dung is None else T_dung
    P_bar = P_MAC_DINH.get(huong, 5.0) if P_bar is None else P_bar
    nhanh_muc, ten_muc, don_vi_muc = HUONG[huong]
    from nades_agent.tinh_chat import bien_te_k
    bien = bien_te_k()
    t0 = time.time()
    kho = dung_kho()
    can_ghs_du(kho)                      # 16/12/2026 (soát F1)
    cap_all, n_ung, n_cap_cho = dung_cap_loai_v(kho, T_dung)
    cap = cap_all
    if gioi_han_cap and gioi_han_cap < len(cap_all):
        cap = cap_all.sample(n=gioi_han_cap, random_state=hat_giong_mau).sort_values(["i_a", "i_b"]).reset_index(drop=True)
    eta_luu = max(eta_max, ETA_LUU)
    tham_so = {"huong": huong, "T_dung": T_dung, "eta_luu": eta_luu, "P_bar": P_bar if huong == "co2" else None,
               "loai_v": True, "walden_ds_kJ": WALDEN_DS_KJ, "yalkowsky_ds_mach_kJ": YALKOWSKY_DS_MACH_KJ, "nguong_ly_tuong_K": NGUONG_LY_TUONG_K, "x_loai_v": X_LOAI_V,
               "nguong_duoi_ly_tuong_K": NGUONG_DUOI_LY_TUONG_K,                                     # 13/10/2026, G15
               "gioi_han_cap": gioi_han_cap, "hat_giong_mau": hat_giong_mau, "nguong_tho_K": NGUONG_THO_K, "bien_te_K": bien,
               "bien_tm_du_doan_K": _bien_tm_du_doan_ts(),
               "manh": manh}                                 # 11/10/2026 (soát lượt 8): như chay
    vt = van_tay(kho, tham_so, ["te", "visc", nhanh_muc])
    thu_muc = THU_MUC_KQ / ("%s_loaiV_%.0fK_%s" % (huong, T_dung, vt["bam"]))
    (thu_muc / "manh").mkdir(parents=True, exist_ok=True)
    (thu_muc / "VAN_TAY.json").write_text(json.dumps(vt, ensure_ascii=False, indent=1), encoding="utf-8")
    in_ra("loại V: %d chất trung tính có Tm · %d cặp có ít nhất một chất cho H · %d cặp qua lọc cộng tinh lý tưởng ≤ %.0f K · chạy %d"
          " cặp · vân tay %s" % (n_ung, n_cap_cho, len(cap_all), T_dung + NGUONG_LY_TUONG_K, len(cap), vt["bam"]))
    mien = Mien(kho)
    da_do = _cap_da_do()
    meta_te0 = {"tam": bool(GM.nap("te").get("tam"))}
    th = tm_hm_kho(kho)                                    # 13/10/2026 (G15): Tm, ΔH để tính đường lỏng lý tưởng tại từng thành phần
    tm_, hm_ = th["tm_K"].to_numpy(float), th["hm_kJ"].to_numpy(float)
    j_ab = [_chi_so_tho(x) for x in X_LOAI_V]
    j_ba = [_chi_so_tho(1.0 - x) for x in X_LOAI_V]
    cac_manh, dem_manh = [], []
    for s in range(0, len(cap), manh):
        f = thu_muc / "manh" / ("manh_%06d.csv" % s)
        f_dem = thu_muc / "manh" / ("dem_%06d.json" % s)          # 11/10/2026 (soát lượt 8 B03): số cặp lỏng ở cả hai thứ tự
        if f.exists():
            cac_manh.append(_doc_manh(f))
            dem_manh.append(json.loads(f_dem.read_text(encoding="utf-8")) if f_dem.exists() else None)
            continue
        c = cap.iloc[s:s + manh].reset_index(drop=True)
        Yab = te_tho(kho, pd.DataFrame({"i_hba": c["i_a"], "i_hbd": c["i_b"]}))
        Yba = te_tho(kho, pd.DataFrame({"i_hba": c["i_b"], "i_hbd": c["i_a"]}))
        cac, n_lech, cap_long = [], 0, set()
        for k in range(len(c)):
            ia_, ib_ = int(c.at[k, "i_a"]), int(c.at[k, "i_b"])
            for x, ja, jb in zip(X_LOAI_V, j_ab, j_ba):
                tab, tba = float(Yab[k, ja]), float(Yba[k, jb])
                if trang_thai(T_dung, max(tab, tba), bien) == "long":
                    cap_long.add((ia_, ib_))
                    tlt = float(t_long_ly_tuong(tm_[ia_], hm_[ia_], tm_[ib_], hm_[ib_], x))
                    # 13/10/2026 (G15): lỏng "quá tốt" so với lý tưởng, trái vật lý; 16/12/2026: nới theo biên của cặp
                    if lech_duoi_ly_tuong(max(tab, tba), tlt, float(c.at[k, "noi_K"])):
                        n_lech += 1
                        continue
                    cac.append((ia_, ib_, x, X_THO[jb], tab, tba,
                                float(c.at[k, "T_eu_ly_tuong_K"]), bool(c.at[k, "hm_uoc_a"] or c.at[k, "hm_uoc_b"]), tlt))
        # cap_long_o_T_dung: cặp có ít nhất một thành phần lỏng ở CẢ HAI thứ tự (trước luật G15, giữ nghĩa cũ để so được);
        # dong_lech_ly_tuong: số thành phần bị G15 loại; cap_con_sau_g15: số cặp còn thành phần sau G15
        dem = {"so_cap": int(len(c)), "cap_long_o_T_dung": int(len(cap_long)), "dong_lech_ly_tuong": int(n_lech),
               "cap_con_sau_g15": int(len({(c_[0], c_[1]) for c_ in cac}))}
        df = pd.DataFrame(_danh_gia_loai_v(kho, mien, da_do, cac, huong, T_dung, eta_luu, P_bar, meta_te0))
        _ghi_thay(f_dem, json.dumps(dem))
        tam = f.with_suffix(".tmp")
        df.to_csv(tam, index=False)
        tam.replace(f)
        cac_manh.append(df)
        dem_manh.append(dem)
        in_ra("  mảnh %d–%d: %d dòng (cặp × thành phần) lỏng ở cả hai thứ tự, η ≤ %.0f · %.0f s"
              % (s, s + len(c) - 1, len(df), eta_luu, time.time() - t0))
    tat_ca = pd.concat([m for m in cac_manh if len(m)], ignore_index=True) if any(len(m) for m in cac_manh) else pd.DataFrame()
    if len(tat_ca):
        tat_ca = tat_ca[tat_ca["eta_mPas"] <= eta_max].reset_index(drop=True)
    tat_ca, dem_g17 = bo_cap_g17(kho, tat_ca)                     # 14/10/2026 (G17)
    du_dem = all(x is not None for x in dem_manh)
    return _xep_hang(kho, tat_ca, thu_muc, vt, huong, ten_muc + " · DES loại V", don_vi_muc, T_dung, eta_max, P_bar, top_n,
                     len(cap), len(cap_all), time.time() - t0, in_ra, tien_to="LOAI_V_",
                     bo_sung={"so_cap_long_o_T_dung": sum(x["cap_long_o_T_dung"] for x in dem_manh) if du_dem else None,
                              # 13/10/2026 (G15)
                              "nguong_duoi_ly_tuong_K": NGUONG_DUOI_LY_TUONG_K,
                              "so_thanh_phan_lech_duoi_ly_tuong": (sum(x.get("dong_lech_ly_tuong", 0) for x in dem_manh) if du_dem else None),
                              "so_cap_con_sau_g15": (sum(x.get("cap_con_sau_g15", 0) for x in dem_manh) if du_dem else None),
                              **dem_g17})


# 13/10/2026 tối (quyết định của đề tài, HAN_CHE G16): xếp hạng lại CHỈ trên cặp có cả hai cấu tử có căn cứ nguồn gốc tự nhiên
TIEN_TO_NADES = "NADES_"
KHOA_TOM_TAT_GOC = ("so_cap_kha_di", "so_cap_chay", "so_cap_thieu_tm_khong_xep_hang", "tep_thieu_tm", "so_cap_qua_loc_tho",
                    "so_cap_long_o_T_dung", "nguong_duoi_ly_tuong_K", "so_thanh_phan_lech_duoi_ly_tuong", "so_cap_con_sau_g15")


def xep_hang_chi_nades(huong: str, T_dung: Optional[float] = None, eta_max: float = 100.0, loai_v: bool = False, top_n: int = 50,
                       in_ra=print) -> dict:
    return xep_hang_lai(huong, T_dung, eta_max, loai_v, True, top_n, in_ra)


def xep_hang_lai(huong: str, T_dung: Optional[float] = None, eta_max: float = 100.0, loai_v: bool = False, chi_nades: bool = False,
                 top_n: int = 50, in_ra=print) -> dict:
    """Xếp hạng LẠI lượt toàn kho đã chạy (cùng hướng, T, η, loại V), chỉ trên cặp có CẢ HAI cấu tử có căn cứ nguồn gốc tự nhiên
    (`nguon_goc.py`: VietHerb, danh mục chất chuyển hoá sơ cấp, nước). Đọc mảnh dự đoán đã lưu (không dự đoán lại), lọc η như lượt gốc,
    rồi dùng đúng `_xep_hang`: Pareto trong TẬP CON, kiểm quy luật vật lý theo thứ hạng tới khi đủ top N, SHAP, danh sách theo họ. Ghi
    tệp tiền tố NADES_ (DES loại V: LOAI_V_NADES_) trong cùng thư mục lượt; `tra_ket_qua(chi_nades=True)` đọc các tệp này.
    Chỉ chạy khi kho và mô hình hiện hành trùng kho, mô hình của lượt (so với VAN_TAY.json), vì kiểm vật lý, SHAP gọi mô hình hiện hành
    và chỉ số i_hba, i_hbd của mảnh là chỉ số dòng của kho."""
    from nades_agent import nguon_goc as NG
    if huong not in HUONG:
        raise ValueError("hướng phải là %s" % list(HUONG))
    T_dung = T_MAC_DINH[huong] if T_dung is None else T_dung
    t0 = time.time()
    d = _luot_moi_nhat(huong, T_dung, eta_max, loai_v)
    if d is None:
        raise RuntimeError("chưa có lượt %s%s ở %.2f K, η %g đã xếp hạng với mã hiện hành" % (huong, " loại V" if loai_v else "", T_dung,
                                                                                             eta_max))
    vt = json.loads((d / "VAN_TAY.json").read_text(encoding="utf-8"))
    can_bang_t_soi()
    kho = dung_kho()
    can_ghs_du(kho)                      # 16/12/2026 (soát F1)
    nhanh_muc, ten_muc, don_vi_muc = HUONG[huong]
    vt_nay = van_tay(kho, vt["tham_so"], ["te", "visc", nhanh_muc])
    for k in KHOA_VAN_TAY_XEP_LAI:
        if (not _ma_phu_khop(vt.get(k), vt_nay.get(k)) if k == "ma_phu" else vt_nay.get(k) != vt.get(k)):
            raise RuntimeError("khoá %s của vân tay hiện hành khác lượt %s: không xếp hạng lại được, phải chạy lại lượt" % (k, d.name))
    tien_goc = "LOAI_V_" if loai_v else ""
    tom0 = json.loads((d / ("%sTOM_TAT_eta%g.json" % (tien_goc, eta_max))).read_text(encoding="utf-8"))
    cac_manh = [m for m in (_doc_manh(f) for f in sorted((d / "manh").glob("manh_*.csv"))) if len(m)]
    tat_ca = pd.concat(cac_manh, ignore_index=True) if cac_manh else pd.DataFrame()
    if len(tat_ca):
        tat_ca = tat_ca[tat_ca["eta_mPas"] <= eta_max].reset_index(drop=True)
    dem_g17 = {}
    if loai_v:                                                    # 14/10/2026 (G17): bỏ cặp amin với ketone/aldehyde
        tat_ca, dem_g17 = bo_cap_g17(kho, tat_ca)
    n_cap_goc = int(len(tat_ca[["i_hba", "i_hbd"]].drop_duplicates())) if len(tat_ca) else 0
    bo_sung = {k: tom0[k] for k in KHOA_TOM_TAT_GOC if k in tom0}
    bo_sung.update(dem_g17)
    if chi_nades:
        tu_nhien = np.array([NG.can_cu(str(k)) is not None for k in kho["inchikey14"].astype(str)])
        if len(tat_ca):
            tat_ca = tat_ca[tu_nhien[tat_ca["i_hba"].to_numpy(int)] & tu_nhien[tat_ca["i_hbd"].to_numpy(int)]].reset_index(drop=True)
        bo_sung.update({"chi_nades": True, "so_chat_kho_tu_nhien": int(tu_nhien.sum()), "so_chat_kho": int(len(kho)),
                        "so_cap_dat_luot_goc": tom0.get("so_cap_dat"), "so_cap_dat_eta_truoc_loc_nades": n_cap_goc,
                        "can_cu_tu_nhien": "VietHerb, danh mục chất chuyển hoá sơ cấp tự nhiên (nguon_goc.py), nước"})
    in_ra("xếp hạng lại %s%s%s %.2f K η %g: %d cặp đạt η%s · thư mục %s"
          % (huong, " loại V" if loai_v else "", " chỉ NADES" if chi_nades else "", T_dung, eta_max,
             int(len(tat_ca[["i_hba", "i_hbd"]].drop_duplicates())) if len(tat_ca) else 0,
             (", luật G17 bỏ %d cặp" % dem_g17["so_cap_bo_g17"]) if dem_g17 else "", d.name))
    return _xep_hang(kho, tat_ca, d, vt, huong, ten_muc + (" · DES loại V" if loai_v else ""), don_vi_muc, T_dung,
                     eta_max, vt["tham_so"].get("P_bar") or P_MAC_DINH.get(huong, 5.0), top_n, tom0.get("so_cap_chay"),
                     tom0.get("so_cap_kha_di"), time.time() - t0, in_ra, tien_to=tien_goc + (TIEN_TO_NADES if chi_nades else ""),
                     bo_sung=bo_sung)


# ───────────────────────────── tra kết quả đã chạy (cho tro_ly.tim_he chế độ toàn kho, nhanh) ─────────────────────────────
# 26/12/2026 (web theo bài báo): bài báo giữ bảng DES loại V của lượt v1.7, chạy trên kho cấu tử dữ liệu học và VietHerb. Kho ba tầng không
# có lượt loại V riêng, nên chế độ ba_tang nhận ĐÚNG hai lượt này, ghim bằng băm VAN_TAY.json, và vẫn đòi cùng mô hình, cùng hiệu chỉnh miền.
LUOT_LOAI_V_BAI_BAO = {"dien_ly_loaiV_298K_ed0fc7f843ba": "5351396b3dac3ac6", "co2_loaiV_313K_3e773ebdd2a2": "41e88c9ad1072f32"}


def _la_loai_v_bai_bao(d: Path, vt: dict, mien: str) -> bool:
    """Lượt loại V v1.7 của bài báo: đúng tệp vân tay đã ghim, đúng mô hình và hiệu chỉnh miền đang dùng."""
    if GM.che_do_kho() != "ba_tang" or _bam_tep(d / "VAN_TAY.json") != LUOT_LOAI_V_BAI_BAO.get(d.name) or vt.get("mien") != mien:
        return False
    return isinstance(vt.get("mo_hinh"), dict) and bool(vt["mo_hinh"]) and vt["mo_hinh"] == _mo_hinh_hien_hanh(list(vt["mo_hinh"]))


def _luot_moi_nhat(huong: str, T_dung: float, eta_max: float, loai_v: bool, ca_luot_thu: bool = False):
    """Thư mục lượt mới nhất cùng hướng, cùng T đã xếp hạng xong (bỏ lượt thử có giới hạn cặp, trừ khi ca_luot_thu).
    12/10/2026 tối: chỉ nhận lượt cùng PHIEN_BAN, cùng mã miền áp dụng và thứ tự cấu tử (`_ma_phu`), cùng tệp hiệu chỉnh miền với mã
    đang chạy; lượt cũ hơn thì công cụ báo chưa có lượt sàng lọc, không trả kết quả của luật cũ."""
    mau = ("%s_loaiV_%.0fK_*" if loai_v else "%s_%.0fK_*") % (huong, T_dung)
    tien_to = "LOAI_V_" if loai_v else ""
    ma_phu, mien = _ma_phu(), _bam_tep(MA.F_HIEU_CHINH)
    for d in sorted(THU_MUC_KQ.glob(mau), key=lambda p: p.stat().st_mtime, reverse=True):
        if not (d / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))).exists():
            continue
        try:
            vt = json.loads((d / "VAN_TAY.json").read_text(encoding="utf-8"))
            tom = json.loads((d / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(vt, dict) or not isinstance(vt.get("tham_so"), dict) or not isinstance(tom, dict):
            continue
        if vt["tham_so"].get("gioi_han_cap") and not ca_luot_thu:
            continue
        bai_bao = loai_v and _la_loai_v_bai_bao(d, vt, mien)
        if not bai_bao and (vt.get("phien_ban") != PHIEN_BAN or not _ma_phu_khop(vt.get("ma_phu"), ma_phu) or vt.get("mien") != mien):
            continue
        if not bai_bao and vt.get("che_do_kho") != GM.che_do_kho():      # 17/12/2026 (v1.9): lượt kho VietHerb và lượt kho ba tầng không nhận lẫn nhau
            continue
        if not bai_bao and not _van_tay_tm_khop(vt):          # 16/12/2026: nguồn Tₘ khác, hay tệp Tₘ dự đoán, tệp biên đã đổi thì không nhận (soát F2)
            continue
        # Tên thư mục làm tròn K chỉ dùng tìm nhanh. Số trong bảng phải
        # thuộc đúng nhiệt độ yêu cầu và đúng nhiệt độ đã ghi trong vân tay.
        try:
            t_luot, t_van_tay = float(tom["T_dung_K"]), float(vt["tham_so"]["T_dung"])
        except (OSError, KeyError, TypeError, ValueError):
            continue
        if not (abs(t_luot - T_dung) <= 1e-6 and abs(t_luot - t_van_tay) <= 1e-6):
            continue
        return d
    return None


def _nhiet_do_dang_co(huong: str, eta_max: float, loai_v: bool, chi_nades: bool) -> list:
    """Nhiệt độ thực của các lượt đang tra được với đúng bộ lọc và ngưỡng η."""
    tien_to = ("LOAI_V_" if loai_v else "") + (TIEN_TO_NADES if chi_nades else "")
    ds = set()
    for d in THU_MUC_KQ.glob("%s_*K_*" % huong):
        f = d / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))
        if not f.exists():
            continue
        try:
            tom = json.loads(f.read_text(encoding="utf-8"))
            t = float(tom["T_dung_K"])
        except (OSError, KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(t) or (loai_v and tom.get("luat_g17") != LUAT_G17) or tom.get("luat_xep_hang") != LUAT_XEP_HANG:
            continue
        if _luot_moi_nhat(huong, t, eta_max, loai_v) == d:
            ds.add(t)
    return sorted(ds)


def _bang_dang_co(huong: str, loai_v: bool, chi_nades: bool) -> list:
    """Các bảng tra được ở ngưỡng độ nhớt khác, [{eta_max_mPas, nhiet_do_K}] theo ngưỡng tăng dần (26/12/2026): hỏi ngưỡng không có bảng
    thì câu trả lời nêu được ngưỡng đang có."""
    tien_to = ("LOAI_V_" if loai_v else "") + (TIEN_TO_NADES if chi_nades else "")
    eta = set()
    for f in THU_MUC_KQ.glob("%s_*K_*/%sTOM_TAT_eta*.json" % (huong, tien_to)):
        try:
            eta.add(float(f.stem.split("_eta")[-1]))
        except ValueError:
            continue
    ds = [{"eta_max_mPas": e, "nhiet_do_K": _nhiet_do_dang_co(huong, e, loai_v, chi_nades)} for e in sorted(eta)]
    return [b for b in ds if b["nhiet_do_K"]]


# 08/10/2026: các bước kiểm thực nghiệm đề xuất kèm danh sách ứng viên. Hướng chất điện ly theo đúng trình tự Robson 2025
# (Adv. Mater., 10.1002/adma.202502649, tr. 3–4); hướng CO₂ là đề xuất của dự án: đo lại đúng các tính chất mô hình đã dự đoán.
BUOC_KIEM = {
    "dien_ly": {"cac_buoc": ["quan sát hỗn hợp lỏng đồng nhất ở nhiệt độ phòng trên một dải tỉ lệ quanh tỉ lệ đề xuất",
                             "đo độ dẫn điện bằng phổ tổng trở điện hoá",
                             "đo cửa sổ điện hoá bằng quét thế tuyến tính (NADES-Agent chưa dự đoán đại lượng này)",
                             "đo nhiệt độ cộng tinh và các chuyển pha khác bằng DSC",
                             "đo độ dẫn điện theo nhiệt độ",
                             "thử bắt cháy"],
                "can_cu": "trình tự kiểm chất điện ly dung môi eutectic sâu của Robson 2025 (Adv. Mater., DOI 10.1002/adma.202502649)"},
    "co2": {"cac_buoc": ["quan sát hỗn hợp lỏng đồng nhất ở {T} °C{T_phu}",
                         "đo nhiệt độ cộng tinh và các chuyển pha khác bằng DSC",
                         "đo độ nhớt ở {T} °C",
                         "đo độ tan CO₂ ở {T} °C, {P} bar và {P_dc} bar",
                         "đo độ tan CO₂ qua nhiều chu kỳ hấp thụ và giải hấp"],
            "can_cu": "đề xuất của dự án: đo lại đúng các tính chất mô hình đã dự đoán, rồi kiểm khả năng dùng lặp"},
}


def _so_vi(v) -> str:
    return ("%g" % round(float(v), 1)).replace(".", ",")


def buoc_kiem(huong: str, T_dung: float, P_bar: Optional[float] = None) -> Optional[dict]:
    """08/10/2026 tối (soát lượt 2): bước kiểm theo ĐÚNG nhiệt độ, áp suất của lượt đã xếp hạng (trước đây ghi cứng 40 °C, 5 bar)."""
    m = BUOC_KIEM.get(huong)
    if m is None:
        return None
    t = _so_vi(T_dung - 273.15)
    t_phu = "" if abs(T_dung - 298.15) < 0.5 else " và ở 25 °C"
    p = _so_vi(P_bar if P_bar is not None else P_MAC_DINH.get(huong, 5.0))
    return {"cac_buoc": [b.format(T=t, T_phu=t_phu, P=p, P_dc=_so_vi(P_DOI_CHIEU)) for b in m["cac_buoc"]], "can_cu": m["can_cu"]}

COT_DE_XUAT = ["hang_pareto", "hba", "hbd", "ti_le", "x1_hba", "T_hoa_long_K", "long_o_298K", "T_eu_K", "x1_eu", "eta_mPas",
               "muc_tieu", "muc_tieu_doi_chieu", "co_vat_ly", "loai_tm", "bien_te_K", "r2_thuc_dung_tm", "tm_du_doan_hba",
               "tm_du_doan_hbd", "khoang_90_lo", "khoang_90_hi", "mien_chung", "ly_do_mien", "do_giong_he",
               "cap_da_co_so_do", "co_lech_thu_tu", "so_loai_cay_vn_hba", "so_loai_cay_vn_hbd", "ho_thuc_vat_hba",
               "ho_thuc_vat_hbd", "nguon_hba", "nguon_hbd", "ho_hoa_hoc_hba", "ho_hoa_hoc_hbd", "shap_muc_tieu", "shap_eta", "shap_te"]


def tra_ket_qua(huong: str, T_dung: Optional[float] = None, top: int = 10, chi_vietherb: bool = False, eta_max: float = 100.0,
                loai_v: bool = False, chi_nades: bool = False) -> dict:
    """Đọc lượt sàng lọc ĐẦY ĐỦ mới nhất (không giới hạn cặp) cùng hướng, cùng T. Không chạy mô hình.
    08/10/2026 (nối vào tro_ly.tim_he): ứng viên lấy từ TOP_<N> - các cặp ĐÃ QUA kiểm quy luật vật lý theo thứ hạng - không từ
    XEP_HANG_DAY_DU (từ 19/10/2026 bảng đó đã bỏ cặp vi phạm đã phát hiện, nhưng các cặp ngoài vùng đã kiểm chưa được kiểm); chỉ giữ
    cột cần cho câu trả lời, NaN thành None. 19/10/2026: chỉ trả bảng mang đúng LUAT_XEP_HANG (Pareto xếp lại sau kiểm vật lý)."""
    T_dung = T_MAC_DINH.get(huong, 298.15) if T_dung is None else T_dung
    tien_to = "LOAI_V_" if loai_v else ""
    d = _luot_moi_nhat(huong, T_dung, eta_max, loai_v)
    if d is None:
        co = _nhiet_do_dang_co(huong, eta_max, loai_v, chi_nades)
        nhiet_do = ", ".join("%g °C (%g K)" % (round(t - 273.15, 6), t) for t in co)
        goi_y = ("Hãy chọn một nhiệt độ đang có hoặc sàng lọc quanh một chất ở nhiệt độ cần dùng." if co else
                 "Có thể chuyển sang sàng lọc quanh một chất ở nhiệt độ cần dùng.")
        return {"ok": False, "loi": "chưa có lượt sàng lọc đầy đủ đã xếp hạng cho hướng %s%s ở %.2f K, η tối đa %g mPa·s. "
                                    "Nhiệt độ hiện tra được với các bộ lọc này: %s. %s" % (huong, " loại V" if loai_v else "", T_dung,
                                                                                       eta_max, nhiet_do or "chưa có", goi_y),
                "nhiet_do_dang_co_K": co, "bang_dang_co": [] if co else _bang_dang_co(huong, loai_v, chi_nades)}
    if chi_nades:          # 13/10/2026 tối (G16): bảng xếp hạng lại chỉ trên cặp có cả hai cấu tử tự nhiên (xep_hang_chi_nades)
        tien_to += TIEN_TO_NADES
        if not (d / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))).exists():
            return {"ok": False, "loi": "lượt sàng lọc hướng %s%s ở %.2f K, η tối đa %g mPa·s chưa được xếp hạng lại cho bộ lọc chỉ NADES "
                                        "- chạy NADES_AGENT/xep_hang_chi_nades.py" % (huong, " loại V" if loai_v else "", T_dung, eta_max)}
    try:
        tom = json.loads((d / ("%sTOM_TAT_eta%g.json" % (tien_to, eta_max))).read_text(encoding="utf-8"))
        t_luot = float(tom["T_dung_K"])
    except (OSError, KeyError, TypeError, ValueError):
        return {"ok": False, "loi": "bảng xếp hạng chưa đọc được hoặc thiếu nhiệt độ thực, nên không trả số liệu"}
    if not abs(t_luot - T_dung) <= 1e-6:
        return {"ok": False, "loi": "nhiệt độ của bảng xếp hạng không khớp lượt được yêu cầu, nên không trả số liệu"}
    T_dung = t_luot
    if loai_v and tom.get("luat_g17") != LUAT_G17:     # 14/10/2026 (G17): chỉ trả bảng loại V xếp hạng theo ĐÚNG luật hiện hành
        return {"ok": False, "loi": "bảng DES loại V hướng %s ở %.2f K, η tối đa %g mPa·s chưa xếp hạng lại theo luật G17 - chạy "
                                    "NADES_AGENT/sang_loc.py --huong %s --loai-v --xep-hang-lai" % (huong, T_dung, eta_max, huong)}
    if tom.get("luat_xep_hang") != LUAT_XEP_HANG:      # 19/10/2026: chỉ trả bảng đã xếp Pareto lại sau kiểm vật lý
        return {"ok": False, "loi": "bảng xếp hạng hướng %s%s ở %.2f K, η tối đa %g mPa·s chưa xếp hạng lại theo luật xếp Pareto sau "
                                    "kiểm quy luật vật lý - chạy NADES_AGENT/xep_hang_lai_pareto_1910.py"
                                    % (huong, " loại V" if loai_v else "", T_dung, eta_max)}
    tops = sorted(d.glob("%sTOP_*_eta%g.csv" % (tien_to, eta_max)))
    try:
        bang = pd.read_csv(tops[0]) if tops else pd.DataFrame()
    except pd.errors.EmptyDataError:
        bang = pd.DataFrame()
    def _loc_vh(b):
        if not chi_vietherb or not len(b):
            return b
        return b[b["nguon_hba"].str.contains("vietherb", na=False) | b["nguon_hbd"].str.contains("vietherb", na=False)]
    bang = _bo_te_o_bien(_loc_vh(bang))     # 11/10/2026 (soát lượt 8): phòng cả lượt ghi trước khi có _bo_te_o_bien
    cot = [c for c in COT_DE_XUAT if c in bang.columns]
    uv = bang[cot].head(top).astype(object).where(pd.notna(bang[cot].head(top)), None).to_dict(orient="records") if len(bang) else []
    ra = {"ok": True, "mo_hinh_tam": bool(tom.get("mo_hinh_tam")),
          "dieu_kien": {"huong": huong, "loai_v": loai_v, "T_dung_K": T_dung, "eta_toi_da_mPas": eta_max,
                        "P_bar": tom.get("P_bar"), "tinh_chat_muc_tieu": tom.get("tinh_chat_muc_tieu"), "don_vi": tom.get("don_vi"),
                        "chi_vietherb": chi_vietherb, "chi_nades": bool(chi_nades),
                        # 13/10/2026 22:2x: nhiệt độ của cột long_o_298K, để câu "lỏng ở 25 °C" truy được về kết quả công cụ
                        "T_long_tham_chieu_K": T_PHONG},
          "tom_tat": {k: tom.get(k) for k in ("so_cap_kha_di", "so_cap_chay", "so_cap_thieu_tm_khong_xep_hang",
                                              "so_cap_qua_loc_tho", "so_cap_long_o_T_dung", "so_cap_dat",     # 11/10 soát lượt 8 B03
                                              "so_cap_trong_mien_hoac_can_than", "so_cap_ngoai_mien", "so_cap_hang_pareto_1",
                                              "so_cap_xet_vat_ly", "so_cap_trai_vat_ly", "so_cap_long_o_298K",
                                              "P_doi_chieu_bar", "do_ben_thu_hang_P_spearman",
                                              "so_cap_top_co_canh_bao_duong_long", "so_to_hop_ho_trong_top",
                                              "so_ho_chat_nhan_trong_top", "so_ho_chat_cho_trong_top", "so_to_hop_ho_kha_di",
                                              # 13/10/2026 tối (G16): số của bảng chỉ NADES
                                              "so_chat_kho_tu_nhien", "so_chat_kho", "so_cap_dat_luot_goc",
                                              "so_cap_dat_eta_truoc_loc_nades",
                                              "so_cap_bo_g17") if k in tom},                      # 14/10/2026 (G17)
          "bang_nguon": tops[0].name if tops else None,
          "ghi_chu": ("ứng viên đã qua kiểm quy luật vật lý, xếp theo hạng Pareto (η thấp, mục tiêu cao), trong cùng hạng mục tiêu cao "
                      "đứng trước; mọi số là DỰ ĐOÁN; cặp thiếu Tm không được xếp hạng"
                      # 12/10/2026 khuya (v1.5, HAN_CHE G12): nói rõ vì sao DES loại V hướng điện ly chỉ còn cặp acid với base
                      + ("; DES loại V hướng chất điện ly chỉ xếp hạng cặp có một acid và một base, vì độ dẫn điện của " + MA.LY_DO_KHONG_ION
                         + " nên các cặp đó nằm ngoài miền áp dụng, không xếp hạng" if loai_v and huong == "dien_ly" else "")
                      # 13/10/2026 tối (G16)
                      + ("; bộ lọc chỉ NADES: chỉ xét cặp có cả hai cấu tử có căn cứ nguồn gốc tự nhiên (VietHerb, danh mục chất chuyển "
                         "hoá sơ cấp, nước), xếp hạng lại và kiểm quy luật vật lý trong tập này" if chi_nades else "")),
          **({"pham_vi_kho": "du_lieu_vietherb"} if loai_v and d.name in LUOT_LOAI_V_BAI_BAO else {}),
          "ung_vien": uv,
          "buoc_kiem_thuc_nghiem_de_xuat": buoc_kiem(huong, T_dung, tom.get("P_bar"))}
    f_ho = d / ("%sTOP_THEO_HO_eta%g.csv" % (tien_to, eta_max))      # 08/10/2026: mỗi tổ hợp họ một ứng viên (đa dạng)
    if f_ho.exists():
        try:
            b2 = _bo_te_o_bien(_loc_vh(pd.read_csv(f_ho)))     # 08/10/2026 tối: chi_vietherb lọc cả danh sách theo họ
        except pd.errors.EmptyDataError:
            b2 = pd.DataFrame()
        c2 = [c for c in COT_DE_XUAT if c in b2.columns and not c.startswith("shap_")]
        if len(b2):
            ra["ung_vien_theo_ho"] = b2[c2].head(top).astype(object).where(pd.notna(b2[c2].head(top)), None).to_dict(orient="records")
    for f in sorted(d.glob("%sSO_SANH_T_*K_eta%g.json" % (tien_to, eta_max))):
        ra["do_ben_theo_nhiet_do"] = {k: v for k, v in json.loads(f.read_text(encoding="utf-8")).items() if not k.startswith("thu_muc")}
    # 09/10/2026: gắn nhãn độ bền thứ hạng thấp (đọc lúc trả, không cần chạy lại lượt)
    _r = ra["tom_tat"].get("do_ben_thu_hang_P_spearman")
    if _r is not None:
        ra["tom_tat"]["nguong_spearman_thap"] = NGUONG_SPEARMAN_THAP
        ra["tom_tat"]["do_ben_thu_hang_P_thap"] = bool(_r < NGUONG_SPEARMAN_THAP)
    _t = ra.get("do_ben_theo_nhiet_do") or {}
    if _t.get("spearman_vi_tri") is not None:
        _t["nguong_spearman_thap"] = NGUONG_SPEARMAN_THAP
        _t["thu_hang_khac_nhieu"] = bool(_t["spearman_vi_tri"] < NGUONG_SPEARMAN_THAP)
    return ra


def so_sanh_nhiet_do(huong: str = "co2", T_chinh: Optional[float] = None, T_phu: Optional[float] = None, eta_max: float = 100.0,
                     loai_v: bool = False, top_n: int = 50, ca_luot_thu: bool = False) -> dict:
    """08/10/2026 (đã duyệt CO₂ 40 °C chính, 25 °C phụ): độ bền thứ hạng giữa hai nhiệt độ dùng. Đọc hai lượt đã xếp hạng, ghép cặp có
    mặt ở cả hai bảng, tính Spearman của vị trí xếp hạng và của mục tiêu, và tỉ lệ trùng của top N. Ghi SO_SANH_T_<T phụ>K.json vào
    thư mục lượt chính. Không chạy mô hình."""
    from scipy.stats import spearmanr
    T_chinh = T_MAC_DINH[huong] if T_chinh is None else T_chinh
    T_phu = T_PHU.get(huong, 298.15) if T_phu is None else T_phu
    tien_to = "LOAI_V_" if loai_v else ""
    d1, d2 = (_luot_moi_nhat(huong, t, eta_max, loai_v, ca_luot_thu) for t in (T_chinh, T_phu))
    if d1 is None or d2 is None:
        return {"loi": "thiếu lượt đã xếp hạng ở %s" % ", ".join("%.2f K" % t for t, d in ((T_chinh, d1), (T_phu, d2)) if d is None)}
    # 11/10/2026 (soát lượt 8 B12): hai bảng ghép theo chỉ số dòng của kho (i_hba, i_hbd), nên hai lượt phải cùng kho, mô hình, mã và
    # tham số (mọi trường của VAN_TAY.json, trừ nhiệt độ dùng và số cặp mỗi mảnh, vốn không đổi kết quả); khác thì báo lỗi, không so
    v1, v2 = (json.loads((d / "VAN_TAY.json").read_text(encoding="utf-8")) for d in (d1, d2))
    khac = sorted(k for k in set(v1) | set(v2) if k not in ("bam", "tham_so") and v1.get(k) != v2.get(k))
    t1, t2 = ({k: v for k, v in vt["tham_so"].items() if k not in ("T_dung", "manh")} for vt in (v1, v2))
    khac += sorted("tham_so.%s" % k for k in set(t1) | set(t2) if t1.get(k) != t2.get(k))
    if khac:
        return {"loi": "hai lượt %.2f K và %.2f K khác nhau ở %s (vân tay %s, %s), không so được vì chỉ số chất không cùng nghĩa: chạy "
                       "lại lượt cũ hơn với cùng kho, mô hình, mã rồi so" % (T_chinh, T_phu, ", ".join(khac), v1.get("bam"), v2.get("bam")),
                "truong_khac": khac, "thu_muc_chinh": str(d1), "thu_muc_phu": str(d2)}
    a, b =(pd.read_csv(d / ("%sXEP_HANG_DAY_DU_eta%g.csv" % (tien_to, eta_max))) for d in (d1, d2))
    a["vi_tri"], b["vi_tri"] = np.arange(len(a)), np.arange(len(b))
    g = a.merge(b, on=["i_hba", "i_hbd"], suffixes=("_chinh", "_phu"))
    ra = {"huong": huong, "T_chinh_K": T_chinh, "T_phu_K": T_phu, "eta_max_mPas": eta_max,
          "so_cap_chinh": int(len(a)), "so_cap_phu": int(len(b)), "so_cap_chung": int(len(g)),
          "thu_muc_chinh": str(d1), "thu_muc_phu": str(d2)}
    if len(g) > 2:
        ra["spearman_vi_tri"] = round(float(spearmanr(g["vi_tri_chinh"], g["vi_tri_phu"]).correlation), 3)
        ra["spearman_muc_tieu"] = round(float(spearmanr(g["muc_tieu_chinh"], g["muc_tieu_phu"]).correlation), 3)
    k1 = set(map(tuple, a.head(top_n)[["i_hba", "i_hbd"]].to_numpy()))
    k2 = set(map(tuple, b.head(top_n)[["i_hba", "i_hbd"]].to_numpy()))
    ra["top_n"] = top_n
    ra["so_cap_trung_top_n"] = len(k1 & k2)
    (d1 / ("%sSO_SANH_T_%.0fK_eta%g.json" % (tien_to, T_phu, eta_max))).write_text(json.dumps(ra, ensure_ascii=False, indent=1),
                                                                                    encoding="utf-8")
    return ra
