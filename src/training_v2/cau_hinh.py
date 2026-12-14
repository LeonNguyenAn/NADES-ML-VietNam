# -*- coding: utf-8 -*-
"""Khai báo tập trung cho bộ huấn luyện v2.

Mọi thứ khác nhau giữa bốn nhánh được gom về đây, để bốn script nhánh chỉ còn
vài dòng và không thể trôi khỏi nhau như mười tám script của quy trình cũ.

Siêu tham số: bảng chung XGBoost và Rừng ngẫu nhiên khởi đầu từ lưới cũ (rf đổi `max_features` 19/09), rồi bị
đè bởi ba lớp đã dò và xác nhận (THAM_SO_THEO_NHANH → THAM_SO_THEO_NEN[nền] → [nền+peoe], hàm `engine.tham_so`).
CatBoost có MỘT khác biệt cố ý so với lưới cũ: lưới cũ chạy trọn 1.500 vòng rồi lấy vòng tốt nhất trên chính
tập kiểm tra (use_best_model với eval_set là tập kiểm tra). Bản này dừng sớm
trên tập theo dõi tách từ tập huấn luyện, nên phải có early_stopping_rounds.
Đây là hệ quả trực tiếp của bản vá dừng sớm, không phải đổi mô hình.
"""
from __future__ import annotations

from pathlib import Path

GOC = Path(__file__).resolve().parents[2]
# ⭐ 11/09/2026: nguồn dữ liệu chuyển sang data/raw/DATA_SACH_FINAL, nơi giữ BẢN
# CUỐI CÙNG của cả bốn nhánh. Vẫn là nguồn DUY NHẤT, mã huấn luyện không đọc đâu
# khác.
# ⚠⚠ TÊN TỆP GIỮ NGUYÊN, không đổi sang kiểu <nhanh>_data_sach_final.csv, vì
# `engine._van_tay` băm cả TÊN tệp vào vân tay. Đổi tên là toàn bộ lưới 18 của
# CO₂ (1.764 lượt, 589 phút) mất hiệu lực và mọi báo cáo rỗng số.
DU_LIEU = GOC / "data" / "raw" / "DATA_SACH_FINAL"
KET_QUA = GOC / "results" / "modeling_18model_v2"

# Tăng số này mỗi khi đổi logic chia, huấn luyện hay dựng đặc trưng. Nó được
# ghi vào dấu vân tay của từng ket_qua.json, để resume không nạp kết quả của
# bản mã cũ.
PHIEN_BAN_MA = "v2.47_2026-09-29"   # soát lượt 4: ion_hba bỏ nhóm mảnh chính < 2 C khỏi ứng viên (N1)
# v2.46_2026-09-29   # soát lượt 3: ion_hba giữ ra cả chất chứa ion bị bốc làm ĐỐI ION (N1); vân tay bỏ khoá không ảnh hưởng huấn luyện (N8)
# v2.45_2026-09-28   # siêu tham số THEO NỀN (THAM_SO_THEO_NEN, engine.tham_so(nhanh, tt, nen)) — quyết định của đề tài
# v2.44_2026-09-28   # + 4 phép tham chiếu giữ theo ion chính ion_hba_5..20 (G3); IL chạm nhóm ion bị giữ ra rời tập học
# v2.43_2026-09-27   # vân tay băm logic IL + bỏ khoá chỉ-báo-cáo (G12), bỏ khoá None (G4), chú thích (G7/G13); nghiệm thu đi đường η/σ (N1)
# v2.42_2026-09-27   # tập theo dõi loại cả HỆ có dòng chỉ-học (G1) · tong_hop không ổn định có vân tay (G5) · gỡ tham số chết bagging_temperature (G6) · quy chiều cặp đổi đồng bộ MỌI cột vai trò 1↔2 (tên, component*_smiles, Tm từng cấu tử)
# v2.41_2026-09-27   # khối Tm/ΔHfus tách module riêng, trung bình chỉ khi đủ Tm, cờ Tm/ΔHfus tách · bảng Tm 252 chất
# v2.39_2026-09-25   # dung dịch nước một chất = học phụ · bảng cấm halogen hoá mạch no
# v2.38_2026-09-25   # nước không bao giờ bị giữ ra (chia_du_lieu.KHONG_GIU_RA)
# v2.37_2026-09-25   # vân tay băm thêm ho_duong.py (khoá chia)
# v2.36_2026-09-25   # Tm/ΔHfus tra khoá InChIKey ĐẦY ĐỦ trước (DL-menthol) · xgb Tₑ dò lại
# v2.35_2026-09-25   # IL theo NGUỒN (ILThermo) là học phụ ở η/σ
# v2.34_2026-09-24   # nhiệt độ giả định chỉ học · quy chiều cặp hai chiều · nhãn hệ bất biến vai trò
# v2.33_2026-09-24   # IL làm dữ liệu huấn luyện PHỤ ở η/σ

N_BIT = 2048
BAN_KINH = 2
HAT_GIONG = [42, 123, 999, 7, 2024]
TY_LE_GIU_RA = [0.05, 0.10, 0.15, 0.20]
TANG_TANIMOTO = ["kho", "vua", "de"]
# Phép chia theo phần mol đồng dung môi, ĐÚNG quy ước gốc x3_exact: bảy mức từ
# 1 tới 10 phần trăm mol, dung sai 0,005. Chỉ nhánh có hệ ba cấu tử.
MUC_X3 = [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10]
DUNG_SAI_X3 = 0.005

# Một phép chia được coi là ổn định khi có ít nhất hai hạt giống hợp lệ và
# tập kiểm tra trung bình từ ngưỡng này trở lên. Phép chia không ổn định bị
# BỎ QUA TRƯỚC khi huấn luyện, không tốn công rồi vứt.
N_TEST_TOI_THIEU = 30
N_HAT_GIONG_TOI_THIEU = 2
# Từng hạt giống cũng phải có tập kiểm tra đủ lớn: r2_score trên một dòng trả
# NaN, trên năm dòng thì vô nghĩa mà vẫn chiếm một phần năm trung bình.
N_TEST_MOI_HAT_GIONG = 30
# ... và từ ba HỆ khác nhau (siết 09/09/2026): tập kiểm tra một hệ chỉ đo nội suy.
N_HE_MOI_HAT_GIONG = 3
# Số phép chia THỰC DỤNG (trong 12) phải ổn định để công bố R² Thực dụng. Nhánh có thể đặt riêng qua
# `NHANH[...]["n_thuc_dung_toi_thieu"]` (σ = 8, đã chốt 25/09/2026 — phương án A).
N_THUC_DUNG_TOI_THIEU = 9

# Tỉ lệ tập theo dõi tách từ tập huấn luyện để dừng sớm.
TY_LE_THEO_DOI = 0.15

# --- Siêu tham số ---
# ⚠ 15/09/2026: trần vòng 3.000 -> 8.000 theo quyết định của đề tài. Lượt CO₂ 14/09 có
#   2 trên 1.188 lượt chạm trần (`xgb__morgan_only/giu_ca_hai_20/seed_123`, vòng
#   2999/3000) — tức dừng sớm CHƯA kích hoạt, con số của lượt ấy là một SÀN.
#   ⚠⚠ Đổi số này làm LỆCH VÂN TAY của MỌI cấu hình xgb (`sieu_tham_so` nằm trong
#   vân tay), nên 6 cấu hình xgb của CO₂ lúc ấy phải chạy lại (lịch sử 15/09, số của
#   flow cũ, không trích). 12 cấu hình catboost và rf giữ nguyên hiệu lực.
#   CatBoost vốn đã ở 12.000 nên không đụng.
THAM_SO_XGB = dict(
    n_estimators=8000, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
    reg_alpha=0.1, reg_lambda=1.0, early_stopping_rounds=50,
    tree_method="hist", n_jobs=-1, verbosity=0,
)
# ⚠⚠ 19/09/2026: `max_features` đổi từ "sqrt" sang 0,5.
#   Vì sao: ma trận đặc trưng của dự án rộng khoảng 1.000 chiều, nên "sqrt" cho mỗi
#   nút chỉ nhìn ~32 cột. Với dữ liệu mà tín hiệu nằm rải trên nhiều mô tả phân tử,
#   đó là thiết đặt BÓP NGHẸT, và mọi kết luận cũ dạng "rf thua hẳn xgb" đều đo dưới
#   thiết đặt ấy (án lệ `project_d_siu_tham_s_rf_b_t_sai_c_h_thng_c_d_n_max_f`).
#   Hệ quả: vân tay của MỌI cấu hình rf đổi, nên rf phải chạy lại ở cả bốn nhánh.
#   Đã gộp chung đợt với việc nâng PHIEN_BAN_MA để chỉ phải chạy lại MỘT lần.
THAM_SO_RF = dict(
    n_estimators=500, max_features=0.5, max_depth=None,
    min_samples_leaf=2, n_jobs=-1,
)
# allow_writing_files=False: mặc định CatBoost đổ thư mục catboost_info ra THƯ MỤC
# ĐANG ĐỨNG, tức gốc repo, nằm NGOÀI cây kết quả và không ai dọn. Ta không dùng đống
# nhật ký đó, nên tắt hẳn để đầu ra chỉ nằm trong results/modeling_18model_v2.
THAM_SO_CATBOOST = dict(
    loss_function="RMSE", eval_metric="RMSE",
    iterations=12000, learning_rate=0.03, depth=8, l2_leaf_reg=5.0,
    early_stopping_rounds=50, allow_writing_files=False,
)

# --- Siêu tham số RIÊNG THEO NHÁNH, đè lên bảng chung ở trên ---
# ⚠⚠ Bốn nhánh ở chế độ dữ liệu KHÁC HẲN NHAU (CO₂ ~100 chất / η ~500 chất), nên
#   một bộ siêu tham số dò trên nhánh này KHÔNG được áp cho nhánh kia. Bảng này
#   chỉ chứa phần ĐÃ DÒ VÀ ĐÃ XÁC NHẬN; nhánh không có mục ở đây thì dùng bảng
#   chung, tức vẫn là giá trị đặt tay chưa dò.
#
# ⭐ HIỆN HÀNH (08/10/2026, T6): siêu tham số có hiệu lực của một cấu hình = bảng chung (THAM_SO_XGB, THAM_SO_RF,
#   THAM_SO_CATBOOST) ∪ THAM_SO_THEO_NHANH[nhánh][tt] ∪ THAM_SO_THEO_NEN[nhánh][nền][tt] ∪ THAM_SO_THEO_NEN[nhánh][nền+peoe][tt]
#   (`engine.tham_so`). Mỗi lớp chỉ ghi bộ ĐÃ DÒ VÀ SỐNG SÓT xác nhận: dò 16 tổ hợp (tổ hợp #0 = bộ đang dùng) trên giu_*_10 × hạt
#   42/123, xác nhận trên lát khác giu_*_20 × hạt 999/7, ÁP khi lợi lúc xác nhận ≥ 0,001 và ghi ĐỦ khoá; hồ sơ lưu giữa chừng sau
#   mỗi tổ hợp. Đợt dò chốt 28/09–06/10 trên dữ liệu CO₂ v168 · Tₑ v193 · η v293 · σ v117: 96/96 bộ (8 nền × 3 thuật toán × 4
#   nhánh), 74 thắng lúc dò, 25 sống sót và được áp (xgb 11 · catboost 9 · rf 5). Bảng đầy đủ (lợi lúc dò, lúc xác nhận, số lát)
#   ở `data/training_v2/GHI_CHU_DO_SIEU_THAM_SO_LUAN_VAN.md` §6, §8 (dựng bằng `bang_ket_qua_do_sieu.py --ghi`); kiểm bằng
#   `kiem_ap_do_sieu.py`, `kiem_do_sieu_con_hieu_luc.py`. Lợi lúc dò và lúc xác nhận của từng mục đang áp ghi ở chú thích cạnh
#   mục trong THAM_SO_THEO_NEN. Các khối chú thích ngay dưới là LỊCH SỬ các đợt dò trước (dữ liệu cũ, KHÔNG trích số).
# CO₂, dò ngày 15/09/2026 bằng `do_sieu_tham_so.py` (16 tổ hợp, tìm ngẫu nhiên,
# chấm trên 20 % số HỆ cắt từ tập HỌC — không chạm chất giữ ra):
#   xgb      KHÔNG đổi. Bộ "tốt nhất" lúc dò hơn +0,0149 nhưng khi chấm lại trên
#            LÁT KHÁC (giu_*_20, seed 999/7) thì THUA bộ cũ 0,8939 với 0,9010.
#            Đó là THIÊN LỆCH CHỌN LỰA, không phải cải thiện thật.
#   catboost đổi. Lúc dò 0,8677 với 0,8335; xác nhận lát khác 0,9212 với 0,8957.
#            Xu hướng đơn điệu: depth 4–6 > 8 > 10.
#   rf       đổi. Lúc dò 0,8362 với 0,6337; xác nhận 0,9080 với 0,6862.
#            ⚠⚠ `max_features="sqrt"` trên 985 chiều nghĩa là mỗi nhánh cây chỉ
#            nhìn 31 đặc trưng — bóp nghẹt rừng. MỌI tổ hợp `sqrt` đều tệ hơn
#            MỌI tổ hợp `0.5` (cao nhất 0,634 < thấp nhất 0,784), tách rời hẳn.
#            ⚠ Kết luận cũ trong hồ sơ "rf thua hẳn (0,19–0,28)" được đo dưới
#            đúng cái thiết đặt bóp nghẹt này — **phải đo lại trước khi nhắc lại**.
# CO₂ DÒ LẠI 25/09/2026 trên v156 (4.058 dòng), tổ hợp #0 = bộ đang dùng:
#   xgb      lúc dò +0,0065 (0,8283 với 0,8218) -> xác nhận lát khác 0,7293 với 0,7751. THIÊN LỆCH, giữ nguyên.
#   catboost bộ đang dùng vẫn tốt nhất trong 16 tổ hợp (0,8063). Giữ nguyên.
#   rf       bộ đang dùng vẫn tốt nhất (0,8258). Giữ nguyên.
#   -> KHÔNG đổi gì (lúc ấy). Hồ sơ: results/modeling_18model_v2/co2/DO_SIEU_THAM_SO*.json
# ⭐ CO₂ DÒ LẠI 28/09/2026 trên v165 (3.803 dòng, mã v2.43; sau soát 4 nhánh 2 lượt), tổ hợp #0 = bộ đang dùng:
#   xgb      bộ tìm được thua bộ đang dùng khi xác nhận lát khác (0,8975 < 0,9101) -> GIỮ.
#   catboost lúc dò +0,0223 (0,8737 với 0,8514) -> XÁC NHẬN giu_*_20 × 999/7: 0,9035 với 0,8867 (+0,0168) — SỐNG SÓT, ÁP:
#            depth 4 · learning_rate 0,015 · l2_leaf_reg 5 · random_strength 0,5 · subsample 0,6 (trục mới thay bagging_temperature).
#   rf       bộ đang dùng tốt nhất cả hai lần -> GIỮ.
# ⭐ Tₑ v179 · η v278 · σ v107 DÒ LẠI 28/09/2026 (mã v2.43), xác nhận giu_*_20 × 999/7 — KHÔNG bộ nào sống sót, GIỮ nguyên cả 9:
#   Tₑ  xgb +0,0085 / catboost +0,0084 lúc dò -> xác nhận bộ đang dùng tốt nhất; rf bộ đang dùng tốt nhất.
#   η   xgb +0,0025 lúc dò -> xác nhận 0; catboost +0,0056 -> xác nhận +0,0001 (< 0,001 = nhiễu); rf bộ đang dùng tốt nhất.
#   σ   xgb +0,053 / catboost +0,029 / rf +0,032 lúc dò -> xác nhận bộ đang dùng tốt nhất cả ba (thiên lệch chọn lựa).
#   Hồ sơ: results/modeling_18model_v2/<nhánh>/DO_SIEU_THAM_SO*.json. ⚠ 28/09 chiều dữ liệu đổi (Tₑ v180 · η v280 · σ v109) -> DÒ LẠI
#   ba nhánh (đã duyệt); khối chú thích này cập nhật theo kết quả lượt dò lại.
# Tₑ, dò 16/09/2026. ⚠ CHỈ `rf` sống sót phép xác nhận:
#   xgb      lúc dò +0,0137 -> xác nhận 0,7778 với 0,7843 của bộ cũ. NHIỄU, giữ nguyên.
#   catboost lúc dò +0,0090 -> xác nhận 0,7752 với 0,7806. NHIỄU, giữ nguyên.
#   rf       lúc dò +0,0895 -> xác nhận 0,8035 với 0,7316. THẬT, đổi.
#
# ⚠⚠ KHUÔN MẪU LẶP LẠI Ở CẢ HAI NHÁNH: lợi ích của xgb và catboost đều là thiên
#   lệch chọn lựa và biến mất khi đo lại; lợi ích của `rf` thì thật và lớn, và
#   luôn nằm ở `max_features`. `sqrt` trên ~1.000 chiều là một thiết đặt sai
#   mang tính hệ thống của dự án, không phải chuyện riêng một nhánh.
#   (Đúng ở đợt 15–16/09. Đợt dò theo nền 28/09–06/10 thì 20 trên 25 bộ áp là xgb hoặc catboost: xgb 11, catboost 9, rf 5.)
THAM_SO_THEO_NHANH = {
    "co2": {
        # 27/09/2026 (soát mã G6): gỡ `bagging_temperature=0.5` — tham số CHẾT dưới bootstrap MVS mặc định (không đổi mô hình).
        # 28/09/2026: bộ dò lại trên v165, sống sót bước xác nhận (xem khối chú thích ở trên).
        "catboost": dict(depth=4, learning_rate=0.015, l2_leaf_reg=5.0,
                         random_strength=0.5, subsample=0.6),
        "rf": dict(n_estimators=500, max_features=0.5, min_samples_leaf=1,
                   max_depth=30),
    },
    "te": {
        # ⭐ 25/09/2026 dò lại trên Tₑ v157 (4.078 dòng): xgb lúc dò 0,8710 -> 0,8754 (+0,0044), XÁC NHẬN lát khác
        #   (giu_*_20 × 999/7) 0,8371 -> 0,8435 (+0,0064) — sống sót, ÁP. catboost +0,0008 cả hai lần = nhiễu, giữ bảng
        #   chung. rf: bộ đang dùng vẫn tốt nhất ở cả hai lần. Hồ sơ: results/modeling_18model_v2/te/DO_SIEU_THAM_SO*.json
        # ⭐ 26/09/2026 DÒ LẠI trên Tₑ v161 (4.056 dòng, mã v2.40): xgb và rf bộ đang dùng tốt nhất cả hai lần; catboost +0,023 lúc
        #   dò nhưng THUA khi xác nhận (0,8456 < 0,8489) -> KHÔNG đổi gì. Hồ sơ v157 đã cất rồi dời vào thư mục xoá tay (26/09).
        "xgb": dict(max_depth=6, learning_rate=0.03, min_child_weight=1,
                    subsample=0.6, colsample_bytree=1.0,
                    reg_alpha=0.0, reg_lambda=1.0),
        "rf": dict(n_estimators=500, max_features=0.5, min_samples_leaf=2,
                   max_depth=20),
    },
    # ⭐ Dò 16/09/2026, đã XÁC NHẬN trên lát hoàn toàn khác (giu_hba_20 ·
    #   giu_hbd_20 × hạt giống 999 · 7, trong khi lúc dò dùng giu_*_10 × 42 · 123).
    #   Chỉ áp bộ nào GIỮ được thứ hạng khi chấm lại:
    #
    #                   η: đang dùng -> tìm được      σ: đang dùng -> tìm được
    #       xgb          0,7203 -> 0,7312  ✅ áp       0,6730 -> 0,7728  ✅ áp
    #       catboost     0,7310 -> 0,7267  ✖ BỎ       0,7724 -> 0,7450  ✖ BỎ
    #       rf           0,7151 -> 0,7695  ✅ áp       0,7331 -> 0,7690  ✅ áp
    #
    # ⚠⚠ `catboost` "tốt hơn" ở CẢ HAI nhánh lúc dò (+0,0066 và +0,0095) nhưng
    #   THUA khi chấm trên lát mới. Đó là thiên lệch chọn lựa, không phải cải
    #   thiện — án lệ `do_sieu_tham_so_phai_xac_nhan`. KHÔNG áp, cố ý.
    # ⚠ Mọi con số trên TỤT ~0,09 so với lúc dò vì lát mới khó hơn. Chỉ đọc phần
    #   CHÊNH giữa hai bộ, đừng đọc con số tuyệt đối.
    # (Bảng 16/09 ở trên dò trên η v63 / σ v22 — chỉ còn giá trị lịch sử; bộ đang áp là kết quả các lượt dò lại ghi trong
    #   từng mục nhánh bên dưới và khối chú thích đầu bảng.)
    "visc": {
        # ⭐ 26/09/2026 dò lại trên η v254 (18.617 dòng): xgb lúc dò 0,8749 -> 0,8786 (+0,0037), XÁC NHẬN lát khác 0,8422 -> 0,8496
        #   (+0,0074) — sống sót, ÁP. catboost +0,0050 lúc dò nhưng THUA khi xác nhận (0,8480 < 0,8547) — giữ bảng chung. rf: bộ
        #   đang dùng tốt nhất. (Bộ xgb mới trùng bộ đã dò cho σ 16/09.) Hồ sơ: results/modeling_18model_v2/visc/DO_SIEU_THAM_SO*.json
        # σ dò lại trên v96 (6.947 dòng): cả ba thuật toán bộ đang dùng tốt nhất ở cả hai lần — KHÔNG đổi.
        "xgb": dict(max_depth=6, learning_rate=0.03, min_child_weight=10,
                    subsample=0.6, colsample_bytree=0.6,
                    reg_alpha=1.0, reg_lambda=30.0),
        "rf": dict(n_estimators=500, max_features=0.3, min_samples_leaf=1,
                   max_depth=None),
    },
    "cond": {
        "xgb": dict(max_depth=6, learning_rate=0.03, min_child_weight=10,
                    subsample=0.6, colsample_bytree=0.6,
                    reg_alpha=1.0, reg_lambda=30.0),
        "rf": dict(n_estimators=500, max_features=0.3, min_samples_leaf=1,
                   max_depth=None),
    },
}

# ⭐ 28/09/2026: lớp đè THEO NỀN, trên cùng — hiệu lực = bảng chung ∪ THAM_SO_THEO_NHANH[nhánh][tt]
#   ∪ THAM_SO_THEO_NEN[nhánh][nền][tt]. Nền gồm 3 nền lưới, 3 biến thể `<nền>+peoe` (lớp RIÊNG từ 29/09, dò
#   với #0 = bộ đã áp của nền gốc), nền mốc `chi_dieu_kien` và `khoi_ho_tro`. Chỉ ghi bộ ĐÃ DÒ VÀ SỐNG SÓT xác nhận (`do_sieu_tham_so.py <nhánh> --nen <nền>` rồi `--xac-nhan`); nền không có mục
#   thì dùng bộ của nhánh. Hồ sơ: results/modeling_18model_v2/<nhánh>/DO_SIEU_THAM_SO_<nền>*.json.
THAM_SO_THEO_NEN = {
    # CO₂ khoi_ho_tro (30/09): cả 3 thuật toán bộ đang dùng tốt nhất ở xác nhận -> không có mục.
    "co2": {
        # v168, 01/10 (dò 154 phút): xgb và catboost sống sót; rf giữ.
        "rdkit_only": {"xgb": {"max_depth": 5, "learning_rate": 0.08, "min_child_weight": 20, "subsample": 0.7,   # xác nhận +0,0054
                               "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 3.0},                        #   (2/4 lát), dò +0,0189
                       "catboost": {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "random_strength": 2.0,  # xác nhận +0,0205
                                    "subsample": 0.6}},                                                              #   (4/4 lát), dò +0,0078
        # v168, 01/10 (dò 13:36, xác nhận 15:29): xgb sống sót; catboost, rf giữ.
        "morgan_only": {"xgb": {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.6,   # xác nhận +0,0180
                                "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0}},                      #   (2/4 lát), dò +0,0072
        # v168, 02/10 (dò + xác nhận 597 phút, xong 01:26): xgb và catboost sống sót; rf giữ (chênh 0).
        "morgan_rdkit": {"xgb": {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 20, "subsample": 0.6,  # xác nhận +0,0218
                                 "colsample_bytree": 0.9, "reg_alpha": 0.1, "reg_lambda": 10.0},                     #   (4/4 lát), dò +0,0213
                         "catboost": {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "random_strength": 2.0, # xác nhận +0,0026
                                      "subsample": 0.6}},                                                            #   (1/4 lát), dò +0,0105
        # v168, 02/10 (dò + xác nhận 23 phút, xong 01:50): cả 3 thuật toán sống sót.
        "chi_dieu_kien": {"xgb": {"max_depth": 8, "learning_rate": 0.08, "min_child_weight": 3, "subsample": 0.7,  # xác nhận +0,0036
                                  "colsample_bytree": 0.9, "reg_alpha": 0.0, "reg_lambda": 0.5},                     #   (3/4 lát), dò +0,0043
                          "catboost": {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "random_strength": 0.5,  # xác nhận +0,0053
                                       "subsample": 1.0},                                                            #   (2/4 lát), dò +0,0074
                          "rf": {"n_estimators": 800, "max_features": "sqrt", "min_samples_leaf": 2,              # xác nhận +0,0147
                                 "max_depth": 20}},                                                               #   (4/4 lát), dò +0,0116
        # biến thể +PEOE (dò riêng 02/10, #0 = bộ đã áp của nền gốc)
        "rdkit_only+peoe": {"xgb": {"max_depth": 10, "learning_rate": 0.12, "min_child_weight": 10, "subsample": 0.9,  # xác nhận +0,0153
                                    "colsample_bytree": 0.9, "reg_alpha": 0.0, "reg_lambda": 30.0}},                   #   (3/4 lát), dò +0,0256
        # 02/10 (xác nhận xong 15:26): catboost sống sót; xgb, rf giữ.
        "morgan_only+peoe": {"catboost": {"depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 10.0,             # xác nhận +0,0151
                                          "random_strength": 1.0, "subsample": 0.6}},                          #   (2/4 lát), dò +0,0029
    },
    # η v293 khoi_ho_tro (30/09): rf sống sót; xgb/catboost lợi lúc dò (+0,009/+0,006) mất ở xác nhận.
    "visc": {
        "khoi_ho_tro": {"rf": {"n_estimators": 500, "max_features": 0.5, "min_samples_leaf": 1, "max_depth": 30}},     # xác nhận +0,0019 (3/4 lát), dò +0,0035
        # v293, 02/10 (dò 13:20, xác nhận 15:22): xgb và rf sống sót; catboost giữ.
        "chi_dieu_kien": {"xgb": {"max_depth": 8, "learning_rate": 0.08, "min_child_weight": 3, "subsample": 0.7,  # xác nhận +0,0120
                                  "colsample_bytree": 0.9, "reg_alpha": 0.0, "reg_lambda": 0.5},                     #   (4/4 lát), dò +0,0060
                          "rf": {"n_estimators": 800, "max_features": 0.2, "min_samples_leaf": 5,                 # xác nhận +0,0095
                                 "max_depth": None}},                                                             #   (3/4 lát), dò +0,0302
        # v293, 03/10 (xong 09:50): catboost sống sót; xgb và rf giữ (bộ đang dùng thắng ở xác nhận).
        "rdkit_only+peoe": {"catboost": {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 30.0,              # xác nhận +0,0018
                                         "random_strength": 2.0, "subsample": 0.8}},                          #   (1/4 lát), dò +0,0061
        # v293, 06/10 (dò xong 13:29, xác nhận 17:49, hai lần ngắt vì thiếu bộ nhớ và khởi động lại máy): catboost sống sót;
        #   xgb và rf giữ (lợi lúc dò +0,0082 và +0,0023 mất hết ở xác nhận).
        "morgan_rdkit+peoe": {"catboost": {"depth": 10, "learning_rate": 0.03, "l2_leaf_reg": 1.0,            # xác nhận +0,0027
                                           "random_strength": 5.0, "subsample": 0.8}},                        #   (2/4 lát), dò +0,0088
    },
    # σ v117 + khối cấp hỗn hợp C (dò 29–30/09, xác nhận giu_*_20 × 999/7; áp khi lợi xác nhận ≥ 0,001). catboost ở mọi nền giữ bộ nhánh
    #   (bộ "thắng" lúc dò đều THUA ở xác nhận — thiên lệch chọn lựa).
    "cond": {
        "morgan_only": {"xgb": {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.6,   # xác nhận +0,0099
                                "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0}},                      #   (2/4 lát), dò +0,0066
        "morgan_rdkit": {"xgb": {"max_depth": 4, "learning_rate": 0.08, "min_child_weight": 3, "subsample": 0.6,   # xác nhận +0,0158
                                 "colsample_bytree": 1.0, "reg_alpha": 0.1, "reg_lambda": 30.0}},                    #   (3/4 lát), dò +0,0214
        "chi_dieu_kien": {"rf": {"n_estimators": 300, "max_features": 0.3, "min_samples_leaf": 10,               # xác nhận +0,109
                                 "max_depth": 20}},                                                               #   (4/4 lát), dò +0,043
        "khoi_ho_tro": {"xgb": {"max_depth": 4, "learning_rate": 0.02, "min_child_weight": 3, "subsample": 0.6,    # xác nhận +0,0082
                                "colsample_bytree": 0.6, "reg_alpha": 0.1, "reg_lambda": 10.0}},                     #   (2/4 lát), dò +0,0221
        # biến thể +PEOE (dò riêng 30/09, #0 = bộ đã áp của nền gốc)
        "rdkit_only+peoe": {"xgb": {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 10, "subsample": 0.6,  # xác nhận +0,0066
                                    "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0}},                  #   (3/4 lát), dò +0,0272
    },
    # Tₑ: lượt dò 28/09 tối trên v190 (xác nhận giu_*_20 × 999/7) chỉ rf sống sót; các lượt trên v193 (29/09–02/10) áp thêm các
    #   mục ghi "v193" bên dưới.
    "te": {
        "rdkit_only": {"rf": {"min_samples_leaf": 1, "max_depth": 30},      # xác nhận +0,0015 (3/4 lát), lúc dò +0,0008
                       # v193 (dò + xác nhận 29/09 23:10) — xgb SÓT không áp tới 02/10 (kiem_ap_do_sieu cũ chỉ soát mục đã có)
                       "xgb": {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 20, "subsample": 0.6,   # xác nhận +0,0028
                               "colsample_bytree": 0.9, "reg_alpha": 0.1, "reg_lambda": 10.0}},                      #   (2/4 lát), dò +0,0019
        # v193 (dò + xác nhận 30/09 05:30) — catboost SÓT không áp tới 02/10; xgb, rf giữ. Trùng bộ thắng của morgan_only+peoe.
        "morgan_only": {"catboost": {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "random_strength": 0.5,  # xác nhận +0,0065
                                     "subsample": 1.0}},                                                              #   (3/4 lát), dò +0,0061
        "morgan_rdkit": {"rf": {"min_samples_leaf": 1, "max_depth": 30},    # xác nhận +0,0025 (3/4 lát), lúc dò +0,0015
                         # v193, 30/09 (dò lại 502 phút): catboost sống sót — xác nhận 0,8624 -> 0,8679 (+0,0055, 3/4 lát); xgb, rf giữ
                         "catboost": {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 1.0, "random_strength": 0.5,
                                      "subsample": 1.0}},
        "chi_dieu_kien": {"rf": {"n_estimators": 800, "max_features": 0.2,   # xác nhận +0,057 (4/4 lát), lúc dò +0,094
                                 "min_samples_leaf": 10, "max_depth": 12}},
        "khoi_ho_tro": {"rf": {"n_estimators": 500, "max_features": 0.5, "min_samples_leaf": 1, "max_depth": 30}},     # v193, 30/09: xác nhận +0,0018 (3/4 lát), dò +0,0006
        # biến thể +PEOE (#0 = bộ đã áp của nền gốc)
        # ⚠ rdkit_only+peoe: GỠ 02/10 để DÒ LẠI (tác giả đồng ý). Lần dò 01/10 lấy #0 = bộ chung của nhánh vì bộ xgb của rdkit_only lúc
        #   đó bị SÓT chưa áp; bộ đã áp khi ấy (xgb md 5, lr 0,02, mcw 1, ss 0,9, cs 0,9, α 0,1, λ 0,5; xác nhận +0,0028) và hồ sơ cũ
        #   cất ở results/modeling_18model_v2/te/_luu_tru_0210_do_lai_rdkit_peoe/. DÒ LẠI XONG 02/10 17:59 (157 phút): cả 3 thuật toán
        #   giữ bộ của nền gốc (xgb: bộ cũ vẫn đầu lúc dò 0,9057 > 0,9035 nhưng THUA ở xác nhận) -> KHÔNG có mục +peoe.
        # 02/10 (dò + xác nhận 608 phút, xong 01:02): catboost sống sót; xgb, rf giữ (chênh 0).
        "morgan_only+peoe": {"catboost": {"depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 1.0,              # xác nhận +0,0114
                                          "random_strength": 0.5, "subsample": 1.0}},                          #   (3/4 lát), dò +0,0051
    },
}

THUAT_TOAN = ["catboost", "xgb", "rf"]
NEN_DAC_TRUNG = ["morgan_only", "rdkit_only", "morgan_rdkit"]


def luoi_18():
    """Mười tám cấu hình: ba thuật toán nhân ba nền, mỗi nền hai biến thể PEOE."""
    ra = []
    for tt in THUAT_TOAN:
        for nen in NEN_DAC_TRUNG:
            ra.append({"thuat_toan": tt, "nen": nen, "peoe": False})
            ra.append({"thuat_toan": tt, "nen": nen, "peoe": True})
    return ra


def ten_cau_hinh(c) -> str:
    """Tên thư mục kết quả của một cấu hình, ví dụ xgb__morgan_rdkit_peoe."""
    return f"{c['thuat_toan']}__{c['nen']}" + ("_peoe" if c["peoe"] else "")


# ---------------------------------------------------------------------------
# Khai báo bốn nhánh
#
# cot_smiles     : ba cột SMILES thô trong CSV, None nếu không có cấu tử ba.
# doi_ten_cot    : đổi tên cột CSV về tên chuẩn mà phần dựng đặc trưng cần.
#                  Thiếu bước này, nhánh CO₂ từng mất SẠCH nhiệt độ và phần
#                  mol vì hàm nạp điền mặc định 298,15 và 0,5 cho cột không thấy.
# cot_phai_bien_thien : cột mà nếu chỉ có MỘT giá trị duy nhất sau khi nạp thì
#                  chắc chắn đã nạp hỏng, dừng hẳn. Không đưa temperature_k của
#                  Tₑ vào đây vì nhánh đó nhiệt độ chính là mục tiêu.
# cot_vai_tro    : cột ĐỊNH DANH để chia, do nap_du_lieu tạo từ SMILES chuẩn
#                  hoá. CỐ Ý không dùng component*_canonical, vì cột đó chứa
#                  TÊN mà phần dựng đặc trưng dùng để nhận diện nước.
# ---------------------------------------------------------------------------
COT_DINH_DANH = ["id_vai_tro_1", "id_vai_tro_2", "id_vai_tro_3"]

NHANH = {
    "te": {
        # chất lỏng ion KHÔNG được vào nhánh này (xem `visc` để biết vì sao có cờ)
        "loai_cation_tong_hop": True,
        "ten_hien": "Nhiệt độ cộng tinh Tₑ",      # 08/10/2026: thuật ngữ chuẩn (THUAT_NGU_VIET_LUAN_VAN.md); không vào vân tay
        "csv": DU_LIEU / "te_true_natural_product_like_dung_lai_v193.csv",
        "cot_muc_tieu": "target_value",
        "bien_doi": "khong",
        "don_vi": "K",
        "cot_smiles": ["component1_smiles", "component2_smiles", "component3_smiles"],
        "doi_ten_cot": {},
        "cot_phai_bien_thien": ["x1"],
        "cot_vai_tro": COT_DINH_DANH[:2],
        "hon_hop_nang_cao": True,   # 29/09/2026 (tác giả): bật cho CẢ BỐN nhánh — đồng bộ khối vô hướng (41 + 77 cột)
        "them_ap_suat": False,
        "them_x3": False,
        "co_ba_cau_tu": False,
        # ⭐ 15/09/2026 (quyết định của đề tài): khối Tm/ΔHfus cấu tử tinh khiết, ý mượn từ
        #   Escobedo-Monge 2026 — bài đã công bố dùng Tm_HBA/Tm_HBD/Hm_HBA/Hm_HBD
        #   và KHÔNG dùng nhiệt độ đo. Bảng tra: data/training_v2/BANG_TM_HM.csv
        #   (cột `nguon`; nay 269 mục, 268 có Tm). Phủ Tₑ v193: 4.251/4.300 = 98,9 % dòng đủ Tm mọi cấu tử.
        #   ⚠ Tm là HẰNG SỐ THEO CHẤT, tức định danh chất trá hình -> đọc ΔR²
        #     RIÊNG cho từng họ phép chia, đừng đọc số gộp. Ba nhánh kia để False
        #     cho tới khi đo được lợi ích riêng của chúng.
        "them_tm_hm": True,
    },
    "co2": {
        # chất lỏng ion KHÔNG được vào nhánh này (xem `visc` để biết vì sao có cờ)
        "loai_cation_tong_hop": True,
        "ten_hien": "Độ tan CO₂",
        "csv": DU_LIEU / "CO2_database_clean_v168_dedup.csv",
        "cot_muc_tieu": "ln_x",
        "bien_doi": "khong",
        "don_vi": "ln x_CO₂",
        "cot_smiles": ["HBA_smiles", "HBD_smiles", None],
        "doi_ten_cot": {"XHBA": "x1", "XHBD": "x2", "T(K)": "temperature_k",
                        "P(bar)": "pressure_bar"},
        "cot_phai_bien_thien": ["x1", "temperature_k", "pressure_bar"],
        "cot_vai_tro": COT_DINH_DANH[:2],
        "hon_hop_nang_cao": True,   # 29/09/2026 (tác giả): bật cho CẢ BỐN nhánh — đồng bộ khối vô hướng (41 + 77 cột)
        "them_ap_suat": True,
        "them_x3": False,
        "them_tm_hm": False,
        "co_ba_cau_tu": False,
    },
    "visc": {
        # ⚠⚠ CHẤT LỎNG ION: nhánh này CỐ Ý GIỮ (quyết định của đề tài). Đo 16/09/2026 (bản cũ):
        #   **2.760/13.986 dòng (19,7 %)** đang mang cation tổng hợp (v293 nay: 4.315/18.638 dòng chất lỏng ion, chỉ học). Cửa 1 của
        #   `gop_ung_vien_vao_nhanh` từng áp phép soi ấy cho MỌI nhánh nên đã
        #   chặn OAN lô `fluidphase2024` — chặn theo luật của nhánh CO₂/Tₑ.
        "loai_cation_tong_hop": False,
        "ten_hien": "Độ nhớt η",
        # ⭐ 24/09/2026 (đã chốt): chất lỏng ion là dữ liệu huấn luyện PHỤ. Mọi phép chia
        #   chạy trên phần NADES -> tập kiểm tra, chất giữ ra, tập theo dõi dừng sớm CHỈ là
        #   NADES; dòng IL chỉ vào phần HỌC (trừ dòng chạm chất giữ ra). Xem
        #   `engine._tao_phep_chia` và `thi_nghiem_il_co_giup_nades_2409.py`.
        "il_du_lieu_phu": True,
        "csv": DU_LIEU / "viscosity_natural_product_like_filtered_dedup_v293.csv",
        "cot_muc_tieu": "target_value",
        "bien_doi": "log10",
        "don_vi": "log₁₀(η, cP)",
        "cot_smiles": ["component1_smiles", "component2_smiles", "component3_smiles"],
        "doi_ten_cot": {},
        "cot_phai_bien_thien": ["x1", "temperature_k"],
        "cot_vai_tro": COT_DINH_DANH,
        "hon_hop_nang_cao": True,   # 29/09/2026 (tác giả): bật cho CẢ BỐN nhánh — đồng bộ khối vô hướng (41 + 77 cột)
        "them_ap_suat": False,
        # ⚠⚠ BAT dac trung x3, do ngay 12/09/2026: 4.119 tren 10.424 dong
        # (39,5 %) co cau tu ba, trung vi x3 = 0,400 (v293 nay: 7.773 dòng có cấu tử ba, trung vị x3 0,503). Voi them_x3 = False, mo
        # hinh biet CAU TRUC cua cau tu ba qua van tay nhung KHONG biet LUONG
        # cua no — mot he 40 % nuoc va mot he 2 % nuoc cho cung vector. Voi do
        # nhot thi luong dong dung moi la yeu to manh. Dong khong co cau tu ba
        # khong bi anh huong vi x3 = 0 nen ca hai dac trung deu bang 0.
        "them_x3": True,
        "them_tm_hm": False,
        # ⚠⚠ TAT phep chia x3_exact, cung benh voi nhanh cond:
        #   - x3 co trung vi 0,400 va max 0,990. Cau tu ba la THANH PHAN CHINH,
        #     khong phai dong dung moi dang vet ma phep chia nay nham toi.
        #   - Bay dai thiet ke (1-10 % mol) chi hung 556 tren 4.119 dong ba cau
        #     tu = 13,5 %.
        #   - `chia_theo_x3` chia theo DAI THANH PHAN chu khong theo dinh danh
        #     chat, nen RO RI 100 %: dai 0,03 co 4/4 he, dai 0,04 co 7/7, dai
        #     0,10 co 8/8 he nam CA HAI phia. Ro ri theo THIET KE, khong chua
        #     duoc bang nguong.
        # Neu sau nay van muon cau hoi "noi suy theo thanh phan" thi phai chia
        # THEO HE: giu ra vai he, roi hoi mo hinh doan tron duong cong thanh
        # phan cua he bi giu. Do la phep chia MOI, khong phai sua cai cu.
        "co_ba_cau_tu": False,
    },
    "cond": {
        # ⚠⚠ CHẤT LỎNG ION: nhánh này CỐ Ý GIỮ (quyết định của đề tài). Đo 16/09/2026:
        #   một phần đáng kể số dòng mang cation tổng hợp (IL). Cửa 1 của
        #   `gop_ung_vien_vao_nhanh` từng áp phép soi ấy cho MỌI nhánh nên đã
        #   chặn OAN lô `fluidphase2024` — chặn theo luật của nhánh CO₂/Tₑ.
        "loai_cation_tong_hop": False,
        "ten_hien": "Độ dẫn điện σ",
        # ⭐ 24/09/2026 (đã chốt): chất lỏng ion là dữ liệu huấn luyện PHỤ. Mọi phép chia
        #   chạy trên phần NADES -> tập kiểm tra, chất giữ ra, tập theo dõi dừng sớm CHỈ là
        #   NADES; dòng IL chỉ vào phần HỌC (trừ dòng chạm chất giữ ra). Xem
        #   `engine._tao_phep_chia` và `thi_nghiem_il_co_giup_nades_2409.py`.
        "il_du_lieu_phu": True,
        # ⭐ 25/09/2026 (đã chốt phương án A): σ thưa theo CẶP (NADES 42 HBA × 65 HBD) nên một số `giu_ca_hai_*` thiếu
        #   tập kiểm tra -> ngưỡng TỐI THIỂU 8 phép ổn định (nghiệm thu 29/09 thấy 10/12 phép ổn định, số cuối đọc ở tom_tat.json), KHAI trong luận văn. Phép không
        #   ổn định vẫn chạy các hạt giống đủ dữ liệu và ghi "chỉ tham khảo" (engine) — bảng 27 phép chia đồng bộ bốn nhánh (28/09: + 4 ion_hba tham chiếu).
        "n_thuc_dung_toi_thieu": 8,
        "csv": DU_LIEU / "conductivity_combined_natural_product_like_filtered_dedup_v117.csv",
        "cot_muc_tieu": "target_value",
        "bien_doi": "log1p",
        "don_vi": "log1p(σ, mS/cm)",
        "cot_smiles": ["component1_smiles", "component2_smiles", "component3_smiles"],
        "doi_ten_cot": {},
        "cot_phai_bien_thien": ["x1", "temperature_k"],
        "cot_vai_tro": COT_DINH_DANH,
        "hon_hop_nang_cao": True,
        "them_ap_suat": False,
        "them_x3": True,
        "them_tm_hm": False,
        # ⚠⚠ TAT phep chia x3_exact cho nhanh nay, do duoc ngay 12/09/2026:
        #   - 1.341 dong co cau tu ba, nhung x3 co trung vi 0,437 va max 0,985.
        #     Cau tu ba o day la THANH PHAN CHINH, khong phai dong dung moi vet.
        #   - Bay dai thiet ke (1-10 % mol, dung sai 0,005) chi hung 97 dong,
        #     tuc 7,2 % so dong ba cau tu. Dai 1 % va 7 % hung 0 dong.
        #   - `chia_theo_x3` chia theo DAI THANH PHAN chu khong theo dinh danh
        #     chat, nen cung mot he nam CA HAI phia: dai 0,04 co 3 tren 3 he,
        #     dai 0,10 co 4 tren 4. Ro ri theo THIET KE, khong chua bang nguong.
        #   - `kiem_san_sang_train.py cond` ket luan ca bay deu bi loai.
        # Giu `them_x3 = True`: LUONG cau tu ba VAN o trong dac trung. Chi bo
        # phep chia, khong bo thong tin.
        "co_ba_cau_tu": False,
    },
}


def cot_cau_tu_dung_that(nhanh: str, df=None):
    """Trả về danh sách cột cấu tử THẬT SỰ có dữ liệu ở nhánh này.

    ⚠ BẪY THƯỚC ĐO, đã vấp ngày 10/09/2026. Nhánh Tₑ khai ba cột SMILES nhưng
    `component3_smiles` RỖNG TOÀN BỘ 2.212 dòng, vì nhánh này không có hệ ba cấu tử
    (`co_ba_cau_tu = False`, `them_x3 = False`, x3 toàn 0). Thước đo nào đếm ô trống mà
    gộp cả cột đó sẽ báo "2.212 ô trống ở cột bắt buộc" và làm người đọc hoảng.

    Dùng hàm này thay vì tự lấy `cot_smiles`, để không phải nhớ bằng đầu nữa.
    Không truyền df thì quyết theo khai báo `co_ba_cau_tu`; truyền df thì quyết theo
    dữ liệu thật, chặt hơn.
    """
    cot = [c for c in NHANH[nhanh]["cot_smiles"] if c]
    if df is None:
        return cot if NHANH[nhanh].get("co_ba_cau_tu") else cot[:2]
    return [c for c in cot if c in df.columns and df[c].notna().any()]


def danh_sach_phep_chia(nhanh: str):
    """Danh sách phép chia của một nhánh, dạng (tên, kiểu, tham số)."""
    c = NHANH[nhanh]
    ra = [("ngau_nhien", "ngau_nhien", {})]
    for tl in TY_LE_GIU_RA:
        pt = int(tl * 100)
        ra += [
            (f"giu_hba_{pt}", "giu_mot_vai_tro", {"chi_so_cot": 0, "ty_le": tl}),
            (f"giu_hbd_{pt}", "giu_mot_vai_tro", {"chi_so_cot": 1, "ty_le": tl}),
            (f"giu_ca_hai_{pt}", "giu_hai_vai_tro", {"ty_le": tl, "kieu": "va"}),
            (f"giu_mot_trong_hai_{pt}", "giu_hai_vai_tro", {"ty_le": tl, "kieu": "hoac"}),
        ]
    for tang in TANG_TANIMOTO:
        ra += [
            (f"tanimoto_hba_{tang}", "tanimoto", {"chi_so_cot": 0, "tang": tang}),
            (f"tanimoto_hbd_{tang}", "tanimoto", {"chi_so_cot": 1, "tang": tang}),
        ]
    # ⭐ 28/09/2026: giữ NHÓM ion chính ở vai trò HBA
    #   (chia_du_lieu.giu_ion_chinh_mot_vai_tro). Nhóm THAM CHIẾU: không vào R² Thực dụng / R² nhỏ nhất. Chỉ phía HBA: phía HBD
    #   đo thử trùng khít giu_hbd_* ở σ và gần trùng ở CO₂ (muối gần như chỉ ở vai trò HBA) — thêm vào là chạy lại cùng một câu hỏi.
    for tl in TY_LE_GIU_RA:
        ra.append((f"ion_hba_{int(tl * 100)}", "giu_ion_chinh", {"chi_so_cot": 0, "ty_le": tl}))
    if c["co_ba_cau_tu"]:
        for x3 in MUC_X3:
            ra.append((f"x3_exact_{int(round(x3 * 100))}pct", "x3",
                       {"x3_dich": x3, "dung_sai": DUNG_SAI_X3}))
    return ra


def nhom_chi_so(nhanh: str):
    """Nhóm phép chia dùng cho từng chỉ số công bố.

    thuc_dung : trung bình trên nhóm giữ chất mới ở một vai trò hoặc cả hai.
    tong_quat : nhóm thực dụng cộng nhóm phân tầng Tanimoto, lấy cực tiểu.
    mo_rong   : giữ ít nhất một trong hai. KHÔNG vào R² Thực dụng, giá trị
                nhỏ nhất hay Tanimoto khó. Nhưng VẪN có mặt ở bản đồ nhiệt,
                ở đường cong tổng quát hoá, ở cột Số lần dẫn đầu và trong
                ΔR² của khối PEOE. "Không góp vào chỉ số" KHÔNG có nghĩa là
                "không có mặt ở đâu" — câu cũ viết "CHỈ để vẽ bản đồ nhiệt"
                là sai sự thật, và bốn báo cáo đã chép lại nguyên văn.
    tham_chieu_ion : giữ theo ION CHÍNH ở vai trò HBA (28/09/2026). KHÔNG vào R² Thực dụng
                hay R² nhỏ nhất; báo cáo đặt CẠNH giu_hba_* cùng tỉ lệ để đọc khoảng
                cách "muối chưa thấy" -> "ion chưa thấy".
    """
    ten = [t for t, _, _ in danh_sach_phep_chia(nhanh)]
    thuc_dung = [t for t in ten if t.startswith(("giu_hba_", "giu_hbd_", "giu_ca_hai_"))]
    tanimoto = [t for t in ten if t.startswith("tanimoto_")]
    mo_rong = [t for t in ten if t.startswith("giu_mot_trong_hai_")]
    # ⭐ 28/09/2026: giữ theo ion chính — đọc CẠNH giu_hba_* cùng tỉ lệ (muối chưa thấy vs ion chưa thấy); không vào chỉ số xếp hạng.
    tham_chieu_ion = [t for t in ten if t.startswith("ion_hba_")]
    return {
        "thuc_dung": thuc_dung,
        "tong_quat": thuc_dung + tanimoto,
        "tanimoto": tanimoto,
        "mo_rong": mo_rong,
        "tham_chieu_ion": tham_chieu_ion,
    }
