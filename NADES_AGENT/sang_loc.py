# -*- coding: utf-8 -*-
"""Chạy công cụ Sàng lọc của NADES-Agent (mã, không gọi LLM). Chạy từ DES_MPL.

    python NADES_AGENT/sang_loc.py --huong dien_ly                       # quét đủ cặp CÓ Tm cả hai chất, 25 °C, η ≤ 100 mPa·s
    python NADES_AGENT/sang_loc.py --huong co2                           # hấp thụ, chuyển hoá và lưu trữ CO₂: lượt CHÍNH 40 °C, 5 bar (+ ghi kèm 1 bar)
    python NADES_AGENT/sang_loc.py --huong co2 --T 298.15                # lượt PHỤ 25 °C, để so với các bài sàng lọc COSMO-RS ở 25 °C
    python NADES_AGENT/sang_loc.py --huong co2 --so-sanh-T               # độ bền thứ hạng 40 °C so với 25 °C (đọc hai lượt đã chạy)
    python NADES_AGENT/sang_loc.py --huong dien_ly --gioi-han-cap 500    # chạy THỬ trên 500 cặp bốc ngẫu nhiên
    python NADES_AGENT/sang_loc.py --huong dien_ly --loai-v              # DES loại V (trung tính × trung tính), xếp hạng riêng
    python NADES_AGENT/sang_loc.py --dem                                 # chỉ đếm kho và số cặp, không dự đoán
    python NADES_AGENT/chay_sang_loc_day_du.py                           # LƯỢT ĐẦY ĐỦ tám bước theo thứ tự, nối tiếp được (12/10/2026;
                                                                         #   hoặc nhấp đúp NADES_AGENT/CHAY_SANG_LOC_DAY_DU.cmd)

Các bước của một lượt toàn kho (`nades_agent/sang_loc.py`, CAC_TAC_TU_NADES_AGENT.md mục [3]): dựng kho cấu tử → ghép chất nhận MANG
ĐIỆN × chất cho (trung tính, có nhóm cho H) → bỏ cặp thiếu Tm (THIEU_TM.csv) → Tₑ thô 11 tỉ lệ, bỏ cặp hoá lỏng cao hơn T dùng quá
20 K → điểm cộng tinh cho mọi cặp qua lọc → η ở các tỉ lệ lỏng → σ hoặc độ tan CO₂ → miền áp dụng → Pareto (η thấp, mục tiêu cao),
ngoài miền để riêng → kiểm quy luật vật lý, họ hoá học, SHAP cho ứng viên đầu bảng. `--loai-v`: hai chất trung tính có Tm, lọc cộng
tinh dung dịch lý tưởng, chạy cả hai thứ tự vai, xếp hạng riêng.
sang_loc v1.3 (12/10/2026 chiều, tác giả chọn qua hộp hỏi): (1) chất TRUNG TÍNH có nhiệt độ sôi ở 1 atm dưới 150 °C (`NGUONG_SOI_C`,
bảng data/processed/screening_library/T_SOI_UNG_VIEN.csv, nguồn tạm Wikidata khi PubChem chặn, chất không có số thì giữ) không được
ghép, ở bảng chính lẫn DES loại V; thiếu bảng thì lượt dừng (`can_bang_t_soi`); `--dem` in số chất bị bỏ; (2) miền áp dụng η, σ,
CO₂ kiểm thêm phần mol chất nhận so với dải dữ liệu học, theo đúng thứ tự cấu tử mô hình thấy (DES loại V xét cả hai thứ tự);
(3) LỖI ĐÃ SỬA: thứ tự cấu tử của cặp chưa gặp đặt theo chiều đa số của dữ liệu học (`nades_agent/dung_hang.py`; trước đó theo thứ tự
chữ cái mã định danh, khoảng 55 % cặp bị đảo). Mọi lượt trước v1.3 khác vân tay, kết quả của chúng không trích.
Tệp dòng lệnh này KHÔNG nằm trong vân tay; `nades_agent/sang_loc.py` thì CÓ (băm mã), nên không sửa tệp đó khi lượt đang chạy.

Việc chạy lâu phải khởi động TÁCH khỏi phiên Claude qua WMI (`Invoke-CimMethod Win32_Process Create`, cách bật ở AGENTS.md mục 6;
Start-Process từ công cụ của phiên chết khi ứng dụng Claude tự cập nhật, 09/10), như dò và lưới. Chạy lại cùng tham số là NỐI TIẾP:
mảnh đã xong (cùng vân tay) được đọc lại, đổi mô hình hay tham số thì vân tay khác → thư mục khác, không trộn (từ 11/10/2026 soát
lượt 8, cả số cặp mỗi mảnh `--manh` cũng nằm trong vân tay).
Kết quả: results/sang_loc/<hướng>_<T>K_<vân tay>/ (TOM_TAT_eta<η>.json, XEP_HANG_DAY_DU_eta<η>.csv, TOP_<N>_eta<η>.csv,
TOP_THEO_HO_eta<η>.csv, GIAI_THICH_SHAP_eta<η>.json, NGOAI_MIEN_eta<η>.csv, TRAI_VAT_LY_eta<η>.csv, THIEU_TM.csv, KHO_CAU_TU.csv,
VAN_TAY.json, manh/manh_<chỉ số>.csv và manh/dem_<chỉ số>.json: từ v1.2, số cặp qua lọc thô và số cặp lỏng ở T dùng
của từng mảnh, cộng thành so_cap_qua_loc_tho, so_cap_long_o_T_dung của TOM_TAT).
"""
import argparse
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from nades_agent import sang_loc as SL  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Sàng lọc cặp HBA × HBD cho một hướng ứng dụng")
    ap.add_argument("--huong", choices=sorted(SL.HUONG), default="dien_ly")
    ap.add_argument("--T", type=float, default=None,
                    help="nhiệt độ sử dụng, K (mặc định theo hướng: điện ly 298,15, CO₂ 313,15; đã duyệt 08/10/2026)")
    ap.add_argument("--eta-max", type=float, default=100.0, help="ngưỡng độ nhớt, mPa·s (mặc định 100)")
    ap.add_argument("--P", type=float, default=None,
                    help="áp suất CO₂ dùng xếp hạng, bar (chỉ hướng co2; mặc định 5, đã duyệt 08/10/2026; độ tan ở 1 bar ghi kèm)")
    ap.add_argument("--gioi-han-cap", type=int, help="chỉ chạy N cặp bốc ngẫu nhiên (chạy thử)")
    ap.add_argument("--hat-giong", type=int, default=0)
    ap.add_argument("--trung-tinh-doi", action="store_true", help="thêm mọi cặp trung tính × trung tính, cả hai chiều vai")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--top-k-eutectic", type=int, default=None,
                    help="mặc định (11/10/2026): điểm cộng tinh cho MỌI cặp qua lọc thô; đặt số K để chỉ tính cho K cặp đầu bảng như cách cũ")
    ap.add_argument("--manh", type=int, default=2000, help="số cặp mỗi mảnh lưu giữa chừng")
    ap.add_argument("--loai-v", action="store_true", help="DES loại V: trung tính × trung tính, cả hai thứ tự vai, xếp hạng riêng")
    ap.add_argument("--dem", action="store_true", help="chỉ đếm kho và số cặp")
    ap.add_argument("--chi-nades", action="store_true",          # 13/10/2026 tối (quyết định của đề tài, HAN_CHE G16)
                    help="xếp hạng lại lượt đã chạy chỉ trên cặp có cả hai cấu tử có căn cứ nguồn gốc tự nhiên (đọc mảnh, không dự đoán lại)")
    ap.add_argument("--xep-hang-lai", action="store_true",       # 14/10/2026 (G17)
                    help="xếp hạng lại lượt đã chạy từ mảnh (không dự đoán lại) theo luật hiện hành; DES loại V áp luật G17")
    ap.add_argument("--so-sanh-T", action="store_true",
                    help="so thứ hạng lượt chính với lượt phụ (CO₂: 313,15 K với 298,15 K), không chạy mô hình")
    a = ap.parse_args()
    if a.dem:
        kho = SL.dung_kho()
        cap = SL.dung_cap(kho, a.trung_tinh_doi)
        print("kho %d chất: HBA %d (mang điện %d) · trung tính %d (có nhóm cho H %d) · nguồn: %s"
              % (len(kho), int(kho["vai_hba"].sum()), int((kho["vai_hba"] & kho["mang_dien"]).sum()),
                 int((~kho["mang_dien"]).sum()), int((~kho["mang_dien"] & (kho["so_nhom_cho_h"] >= 1)).sum()),
                 kho["nguon"].value_counts().to_dict()))
        print("có Tm: %d/%d chất" % (int(kho["co_tm"].sum()), len(kho)))
        print("chất trung tính có nhiệt độ sôi trong bảng: %d · sôi dưới %.0f °C (bỏ khỏi ghép cặp, 12/10/2026): %d"
              % (int(kho["t_soi_C"].notna().sum()), SL.NGUONG_SOI_C, int(kho["de_bay_hoi"].sum())))
        print("số cặp: %d · đủ Tm cả hai chất: %d" % (len(cap), len(SL.tach_thieu_tm(kho, cap)[0])))   # 11/10/2026 soát lượt 8
        return 0
    if a.so_sanh_T:
        print(SL.so_sanh_nhiet_do(a.huong, a.T, None, a.eta_max, a.loai_v, a.top))
        return 0
    if a.chi_nades or a.xep_hang_lai:
        print(SL.xep_hang_lai(a.huong, a.T, a.eta_max, a.loai_v, a.chi_nades, a.top))
        return 0
    if a.loai_v:
        tom = SL.chay_loai_v(a.huong, a.T, a.eta_max, a.P, a.gioi_han_cap, a.hat_giong, a.top, a.manh)
    else:
        tom = SL.chay(a.huong, a.T, a.eta_max, a.P, a.gioi_han_cap, a.hat_giong, a.trung_tinh_doi, a.top,
                      a.top_k_eutectic, a.manh)
    print(tom)
    return 0


if __name__ == "__main__":
    sys.exit(main())
