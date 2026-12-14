# -*- coding: utf-8 -*-
"""Huấn luyện và XUẤT RA ĐĨA mô hình winner của một nhánh, để dùng cho sàng lọc.

VÌ SAO CẦN
----------
Lưới 18 cấu hình chỉ ghi kết quả JSON, KHÔNG lưu mô hình. Sau khi chốt winner
thì chưa hề tồn tại file mô hình nào của lưới mới. Bốn file .ubj và .cbm còn lại
trong repo đều thuộc cây kết quả ĐỜI TRƯỚC, huấn luyện trên bộ dữ liệu đời trước,
nên không dùng thay được.

⚠⚠ MÔ HÌNH NÀY HỌC TRÊN TRỌN BỘ DỮ LIỆU, KHÔNG CHỪA TẬP KIỂM TRA.
Đó là đúng cho mô hình đem đi dự đoán, và là SAI nếu ai đó lấy điểm số của nó
làm số hiệu năng. R² trong tệp kê khai là R² TRONG MẪU, luôn đẹp một cách vô
nghĩa. Số hiệu năng để báo cáo chỉ có một nguồn hợp lệ là chỉ số Thực dụng của
lưới. Tệp kê khai ghi sẵn cảnh báo này để không ai trích nhầm.

Tập theo dõi để dừng sớm vẫn được tách RA TỪ TẬP HUẤN LUYỆN theo hệ, y hệt lúc
chạy lưới, nên không có rò rỉ từ dữ liệu ngoài vào. Hệ quả phải khai: XGB và
CatBoost KHÔNG học ~15 % số hệ dành cho tập theo dõi; RF học trọn bộ.

⭐ 28/09/2026 (soát mã N4): TỪ CHỐI xuất khi vân tay hiện hành (dữ liệu, mã lõi,
khai báo, siêu tham số, số chiều…) LỆCH vân tay trong `tom_tat.json` của đúng cấu
hình ấy trên lưới — nếu không, mô hình đem sàng lọc có thể khác mô hình đã được
chấm mà không ai biết. Vân tay được ghi vào kê khai.

Chạy từ thư mục gốc DES_MPL:
    python src/training_v2/xuat_mo_hinh_winner.py --nhanh co2 --thuat-toan xgb --nen morgan_only
    python src/training_v2/xuat_mo_hinh_winner.py --nhanh co2 --thuat-toan xgb --nen morgan_only --peoe
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from src.training_v2 import cau_hinh as CH          # noqa: E402
from src.training_v2 import dac_trung as DT         # noqa: E402
from src.training_v2 import huan_luyen as HL        # noqa: E402
from src.training_v2 import engine as EN            # noqa: E402

DUOI_MO_HINH = {"xgb": "ubj", "catboost": "cbm", "rf": "joblib"}


def _bam(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _luu(mo_hinh, thuat_toan: str, dich: Path) -> None:
    if thuat_toan == "rf":
        import joblib
        joblib.dump(mo_hinh, str(dich), compress=3)
    else:
        mo_hinh.save_model(str(dich))


def _tran_bi_cham(nhanh: str, thuat_toan: str, ghi_chu: dict, nen: str = None, peoe: bool = False) -> bool:
    """True nếu mô hình chạy tới hết trần vòng lặp, tức có thể chưa tối ưu."""
    vong = ghi_chu.get("vong_tot_nhat", -1)
    if vong is None or vong < 0:
        return False
    ts = EN.tham_so(nhanh, thuat_toan, nen, peoe)
    tran = ts["n_estimators"] if thuat_toan == "xgb" else ts["iterations"]
    # 29/09 (soát mã lượt 5, N2): cùng ngưỡng với kiem_cham_tran/kiem_nghiem_thu — dừng sớm THẬT cần còn đủ p vòng sau vòng tốt
    #   nhất; ngưỡng cũ `vong >= tran - 1` cho vòng 7.990/8.000 (kiên nhẫn 50) là 'không chạm trần'.
    return vong + ts.get("early_stopping_rounds", 0) >= tran


def main() -> int:
    ap = argparse.ArgumentParser(description="Xuất mô hình winner của một nhánh")
    ap.add_argument("--nhanh", required=True, choices=sorted(CH.NHANH))
    # `BANG_THAM_SO` nằm ở engine chứ không ở cau_hinh — bản cũ dò `CH.BANG_THAM_SO`
    # nên luôn rơi vào nhánh dự phòng. Lấy thẳng từ engine cho đúng nguồn.
    ap.add_argument("--thuat-toan", required=True, choices=sorted(EN.BANG_THAM_SO))
    # 06/10/2026 (tác giả): tham chiếu `khoi_ho_tro` thành ứng viên chọn winner -> xuất được; cùng đường ống lưới
    #   (chay_moc_chi_dieu_kien -> engine.chay_mot_cau_hinh), vân tay vẫn đối chiếu với tom_tat của chính nó.
    ap.add_argument("--nen", required=True, choices=CH.NEN_DAC_TRUNG + ["khoi_ho_tro"])
    ap.add_argument("--peoe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                 line_buffering=True)

    nhanh, tt = args.nhanh, args.thuat_toan
    cau_hinh = {"thuat_toan": tt, "nen": args.nen, "peoe": args.peoe}
    ten_ch = CH.ten_cau_hinh(cau_hinh)
    c = CH.NHANH[nhanh]

    print(f"=== XUẤT MÔ HÌNH WINNER | {c['ten_hien']} | {ten_ch} ===")
    print("⚠ Mô hình học trên TRỌN bộ dữ liệu. R² dưới đây là TRONG MẪU,")
    print("  không phải số hiệu năng. Số hiệu năng lấy từ chỉ số Thực dụng của lưới.\n")

    df = DT.nap_du_lieu(nhanh)
    y = DT.muc_tieu(nhanh, df)
    hop_le = np.isfinite(y)
    if not hop_le.all():
        print(f"  bỏ {int((~hop_le).sum())} dòng có mục tiêu không hợp lệ")
        df = df.loc[hop_le].reset_index(drop=True)
        y = y[hop_le]

    X, meta_dt = DT.dung_dac_trung(nhanh, df, args.nen, args.peoe)
    nhan_he = EN._nhan_he(nhanh, df)
    print(f"  {len(df):,} dòng, {meta_dt['so_chieu']:,} chiều đặc trưng, "
          f"{len(set(nhan_he)):,} hệ")

    # ⭐ Đối chiếu vân tay với kết quả lưới của ĐÚNG cấu hình này (N4, 28/09/2026)
    van_tay = EN._sach_nan(EN._van_tay(nhanh, cau_hinh, len(df), meta_dt["so_chieu"]))
    f_tt = EN.KET_QUA / nhanh / ten_ch / "tom_tat.json"
    if not f_tt.exists():
        print(f"✖ TỪ CHỐI: chưa có {f_tt} — cấu hình chưa chạy lưới, không có số hiệu năng đi kèm.")
        return 2
    vt_luoi = json.loads(f_tt.read_text(encoding="utf-8")).get("chi_so", {}).get("van_tay", {})
    vt_moi = json.loads(json.dumps(van_tay, default=str))
    lech = sorted(k for k in set(vt_moi) | set(vt_luoi) if vt_moi.get(k) != vt_luoi.get(k))
    if lech:
        print(f"✖ TỪ CHỐI: vân tay hiện hành LỆCH lưới ở {lech}. Chạy lại lưới cho cấu hình này trước khi xuất.")
        return 2
    print("  ✅ vân tay khớp kết quả lưới của cấu hình này")

    t0 = time.time()
    ham = HL.BANG_THUAT_TOAN[tt]
    # ⚠⚠ PHẢI qua `EN.tham_so(nhanh, tt)`, KHÔNG đọc thẳng `CH.THAM_SO_*`.
    #   Bản cũ đọc thẳng bảng chung nên mô hình winner xuất ra được huấn luyện
    #   bằng siêu tham số MẶC ĐỊNH CHƯA DÒ, khác hẳn mô hình đã sinh ra con số
    #   của lưới. Với CO₂ `rf` đó là 0,686 với 0,945 — mô hình đem đi sàng lọc
    #   sẽ KÉM HẲN mô hình được báo cáo. Lỗi im lặng, phát hiện 16/09/2026.
    tham_so = EN.tham_so(nhanh, tt, args.nen, args.peoe)
    # ⚠⚠ 26/09/2026: PHẢI truyền mặt nạ học phụ y hệt engine. Bản trước gọi
    # `ham(X, y, seed, tham_so, nhan_he)` nên dòng IL / nhiệt độ giả định / dung dịch
    # nước lọt vào tập theo dõi dừng sớm, trong khi ở lưới chúng CHỈ ở phần học.
    # CO₂/Tₑ không có dòng phụ nên không đổi gì; η (4.202) và σ (3.021) thì có.
    la_phu = EN.mat_na_phu(nhanh, df)
    mo_hinh, ghi_chu = ham(X, y, args.seed, tham_so, nhan_he,
                           (~la_phu) if la_phu.any() else None)
    giay = time.time() - t0

    trong_mau = HL.cham_diem(y, mo_hinh.predict(X))
    cham_tran = _tran_bi_cham(nhanh, tt, ghi_chu, args.nen, args.peoe)

    thu_muc = EN.KET_QUA / nhanh / ten_ch / "MO_HINH_WINNER"
    thu_muc.mkdir(parents=True, exist_ok=True)
    f_mo_hinh = thu_muc / f"mo_hinh.{DUOI_MO_HINH[tt]}"
    _luu(mo_hinh, tt, f_mo_hinh)

    ke_khai = {
        "CANH_BAO": ("Mô hình học trên TRỌN bộ dữ liệu, không chừa tập kiểm tra. "
                     "r2_trong_mau KHÔNG phải số hiệu năng và KHÔNG được đưa vào "
                     "báo cáo, slide hay abstract. Số hiệu năng duy nhất hợp lệ là "
                     "chỉ số Thực dụng của lưới (28 ứng viên, tom_tat.json)."),
        "muc_dich": "dự đoán cho sàng lọc",
        "khai_tap_theo_doi": ("XGB/CatBoost không học ~15 % số hệ dành cho tập theo dõi dừng sớm; RF học trọn bộ."
                              if tt != "rf" else "RF học trọn bộ dữ liệu (không dừng sớm)."),
        "van_tay": van_tay,
        "nhanh": nhanh,
        "cau_hinh": cau_hinh,
        "ten_cau_hinh": ten_ch,
        "seed": args.seed,
        "file_du_lieu": c["csv"].name,
        "bam_du_lieu": _bam(c["csv"]),
        "n_dong": int(len(df)),
        "n_he": int(len(set(nhan_he))),
        "n_dong_hoc_phu": int(la_phu.sum()),
        "so_chieu_dac_trung": int(meta_dt["so_chieu"]),
        "tham_so": {k: v for k, v in tham_so.items()},
        "ghi_chu_huan_luyen": ghi_chu,
        "cham_tran_vong_lap": bool(cham_tran),
        "r2_trong_mau": trong_mau,
        "phien_ban_thu_vien": EN._phien_ban_thu_vien(),
        "bam_khai_bao_chung": EN._bam_khai_bao_chung(nhanh),
        "giay": round(giay, 1),
        "file_mo_hinh": f_mo_hinh.name,
        "bam_mo_hinh": _bam(f_mo_hinh),
    }
    f_ke_khai = thu_muc / "ke_khai.json"
    f_ke_khai.write_text(json.dumps(ke_khai, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    print(f"\n  vòng tốt nhất  {ghi_chu.get('vong_tot_nhat', '-')}"
          f"   n_học {ghi_chu.get('n_hoc', 0):,}"
          f"   n_theo_dõi {ghi_chu.get('n_theo_doi', 0):,}   {giay:.0f}s")
    print(f"  R² TRONG MẪU   {trong_mau['r2']:.4f}   ⚠ không phải số hiệu năng")
    if cham_tran:
        print("  ⚠⚠ CHẠM TRẦN vòng lặp, mô hình có thể chưa tối ưu. Nâng trần rồi chạy lại.")
    else:
        print("  ✅ không chạm trần vòng lặp")
    print(f"\n  mô hình   {f_mo_hinh}")
    print(f"  kê khai   {f_ke_khai}")
    return 1 if cham_tran else 0


if __name__ == "__main__":
    sys.exit(main())
