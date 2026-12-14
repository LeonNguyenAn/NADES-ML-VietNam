# -*- coding: utf-8 -*-
"""Bộ tính ENSEMBLE E1, E2 — thiết kế chốt TRƯỚC kết quả ở `data/training_v2/GHI_CHU_ENSEMBLE_LUAN_VAN.md`.

⚠ KHUNG dựng sẵn 01/10/2026. Mới kiểm trên kết quả lưới GIẢ,
CHƯA chạy trên lưới thật. Khi lưới một nhánh xong đủ 18 cấu hình: chạy, đọc kết quả, soát lại rồi mới đưa vào báo cáo.

Không huấn luyện thêm. Với mỗi lượt (phép chia, hạt giống):
  1. đọc `du_doan_test` của mọi thành viên, KIỂM `y_that` trùng khít (cùng số dòng, cùng thứ tự) — lệch là DỪNG;
  2. ŷ_E = trung bình cộng dự đoán các thành viên trên THANG MÔ HÌNH (ln x_CO₂, Tₑ K, log₁₀ η, ln(1 + σ));
  3. chấm R², RMSE, MAE bằng `huan_luyen.cham_diem` như mọi cấu hình.
Một lượt chỉ tính khi MỌI thành viên có kết quả hợp lệ ở lượt đó. Gộp lượt thành phép chia, gộp phép chia thành chỉ số bằng đúng
`engine.tinh_chi_so` (cùng luật ổn định, cùng nhóm Thực dụng và Tổng quát).

E1__<nền>[_peoe] = 3 thuật toán (XGBoost, CatBoost, RF) trên cùng biểu diễn (6 ensemble) · E2 = cả 18 cấu hình (1 ensemble).
Không vào ensemble: mốc chi_dieu_kien và tham chiếu khoi_ho_tro.

Ghi `results/modeling_18model_v2/<nhánh>/ENSEMBLE__<tên>/` theo cùng định dạng lưới: `<phép chia>/seed_<s>/ket_qua.json`,
`<phép chia>/tong_hop.json`, `tom_tat.json` (bộ báo cáo và `NADES_AGENT/xuat_goi_winner.py` đọc tệp này).

Chạy từ DES_MPL:
    python src/training_v2/tinh_ensemble.py --nhanh cond              # cả 7 ensemble
    python src/training_v2/tinh_ensemble.py --nhanh cond --ten E2
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from src.training_v2 import cau_hinh as CH       # noqa: E402
from src.training_v2 import engine as EN         # noqa: E402
from src.training_v2 import huan_luyen as HL     # noqa: E402


def danh_sach_ensemble():
    ra = {}
    for nen in CH.NEN_DAC_TRUNG:
        for peoe in (False, True):
            ra["E1__" + nen + ("_peoe" if peoe else "")] = [{"thuat_toan": tt, "nen": nen, "peoe": peoe} for tt in CH.THUAT_TOAN]
    ra["E2"] = CH.luoi_18()
    return ra


def _doc(f: Path):
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _bam(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def tinh(nhanh: str, ten: str, goc_kq: Path, cho_phep_thieu_van_tay: bool = False) -> dict:
    tv = danh_sach_ensemble()[ten]
    ten_tv = [CH.ten_cau_hinh(c) for c in tv]
    # --- chốt chặn vân tay: mọi thành viên cùng dữ liệu, và là dữ liệu hiện hành
    tt_tv = {t: _doc(goc_kq / nhanh / t / "tom_tat.json") for t in ten_tv}
    thieu = [t for t, v in tt_tv.items() if v is None]
    if thieu:
        raise SystemExit("[%s] %s: thành viên chưa có tom_tat.json: %s" % (nhanh, ten, thieu))
    vt = {t: (v.get("chi_so") or {}).get("van_tay") for t, v in tt_tv.items()}
    if any(v is None for v in vt.values()):
        if not cho_phep_thieu_van_tay:
            raise SystemExit("[%s] %s: thành viên thiếu vân tay trong tom_tat.json — từ chối" % (nhanh, ten))
    else:
        bam = {v.get("bam_du_lieu") for v in vt.values()}
        if len(bam) != 1 or bam.pop() != _bam(CH.NHANH[nhanh]["csv"]):
            raise SystemExit("[%s] %s: thành viên khác dữ liệu nhau hoặc khác dữ liệu hiện hành — chạy lại lưới" % (nhanh, ten))
    ra_dir = goc_kq / nhanh / ("ENSEMBLE__" + ten)
    tong_hop = {}
    for ten_pc, _k, _ts in CH.danh_sach_phep_chia(nhanh):
        th_tv = [_doc(goc_kq / nhanh / t / ten_pc / "tong_hop.json") for t in ten_tv]
        if any(x is None for x in th_tv):
            continue
        tham_khao = any(x.get("trang_thai") != "on_dinh" for x in th_tv)
        kq_tv = []
        for t in ten_tv:
            d = {}
            for f in (goc_kq / nhanh / t / ten_pc).glob("seed_*/ket_qua.json"):
                k = _doc(f)
                if vt.get(t) is not None and k.get("van_tay") is not None and k["van_tay"] != vt[t]:
                    continue                      # lượt cũ lệch vân tay: không nhận
                d[int(f.parent.name.split("_")[1])] = k
            kq_tv.append(d)
        cac_seed = sorted(set.intersection(*[set(d) for d in kq_tv])) if kq_tv else []
        r2, n_test = [], []
        for s in cac_seed:
            yt = [np.asarray(d[s]["du_doan_test"]["y_that"], float) for d in kq_tv]
            if any(len(a) != len(yt[0]) or np.abs(a - yt[0]).max() > 1e-6 for a in yt[1:]):
                raise SystemExit("[%s] %s %s seed %d: y_that các thành viên KHÔNG trùng — DỪNG" % (nhanh, ten, ten_pc, s))
            yd = np.mean([np.asarray(d[s]["du_doan_test"]["y_du_doan"], float) for d in kq_tv], axis=0)
            cd = HL.cham_diem(yt[0], yd)
            r2.append(cd["r2"])
            n_test.append(len(yt[0]))
            f_ra = ra_dir / ten_pc / ("seed_%d" % s) / "ket_qua.json"
            f_ra.parent.mkdir(parents=True, exist_ok=True)
            f_ra.write_text(json.dumps({"phep_chia": ten_pc, "seed": s, "test": cd, "thanh_vien": ten_tv,
                                        "du_doan_test": {"y_that": [round(float(v), 6) for v in yt[0]],
                                                         "y_du_doan": [round(float(v), 6) for v in yd]}},
                                       ensure_ascii=False), encoding="utf-8")
        if tham_khao or len(cac_seed) < EN.N_HAT_GIONG_TOI_THIEU:
            th = {"phep_chia": ten_pc, "trang_thai": "khong_on_dinh", "chi_tham_khao": True,
                  "ly_do": "thành viên không ổn định" if tham_khao else "chỉ %d hạt giống đủ mọi thành viên" % len(cac_seed),
                  "r2_tham_khao_tung_hat_giong": [round(v, 4) for v in r2],
                  "r2_tham_khao_trung_binh": float(np.mean(r2)) if r2 else None}
        else:
            th = {"phep_chia": ten_pc, "trang_thai": "on_dinh", "n_hat_giong": len(r2),
                  "r2_trung_binh": float(np.mean(r2)), "r2_do_lech_chuan": float(np.std(r2)),
                  "r2_tung_hat_giong": [round(v, 4) for v in r2], "n_test_trung_binh": float(np.mean(n_test))}
        (ra_dir / ten_pc).mkdir(parents=True, exist_ok=True)
        (ra_dir / ten_pc / "tong_hop.json").write_text(json.dumps(th, ensure_ascii=False, indent=2), encoding="utf-8")
        tong_hop[ten_pc] = th
    cs = EN.tinh_chi_so(nhanh, tong_hop)
    cs.update({"nhanh": nhanh, "ensemble": ten, "thanh_vien": ten_tv,
               "van_tay": {"thanh_vien": vt}, "n_phep_chia_tren_dia": len(tong_hop),
               "n_phep_chia_khai_bao": len(CH.danh_sach_phep_chia(nhanh))})
    ra_dir.mkdir(parents=True, exist_ok=True)
    (ra_dir / "tom_tat.json").write_text(json.dumps(EN._sach_nan({"chi_so": cs, "theo_phep_chia": tong_hop}),
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    return cs


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description="Tính ensemble E1, E2 từ dự đoán đã lưu của lưới")
    ap.add_argument("--nhanh", required=True, choices=sorted(CH.NHANH))
    ap.add_argument("--ten", help="E1__<nền>[_peoe] hoặc E2; bỏ trống = cả 7")
    ap.add_argument("--thu-muc-ket-qua", help="thư mục gốc kết quả lưới (mặc định results/modeling_18model_v2)")
    ap.add_argument("--cho-phep-thieu-van-tay", action="store_true", help="CHỈ cho phép kiểm bằng kết quả giả")
    a = ap.parse_args()
    goc_kq = Path(a.thu_muc_ket_qua) if a.thu_muc_ket_qua else EN.KET_QUA
    for ten in ([a.ten] if a.ten else list(danh_sach_ensemble())):
        try:
            cs = tinh(a.nhanh, ten, goc_kq, a.cho_phep_thieu_van_tay)
            print("  %-26s R² Thực dụng %.4f (%d phép) · trung vị %.4f · nhỏ nhất %.4f" % (
                ten, cs["r2_thuc_dung"], cs["n_phep_chia_thuc_dung"], cs["r2_thuc_dung_trung_vi"], cs["r2_nho_nhat"]))
        except SystemExit as e:
            print("  %-26s BỎ QUA: %s" % (ten, e))


if __name__ == "__main__":
    main()
