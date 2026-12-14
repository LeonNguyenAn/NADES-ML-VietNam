# -*- coding: utf-8 -*-
"""Việc 2: đặt ngưỡng miền áp dụng và khoảng dự đoán của NADES-Agent từ kết quả LƯỚI (phần dư ngoài mẫu).

Thay ba con số tạm trong mã Agent bằng số đo được trên chất chưa gặp:
  * ngưỡng "cẩn trọng" theo độ giống cấu trúc (thay Tanimoto 0,5 quy ước),
  * vùng biên trạng thái lỏng BIEN_TE_K = RMSE của mô hình Tₑ (thay 10 K),
  * khoảng dự đoán 90 % theo nhóm độ giống (lượng tử 0,9 của |phần dư|, kiểu conformal tách theo chất giữ ra).

Cách làm, cho mô hình thắng của một nhánh (đơn hoặc ensemble, thành viên đọc từ CAU_HINH_WINNER.json hoặc --chon):
  1. Đọc mọi `ket_qua.json` của các phép chia THỰC DỤNG ổn định (giu_hba_*, giu_hbd_*, giu_ca_hai_*) × hạt giống.
  2. Dựng lại đúng phép chia bằng `engine._sinh_du_hat_giong` trên dữ liệu hiện hành để biết dòng nào nằm trong tập kiểm tra,
     và KIỂM `y_that` khớp `y[test_pos]` từng dòng - lệch là dừng (dữ liệu hoặc mã đã khác lúc chạy lưới).
  3. Ensemble: trung bình dự đoán các thành viên ở thang học, sau khi kiểm `y_that` của mọi thành viên trùng nhau.
  4. Mỗi dòng kiểm tra: độ giống = NHỎ NHẤT trên các cấu tử (trừ nước) của Tanimoto lớn nhất tới các cấu tử của tập HỌC lượt đó
     (vân tay Morgan bán kính 2, 2048 bit, cùng cách tính của mien_ap_dung.py).
  5. Chia dòng theo nhóm độ giống, tính RMSE, MAE, lượng tử 0,9 của |phần dư| ở thang học.
  6. Ngưỡng cẩn trọng = cận trên lớn nhất của các nhóm (≥ 30 dòng) có RMSE ≥ HE_SO_CAN_THAN × RMSE của nhóm giống nhất (≥ 50 dòng).

Ghi `NADES_AGENT/MIEN_AP_DUNG.json`; mien_ap_dung.py và tinh_chat.py đọc tệp này nếu có, không có thì dùng ngưỡng tạm.
Chạy từ DES_MPL:
    python NADES_AGENT/hieu_chinh_mien.py --nhanh cond
    python NADES_AGENT/hieu_chinh_mien.py --nhanh cond --chon xgb__rdkit_only_peoe     # chỉ định cấu hình
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nades_agent import GOC_DES, THU_MUC_AGENT     # noqa: E402
from src.training_v2 import cau_hinh as CH         # noqa: E402
from src.training_v2 import dac_trung as DT        # noqa: E402
from src.training_v2 import engine as EN           # noqa: E402

F_RA = THU_MUC_AGENT / "MIEN_AP_DUNG.json"
F_WINNER = THU_MUC_AGENT / "CAU_HINH_WINNER.json"
CAN_NHOM = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0001]
HE_SO_CAN_THAN = 1.5
N_NHOM_TOI_THIEU, N_MOC_TOI_THIEU = 30, 50
THANG = {"te": "Tₑ (K)", "visc": "log10 η", "cond": "ln(1 + σ)", "co2": "ln x_CO₂"}


def thanh_vien(nhanh: str, chon: str = None):
    """Danh sách cấu hình {thuat_toan, nen, peoe} của mô hình thắng."""
    if chon:
        return giai_ten(chon)
    kh = json.loads(F_WINNER.read_text(encoding="utf-8")).get(nhanh) if F_WINNER.exists() else None
    if not kh or kh.get("tam"):
        raise SystemExit("[%s] chưa có mô hình thắng chính thức trong CAU_HINH_WINNER.json - dùng --chon" % nhanh)
    return [{"thuat_toan": v["thuat_toan"], "nen": v["nen"], "peoe": bool(v["peoe"])} for v in kh["thanh_vien"]]


def giai_ten(chon: str):
    """'xgb__rdkit_only_peoe' → 1 cấu hình · 'E1__rdkit_only_peoe' → 3 thuật toán · 'E2' → 18 cấu hình lưới."""
    def tach_nen(s):
        return (s[:-5], True) if s.endswith("_peoe") else (s, False)
    if chon == "E2":
        return [{"thuat_toan": c["thuat_toan"], "nen": c["nen"], "peoe": c["peoe"]} for c in CH.luoi_18()]
    tien_to, _, nen = chon.partition("__")
    nen, peoe = tach_nen(nen)
    if tien_to == "E1":
        return [{"thuat_toan": tt, "nen": nen, "peoe": peoe} for tt in CH.THUAT_TOAN]
    return [{"thuat_toan": tien_to, "nen": nen, "peoe": peoe}]


def _fp(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) and smiles else None
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def do_giong_dong(df, train_pos, test_pos, nho_fp):
    """Độ giống từng dòng kiểm tra tới tập HỌC của lượt đó (min trên cấu tử, max Tanimoto)."""
    from rdkit import DataStructs
    cap = []
    for i in (1, 2, 3):
        cap.append((df["id_vai_tro_%d" % i].astype(str).values, df["smiles%d" % i].values))
    khoa_hoc = {}
    for k, s in cap:
        for kk, ss in zip(k[train_pos], s[train_pos]):
            if kk and kk not in ("nan", "None") and kk not in khoa_hoc:
                khoa_hoc[kk] = ss
    fps_hoc = [f for f in (nho_fp.setdefault(s, _fp(s)) for s in khoa_hoc.values()) if f is not None]
    nuoc = DT._dinh_danh_chat(__import__("pandas").Series(["O"])).iloc[0]
    nho = {}
    ra = np.ones(len(test_pos))
    for j, r in enumerate(test_pos):
        gia_tri = []
        for k, s in cap:
            kk = k[r]
            if not kk or kk in ("nan", "None") or kk == nuoc:
                continue
            if kk in khoa_hoc:
                gia_tri.append(1.0)
                continue
            if kk not in nho:
                f = nho_fp.setdefault(s[r], _fp(s[r]))
                nho[kk] = 0.0 if f is None or not fps_hoc else float(max(DataStructs.BulkTanimotoSimilarity(f, fps_hoc)))
            gia_tri.append(nho[kk])
        ra[j] = min(gia_tri) if gia_tri else 1.0
    return ra


def doc_luot(nhanh, tv, goc_kq):
    """{(phép chia, seed): (y_that, y_du_doan trung bình thành viên)} trên các phép chia thực dụng ổn định của MỌI thành viên."""
    nhom = CH.nhom_chi_so(nhanh)["thuc_dung"]
    luot = {}
    for ten in nhom:
        cac = []
        for c in tv:
            th = goc_kq / nhanh / CH.ten_cau_hinh(c) / ten
            th_hop = th / "tong_hop.json"
            if not th_hop.exists() or json.loads(th_hop.read_text(encoding="utf-8")).get("trang_thai") != "on_dinh":
                cac = None
                break
            cac.append({int(f.parent.name.split("_")[1]): json.loads(f.read_text(encoding="utf-8"))
                        for f in th.glob("seed_*/ket_qua.json")})
        if not cac:
            continue
        for seed in sorted(set.intersection(*[set(d) for d in cac])):
            yt = [np.asarray(d[seed]["du_doan_test"]["y_that"], float) for d in cac]
            if any(len(a) != len(yt[0]) or np.abs(a - yt[0]).max() > 1e-6 for a in yt[1:]):
                raise SystemExit("[%s] %s seed %d: y_that của các thành viên KHÔNG trùng - dừng" % (nhanh, ten, seed))
            yd = np.mean([np.asarray(d[seed]["du_doan_test"]["y_du_doan"], float) for d in cac], axis=0)
            luot[(ten, seed)] = (yt[0], yd)
    return luot


def chay(nhanh, chon=None, goc_kq=None, ghi=True):
    goc_kq = Path(goc_kq) if goc_kq else EN.KET_QUA
    tv = thanh_vien(nhanh, chon)
    df = DT.nap_du_lieu(nhanh)
    y = DT.muc_tieu(nhanh, df)
    ok = np.isfinite(y)
    df, y = df.loc[ok].reset_index(drop=True), y[ok]                  # y hệt engine.chay_mot_cau_hinh
    luot = doc_luot(nhanh, tv, goc_kq)
    if not luot:
        raise SystemExit("[%s] không có lượt nào của phép chia thực dụng ổn định cho %s" % (nhanh, [CH.ten_cau_hinh(c) for c in tv]))
    kieu = {t: (k, ts) for t, k, ts in CH.danh_sach_phep_chia(nhanh)}
    nho_fp, sim, ph = {}, [], []
    for ten in sorted({t for t, _ in luot}):
        k, ts = kieu[ten]
        cac_seed, _ = EN._sinh_du_hat_giong(nhanh, df, k, ts)
        for seed, train_pos, test_pos, _meta in cac_seed:
            if (ten, seed) not in luot:
                continue
            yt, yd = luot[(ten, seed)]
            if len(test_pos) != len(yt) or np.abs(np.round(y[test_pos], 6) - yt).max() > 1e-5:
                raise SystemExit("[%s] %s seed %d: dựng lại phép chia KHÔNG khớp y_that - dữ liệu hoặc mã đã khác lúc chạy lưới" % (nhanh, ten, seed))
            sim.append(do_giong_dong(df, train_pos, test_pos, nho_fp))
            ph.append(yd - yt)
    sim, ph = np.concatenate(sim), np.concatenate(ph)
    a = np.abs(ph)

    def tk(m):
        return {"n": int(m.sum()), "rmse": float(np.sqrt(np.mean(ph[m] ** 2))) if m.any() else None,
                "mae": float(a[m].mean()) if m.any() else None, "q90_abs": float(np.quantile(a[m], 0.9)) if m.any() else None}
    bang = [{"khoang": [CAN_NHOM[i], min(CAN_NHOM[i + 1], 1.0)], **tk((sim >= CAN_NHOM[i]) & (sim < CAN_NHOM[i + 1]))}
            for i in range(len(CAN_NHOM) - 1)]
    moc = next((b for b in reversed(bang) if b["n"] >= N_MOC_TOI_THIEU), None)
    nguong = 0.0
    if moc:
        for b in bang:
            if b["n"] >= N_NHOM_TOI_THIEU and b is not moc and b["rmse"] >= HE_SO_CAN_THAN * moc["rmse"]:
                nguong = max(nguong, b["khoang"][1])
    ra = {"nhanh": nhanh, "cau_hinh": [CH.ten_cau_hinh(c) for c in tv], "thang": THANG[nhanh],
          "n_luot": len(luot), "n_dong": int(len(ph)), "tong": tk(np.ones(len(ph), bool)), "bang_theo_do_giong": bang,
          "nhom_moc": moc["khoang"] if moc else None, "he_so_can_than": HE_SO_CAN_THAN,
          "nguong_can_than": nguong, "luat": ("cận trên lớn nhất của nhóm (≥ %d dòng) có RMSE ≥ %.1f × RMSE nhóm giống nhất (≥ %d dòng)"
                                              % (N_NHOM_TOI_THIEU, HE_SO_CAN_THAN, N_MOC_TOI_THIEU)),
          "nguon": str(goc_kq), "ngay": datetime.now().isoformat(timespec="minutes")}
    if nhanh == "te":
        ra["bien_te_K"] = ra["tong"]["rmse"]
    if ghi:
        tat_ca = json.loads(F_RA.read_text(encoding="utf-8")) if F_RA.exists() else {}
        tat_ca[nhanh] = ra
        F_RA.write_text(json.dumps(tat_ca, ensure_ascii=False, indent=2), encoding="utf-8")
    return ra


def in_bao_cao(ra):
    print("=== %s · %s · thang %s · %d lượt · %d dòng kiểm tra ===" % (ra["nhanh"], " + ".join(ra["cau_hinh"]), ra["thang"],
                                                                     ra["n_luot"], ra["n_dong"]))
    print("  tổng: RMSE %.4f · MAE %.4f · q90 |phần dư| %.4f" % (ra["tong"]["rmse"], ra["tong"]["mae"], ra["tong"]["q90_abs"]))
    for b in ra["bang_theo_do_giong"]:
        if b["n"]:
            print("  độ giống [%.1f, %.1f): %6d dòng · RMSE %.4f · MAE %.4f · q90 %.4f" % (b["khoang"][0], b["khoang"][1], b["n"],
                                                                                       b["rmse"], b["mae"], b["q90_abs"]))
    print("  → ngưỡng cẩn trọng: độ giống < %.1f  (%s)" % (ra["nguong_can_than"], ra["luat"]))
    if "bien_te_K" in ra:
        print("  → BIEN_TE_K = %.2f K" % ra["bien_te_K"])


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description="Đặt ngưỡng miền áp dụng NADES-Agent từ kết quả lưới")
    ap.add_argument("--nhanh", required=True, choices=sorted(CH.NHANH))
    ap.add_argument("--chon", help="tên cấu hình, E1__<nền>, hoặc E2; mặc định đọc CAU_HINH_WINNER.json")
    ap.add_argument("--thu-muc-ket-qua", help="thư mục gốc kết quả lưới (mặc định results/modeling_18model_v2)")
    ap.add_argument("--khong-ghi", action="store_true")
    a = ap.parse_args()
    in_bao_cao(chay(a.nhanh, a.chon, a.thu_muc_ket_qua, ghi=not a.khong_ghi))
