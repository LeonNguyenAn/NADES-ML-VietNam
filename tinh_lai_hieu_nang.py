# -*- coding: utf-8 -*-
"""Tính lại hiệu năng công bố của bốn mô hình được chọn CHỈ từ bảng dự đoán ngoài mẫu `results/du_doan_ngoai_mau/`, rồi so với
`tom_tat.json`, `NADES_AGENT/CAU_HINH_WINNER.json` và sai số gộp ở `NADES_AGENT/MIEN_AP_DUNG.json`.

Luật dùng lại nguyên mã của đề tài: R² từng lượt bằng `huan_luyen.cham_diem`, phép chia ổn định và chỉ số (R² trung bình, trung vị,
trọng số theo cỡ tập kiểm tra, R² nhỏ nhất) bằng `engine.tinh_chi_so` với nhóm phép chia của `cau_hinh.nhom_chi_so`; mô hình ghép E1
theo cách của `tinh_ensemble.py` (trung bình dự đoán ba thành viên trên các hạt giống chung, phép chia chỉ ổn định khi mọi thành viên
ổn định); sai số gộp theo `NADES_AGENT/hieu_chinh_mien.py` (phép giữ riêng chất theo vai mà mọi thành viên ổn định).

Bảng Tₑ không có giá trị thật của dòng kiểm tra lấy từ DESignSolvents (cột `dong_dinh_danh`, dữ liệu không được phân phối lại). Số nào
cần các giá trị đó được ghi là CHƯA TÍNH (chưa tính lại được), không tính là KHÁC. Có tệp Tₑ đầy đủ thì chỉ tới bằng `--du-lieu-te`
(hoặc đặt bản đầy đủ thay bản công khai trong `data/raw/DATA_SACH_FINAL/`): script lấy giá trị thật từ tệp đó và tính lại đủ.

    python tinh_lai_hieu_nang.py
    python tinh_lai_hieu_nang.py --du-lieu-te <tệp Tₑ đầy đủ>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
GOC = Path(__file__).resolve().parent
for _p in (str(GOC / "NADES_AGENT"), str(GOC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from src.training_v2 import cau_hinh as CH  # noqa: E402
from src.training_v2 import engine as EN  # noqa: E402
from src.training_v2 import huan_luyen as HL  # noqa: E402

THU_MUC = GOC / "results" / "du_doan_ngoai_mau"
THU_MUC_DL = GOC / "data" / "raw" / "DATA_SACH_FINAL"
DUNG_SAI = 1e-6
DUNG_SAI_LAM_TRON = 1e-5
THIEU = "CHƯA TÍNH"


class BangSo:
    def __init__(self):
        self.dong = []

    def so(self, mo_hinh, nhan, tinh, cong_bo, phai_trung=False, thieu=False):
        if thieu:
            self.dong.append((THIEU, mo_hinh, nhan, None, cong_bo, None))
            return
        if tinh is None and cong_bo is None:
            return
        if tinh is None or cong_bo is None:
            self.dong.append(("KHÁC", mo_hinh, nhan, tinh, cong_bo, float("inf")))
            return
        d = abs(float(tinh) - float(cong_bo))
        muc = "MATCH" if d <= DUNG_SAI else ("LÀM TRÒN" if d <= DUNG_SAI_LAM_TRON and not phai_trung else "KHÁC")
        self.dong.append((muc, mo_hinh, nhan, tinh, cong_bo, d))


def gia_tri_an(nh: str, p_day_du):
    """{thứ tự dòng định danh: y thật trên thang huấn luyện} lấy từ tệp đầy đủ, hoặc None khi không có tệp đầy đủ."""
    meta = None
    for f in sorted(THU_MUC_DL.glob("DESIGNSOLVENTS_DINH_DANH_*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("nhanh") == nh:
            meta, f_dd = m, f.with_suffix(".csv")
    if meta is None:
        return None
    if p_day_du is None:
        p = THU_MUC_DL / meta["tep"]
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256_ban_day_du"]:
            return None
    else:
        p = Path(p_day_du)
        if hashlib.sha256(p.read_bytes()).hexdigest() != meta["sha256_ban_day_du"]:
            print("⚠ %s không phải bản đầy đủ mô hình đã học (SHA-256 lệch %s), số tính lại sẽ lệch số công bố" % (
                p, meta["sha256_ban_day_du"][:16]))
    df = pd.read_csv(p, low_memory=False)
    if len(df) != int(meta["so_dong_day_du"]):
        raise SystemExit("%s có %d dòng, bản đầy đủ cần %d dòng" % (p, len(df), meta["so_dong_day_du"]))
    c = CH.NHANH[nh]
    y = pd.to_numeric(df[c["cot_muc_tieu"]], errors="coerce").to_numpy(float)
    if c["bien_doi"] == "log10":
        y = np.log10(y)
    elif c["bien_doi"] == "log1p":
        y = np.log1p(y)
    vt = pd.read_csv(f_dd, usecols=["vi_tri_dong"])["vi_tri_dong"].to_numpy(int)
    print("Tₑ: lấy giá trị thật của %d dòng DESignSolvents từ %s" % (len(vt), p))
    return {k: float(np.round(y[v], 6)) for k, v in enumerate(vt)}


def doc_bang(nh: str, cfg: str, an=None) -> dict:
    """{phép chia: {"on_dinh": bool, "seed": {seed: (khoá dòng, y thật, y dự đoán)}}}. Khoá dòng là vị trí trong tệp công khai,
    hoặc -(1 + thứ tự dòng định danh) với dòng DESignSolvents. y thật của dòng DESignSolvents là NaN khi không có `an`."""
    d = pd.read_csv(THU_MUC / ("%s__%s.csv.gz" % (nh, cfg)))
    if "dong_dinh_danh" in d.columns:
        la_an = d["dong_dinh_danh"].notna()
        k = d["dong_dinh_danh"].fillna(0).astype(int)
        d["vi_tri_dong"] = np.where(la_an, -(1 + k), d["vi_tri_dong"].fillna(-1)).astype(int)
        if an is not None:
            d.loc[la_an, "y_that"] = k[la_an].map(an).to_numpy(float)
    ra = {}
    for (ten, s), g in d.groupby(["phep_chia", "seed"], sort=False):
        v = ra.setdefault(ten, {"on_dinh": bool(g["on_dinh"].iloc[0]), "seed": {}})
        v["seed"][int(s)] = (g["vi_tri_dong"].to_numpy(int), g["y_that"].to_numpy(float), g["y_du_doan"].to_numpy(float))
    return ra


def _r2(yt, yd):
    return None if np.isnan(yt).any() else HL.cham_diem(yt, yd)["r2"]


def _gop(r2: list, n: list, on_dinh: bool) -> dict:
    thieu = any(r is None for r in r2)
    if on_dinh:
        return {"trang_thai": "on_dinh", "n_hat_giong": len(r2), "r2_trung_binh": None if thieu else float(np.mean(r2)),
                "n_test_trung_binh": float(np.mean(n)), "thieu": thieu}
    return {"trang_thai": "khong_on_dinh", "chi_tham_khao": True, "thieu": thieu,
            "r2_tham_khao_trung_binh": None if thieu else (float(np.mean(r2)) if r2 else None)}


def tong_hop_don(bang: dict) -> dict:
    th = {}
    for ten, v in bang.items():
        r2 = [_r2(yt, yd) for _, yt, yd in v["seed"].values()]
        n = [len(yt) for _, yt, _ in v["seed"].values()]
        th[ten] = _gop(r2, n, v["on_dinh"] and len(r2) >= EN.N_HAT_GIONG_TOI_THIEU)
    return th


def ghep_e1(bang_tv: list) -> dict:
    ra = {}
    for ten in set.intersection(*[set(b) for b in bang_tv]):
        chung = sorted(set.intersection(*[set(b[ten]["seed"]) for b in bang_tv]))
        seed = {}
        for s in chung:
            vt0, yt0, _ = bang_tv[0][ten]["seed"][s]
            for b in bang_tv[1:]:
                vt, yt, _ = b[ten]["seed"][s]
                if len(vt) != len(vt0) or (vt != vt0).any() or (np.isnan(yt) != np.isnan(yt0)).any() or \
                        (np.abs(yt - yt0)[~np.isnan(yt0)] > 1e-6).any():
                    raise SystemExit("%s seed %d: dòng kiểm tra của các thành viên không trùng" % (ten, s))
            seed[s] = (vt0, yt0, np.mean([b[ten]["seed"][s][2] for b in bang_tv], axis=0))
        ra[ten] = {"on_dinh": all(b[ten]["on_dinh"] for b in bang_tv) and len(chung) >= EN.N_HAT_GIONG_TOI_THIEU, "seed": seed}
    return ra


def chi_so(nh: str, th: dict):
    """(chỉ số như engine.tinh_chi_so, tập khoá chưa tính lại được). Khi một phép chia ổn định thiếu R², số phép chia vẫn đếm
    được (R² tạm đặt 0 chỉ để đếm), còn các R² gộp phụ thuộc phép chia đó thì chưa tính lại được."""
    nhom = CH.nhom_chi_so(nh)
    tam = {t: (dict(v, r2_trung_binh=0.0) if v.get("thieu") and v["trang_thai"] == "on_dinh" else v) for t, v in th.items()}
    cs = EN.tinh_chi_so(nh, tam)
    thieu = set()
    if any(th.get(t, {}).get("thieu") and th[t]["trang_thai"] == "on_dinh" for t in nhom["thuc_dung"]):
        thieu |= {"r2_thuc_dung", "r2_thuc_dung_trung_vi", "r2_thuc_dung_trong_so_n_test"}
    if any(th.get(t, {}).get("thieu") and th[t]["trang_thai"] == "on_dinh" for t in nhom["tong_quat"]):
        thieu.add("r2_nho_nhat")
    return cs, thieu


def so_tong_hop(bs: BangSo, mo_hinh: str, th: dict, tom_tat: dict, phai_trung: bool) -> None:
    for ten, v in th.items():
        cb = tom_tat["theo_phep_chia"].get(ten, {})
        if v["trang_thai"] == "on_dinh":
            bs.so(mo_hinh, "%s R²" % ten, v["r2_trung_binh"], cb.get("r2_trung_binh"), phai_trung, v["thieu"])
            bs.so(mo_hinh, "%s số dòng kiểm tra TB" % ten, v["n_test_trung_binh"], cb.get("n_test_trung_binh"), True)
        elif cb.get("r2_tham_khao_trung_binh") is not None:
            bs.so(mo_hinh, "%s R² tham khảo" % ten, v["r2_tham_khao_trung_binh"], cb.get("r2_tham_khao_trung_binh"), phai_trung,
                  v["thieu"])
    cb = tom_tat["chi_so"]
    cs, thieu = chi_so(tom_tat["chi_so"]["nhanh"], th)
    for k in ("r2_thuc_dung", "r2_thuc_dung_trung_vi", "r2_thuc_dung_trong_so_n_test", "r2_nho_nhat"):
        bs.so(mo_hinh, k, cs[k], cb.get(k), phai_trung, k in thieu)
    for k in ("n_phep_chia_thuc_dung", "n_phep_chia_tong_quat"):
        bs.so(mo_hinh, k, cs[k], cb.get(k), True)


def main(argv=None) -> int:
    if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Tính lại hiệu năng công bố từ bảng dự đoán ngoài mẫu")
    ap.add_argument("--du-lieu-te", help="tệp dữ liệu Tₑ đầy đủ (có dòng DESignSolvents) để lấy giá trị thật của các dòng đó")
    a = ap.parse_args(argv)
    w = json.loads((GOC / "NADES_AGENT" / "CAU_HINH_WINNER.json").read_text(encoding="utf-8"))
    mien = json.loads((GOC / "NADES_AGENT" / "MIEN_AP_DUNG.json").read_text(encoding="utf-8"))
    bs = BangSo()
    for nh, kh in w.items():
        an = gia_tri_an(nh, a.du_lieu_te if nh == "te" else None)
        tv = [Path(v["thu_muc"]).parent for v in kh["thanh_vien"]]
        bang_tv = []
        for p in tv:
            b = doc_bang(nh, p.name, an)
            bang_tv.append(b)
            tt = json.loads((GOC / p / "tom_tat.json").read_text(encoding="utf-8"))
            tt["chi_so"].setdefault("nhanh", nh)
            so_tong_hop(bs, "%s/%s" % (nh, p.name), tong_hop_don(b), tt, phai_trung=False)
        if kh["loai"] == "ensemble":
            e1 = ghep_e1(bang_tv)
            th = {}
            for ten, v in e1.items():
                r2 = [_r2(yt, yd) for _, yt, yd in v["seed"].values()]
                n = [len(yt) for _, yt, _ in v["seed"].values()]
                th[ten] = _gop(r2, n, v["on_dinh"])
            tt = json.loads((GOC / kh["hieu_nang"]["nguon"]).read_text(encoding="utf-8"))
            tt["chi_so"].setdefault("nhanh", nh)
            so_tong_hop(bs, "%s/%s" % (nh, kh["ten"]), th, tt, phai_trung=True)
        else:
            th = tong_hop_don(bang_tv[0])
        cs, thieu = chi_so(nh, th)
        for k in ("r2_thuc_dung", "r2_thuc_dung_trung_vi", "r2_thuc_dung_trong_so_n_test", "r2_nho_nhat"):
            bs.so("%s/%s (CAU_HINH_WINNER)" % (nh, kh["ten"]), k, cs[k], kh["hieu_nang"].get(k), kh["loai"] == "ensemble", k in thieu)
        bs.so("%s/%s (CAU_HINH_WINNER)" % (nh, kh["ten"]), "n_phep_chia_thuc_dung", cs["n_phep_chia_thuc_dung"],
              kh["hieu_nang"].get("n_phep_chia_thuc_dung"), True)
        # sai số gộp trên chất chưa gặp (MIEN_AP_DUNG.json, khoá tong), luật của hieu_chinh_mien.py
        ph = []
        for ten in CH.nhom_chi_so(nh)["thuc_dung"]:
            if not all(ten in b and b[ten]["on_dinh"] for b in bang_tv):
                continue
            for s in sorted(set.intersection(*[set(b[ten]["seed"]) for b in bang_tv])):
                yt = bang_tv[0][ten]["seed"][s][1]
                yd = np.mean([b[ten]["seed"][s][2] for b in bang_tv], axis=0)
                ph.append(yd - yt)
        ph = np.concatenate(ph)
        tong = mien[nh]["tong"]
        mh = "%s/%s (MIEN_AP_DUNG)" % (nh, kh["ten"])
        thieu_ph = bool(np.isnan(ph).any())
        bs.so(mh, "số dự đoán", len(ph), tong["n"], True)
        bs.so(mh, "RMSE", None if thieu_ph else float(np.sqrt(np.mean(ph ** 2))), tong["rmse"], True, thieu_ph)
        bs.so(mh, "MAE", None if thieu_ph else float(np.abs(ph).mean()), tong["mae"], True, thieu_ph)
        bs.so(mh, "lượng tử 0,9 sai số tuyệt đối", None if thieu_ph else float(np.quantile(np.abs(ph), 0.9)), tong["q90_abs"], True,
              thieu_ph)
    dem = {}
    for muc, mo_hinh, *_ in bs.dong:
        dem.setdefault(mo_hinh, {}).setdefault(muc, 0)
        dem[mo_hinh][muc] += 1
    for mo_hinh, d in dem.items():
        print("%-58s %s" % (mo_hinh, " · ".join("%s %d" % (k, v) for k, v in sorted(d.items()))))
    lech = [x for x in bs.dong if x[0] not in ("MATCH", THIEU)]
    if lech:
        print("\nCác số không trùng tới 1e-6 (LÀM TRÒN: lệch không quá 1e-5, do dự đoán lưu làm tròn 6 chữ số):")
        for muc, mo_hinh, nhan, tinh, cong_bo, d in lech:
            print("  %-9s %-40s %-34s tính lại %.9g · công bố %.9g · lệch %.2g" % (muc, mo_hinh, nhan, float(tinh), float(cong_bo), d))
    n_thieu = sum(1 for x in bs.dong if x[0] == THIEU)
    if n_thieu:
        print("\n%d số chưa tính lại được vì bảng không có giá trị thật của dòng kiểm tra lấy từ DESignSolvents (dữ liệu không được "
              "phân phối lại, results/du_doan_ngoai_mau/README.md). Có tệp Tₑ đầy đủ thì chạy lại với --du-lieu-te." % n_thieu)
    khac = sum(1 for x in bs.dong if x[0] == "KHÁC")
    print("\nKẾT QUẢ: %d số so, %d MATCH, %d khớp trong sai số làm tròn, %d chưa tính lại được, %d KHÁC" % (
        len(bs.dong), sum(1 for x in bs.dong if x[0] == "MATCH"), sum(1 for x in bs.dong if x[0] == "LÀM TRÒN"), n_thieu, khac))
    return 1 if khac else 0


if __name__ == "__main__":
    sys.exit(main())
