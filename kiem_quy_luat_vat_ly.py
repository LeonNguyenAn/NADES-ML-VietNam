# -*- coding: utf-8 -*-
"""Tính lại các số của phép kiểm quy luật vật lý trên chất chưa gặp CHỈ từ dữ liệu và bảng dự đoán ngoài mẫu của repo, rồi so với
`results/kiem_quy_luat_vat_ly/SO_CONG_BO.json`.

- Mô hình được chọn: bảng `results/du_doan_ngoai_mau/`, mô hình ghép E1 lấy trung bình dự đoán của ba thành viên trên cùng dòng, cùng
  phép chia, cùng hạt giống. Mô hình mốc (chỉ phần mol và điều kiện đo): bảng `results/kiem_quy_luat_vat_ly/du_doan_mo_hinh_moc/`.
- Chỉ dùng các phép giữ riêng chất theo vai ổn định (tên bắt đầu bằng `giu_`, trừ `giu_mot_`). Dự đoán của một điểm có mặt ở nhiều
  phép chia, hạt giống được lấy trung bình.
- Dãy dữ liệu, năng lượng hoạt hóa biểu kiến, độ dốc theo áp suất, đường lỏng, khoảng tin cậy theo nguồn và tương quan riêng phần
  tính bằng chính mã của đề tài: `src/training_v2/phan_tich_quy_luat_bai_bao.py`, `src/training_v2/phan_tich_quy_luat_moc.py`.

Bảng Tₑ không có giá trị thật và thông tin của dòng kiểm tra lấy từ DESignSolvents (dữ liệu không được phân phối lại). Không có tệp Tₑ
đầy đủ thì các số của Tₑ được ghi là CHƯA TÍNH. Có tệp đầy đủ thì chỉ tới bằng `--du-lieu-te`.

Mô hình ghép E1 lưu dự đoán đã làm tròn 6 chữ số sau khi lấy trung bình, còn script lấy trung bình lại từ dự đoán đã làm tròn của
từng thành viên, nên số của Tₑ và độ nhớt có thể lệch vài phần triệu. Lệch không quá 1e-4 được ghi là khớp trong sai số làm tròn.

    python kiem_quy_luat_vat_ly.py
    python kiem_quy_luat_vat_ly.py --du-lieu-te <tệp Tₑ đầy đủ>
"""
from __future__ import annotations

import argparse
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
from src.training_v2 import dac_trung as DT  # noqa: E402
from src.training_v2 import phan_tich_quy_luat_bai_bao as Q  # noqa: E402
from src.training_v2 import phan_tich_quy_luat_moc as M  # noqa: E402

THU_MUC_DD = GOC / "results" / "du_doan_ngoai_mau"
THU_MUC_KQ = GOC / "results" / "kiem_quy_luat_vat_ly"
THU_MUC_DL = GOC / "data" / "raw" / "DATA_SACH_FINAL"
DUNG_SAI = 1e-9
DUNG_SAI_LAM_TRON = 1e-4
THIEU = "CHƯA TÍNH"


def vi_tri_day_du(nh: str, p_day_du):
    """Với Tₑ và tệp đầy đủ: (vị trí trong tệp đầy đủ của từng dòng công khai, của từng dòng định danh DESignSolvents)."""
    for f in sorted(THU_MUC_DL.glob("DESIGNSOLVENTS_DINH_DANH_*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("nhanh") == nh:
            an = pd.read_csv(f.with_suffix(".csv"), usecols=["vi_tri_dong"])["vi_tri_dong"].to_numpy(int)
            n = int(m["so_dong_day_du"])
            cong_khai = np.setdiff1d(np.arange(n), an)
            return cong_khai, an
    return None


def bang_diem(nh: str, tep: list, p_day_du=None):
    """Bảng điểm kiểm tra như `phan_tich_quy_luat_bai_bao.ngoai_mau`: cột dữ liệu, chi_so (khóa điểm), y_that, y_du_doan, phep_chia,
    seed. Trả (bảng, có đủ dòng hay không)."""
    phan = []
    for t in tep:
        d = pd.read_csv(t)
        if "dong_dinh_danh" in d.columns:
            la_an = d["dong_dinh_danh"].notna()
            d["khoa"] = np.where(la_an, -(1 + d["dong_dinh_danh"].fillna(0).astype(int)), d["vi_tri_dong"].fillna(-1).astype(int))
        else:
            d["khoa"] = d["vi_tri_dong"].astype(int)
        d = d[d["phep_chia"].str.startswith("giu_") & ~d["phep_chia"].str.startswith("giu_mot")]
        phan.append(d[["phep_chia", "seed", "on_dinh", "khoa", "y_that", "y_du_doan"]])
    # phép chia ổn định khi mọi thành viên ổn định, chỉ giữ hạt giống có ở mọi thành viên (như tinh_ensemble.py)
    od = pd.concat([p.groupby("phep_chia")["on_dinh"].min() for p in phan], axis=1).min(axis=1)
    hg = set.intersection(*[set(map(tuple, p[["phep_chia", "seed"]].drop_duplicates().to_numpy())) for p in phan])
    g = pd.concat(phan, ignore_index=True)
    g = g[g["phep_chia"].map(od).eq(1) & pd.Series(list(zip(g["phep_chia"], g["seed"])), index=g.index).isin(hg)]
    g = g.groupby(["phep_chia", "seed", "khoa"], sort=False).agg(y_that=("y_that", "first"), y_du_doan=("y_du_doan", "mean"),
                                                                 n_tv=("y_du_doan", "size")).reset_index()
    if (g["n_tv"] != len(phan)).any():
        raise SystemExit("%s: có dòng thiếu dự đoán của một thành viên" % nh)
    if p_day_du is not None and nh == "te":
        CH.NHANH[nh]["csv"] = Path(p_day_du)
        df = DT.nap_du_lieu(nh)
        y = DT.muc_tieu(nh, df)
        ck, an = vi_tri_day_du(nh, p_day_du)
        vt = np.where(g["khoa"] >= 0, ck[g["khoa"].clip(lower=0)], an[(-1 - g["khoa"]).clip(lower=0)])
        g["y_that"] = np.where(g["khoa"] < 0, np.round(y[vt], 6), g["y_that"])
        du = True
    else:
        df = DT.nap_du_lieu(nh)
        du = not (g["khoa"] < 0).any()
        g = g[g["khoa"] >= 0]
        vt = g["khoa"].to_numpy(int)
    d = df.iloc[vt].reset_index(drop=True)
    d["chi_so"] = vt
    for c in ("y_that", "y_du_doan", "phep_chia", "seed"):
        d[c] = g[c].to_numpy()
    d["hon_hop"] = Q.khoa_hon_hop(d)
    return d, du


def tinh(nh: str, d: pd.DataFrame, duoc_chon: bool) -> dict:
    """Cùng các số như `phan_tich_quy_luat_moc.main`."""
    p = M.gop_lan(d)
    c = M.chi_so(nh, p)
    e = c.pop("_e")
    c["ktc95_theo_nguon"] = M.ktc_theo_nguon(nh, e)
    if nh in ("visc", "cond"):
        c["spearman_ea_rieng_khu_muc"] = M.spearman_rieng(e["ea_that"], e["ea_du_doan"], e["muc_that"])
    kq = {"so_lieu": c, "so_diem": len(p)}
    if nh in ("visc", "cond"):
        kq["ea_that_trung_vi"], kq["ea_du_doan_trung_vi"] = float(e["ea_that"].median()), float(e["ea_du_doan"].median())
    if nh == "co2":
        kq["doc_that_trung_vi"], kq["doc_du_doan_trung_vi"] = float(e["doc_that"].median()), float(e["doc_du_doan"].median())
    if not duoc_chon:
        return kq
    cot = "cap" if "cap" in e.columns else "hon_hop"
    kq["so_nguon"] = int(e[cot].str.split("#").str[0].nunique())
    if nh == "co2":
        _ep, et = Q.co2_day(p)
        kq["so_day_nhiet_do"] = len(et)
        kq["so_nguon_nhiet_do"] = int(et["hon_hop"].str.split("#").str[0].nunique())
    if nh == "te":
        cc = e[e["cuc_tieu_trong"]]
        kq["lech_te_min_trung_vi"] = float(np.median(np.abs(cc["te_min_that"] - cc["te_min_du_doan"])))
        nguon = p["doi_chuan"].fillna("").astype(str)
        p = p.assign(cap=nguon + "#" + p["id_vai_tro_1"].astype(str) + "|" + p["id_vai_tro_2"].astype(str))
        giua = []
        for cap in cc["cap"]:
            g = p[(p["cap"] == cap) & (p["x3"].fillna(0) == 0)]
            g = g.assign(x1=g["x1"].round(3)).groupby("x1", as_index=False)["y_du_doan"].mean()
            i = int(np.argmin(g["y_du_doan"]))
            giua.append(0 < i < len(g) - 1)
        kq["ti_le_cuc_tieu_du_doan_nam_giua"] = float(np.mean(giua))
    else:
        tung = []
        for _k, g in d.groupby(["phep_chia", "seed"]):
            c1 = M.chi_so(nh, M.gop_lan(g))
            if c1:
                tung.append((c1["so_day"], c1["dung_chieu"], c1.get("don_dieu")))
        w = np.array([t[0] for t in tung], float)
        kq["tung_luot"] = dict(so_luot=len(tung), so_day=int(w.sum()),
                               dung_chieu=float(np.average([t[1] for t in tung], weights=w)),
                               don_dieu=(float(np.average([t[2] for t in tung], weights=w)) if tung[0][2] is not None else None))
    return kq


def phang(x, tien_to=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from phang(v, tien_to + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from phang(v, tien_to + "[%d]" % i)
    else:
        yield tien_to, x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Tính lại số của phép kiểm quy luật vật lý từ bảng dự đoán ngoài mẫu")
    ap.add_argument("--du-lieu-te", help="tệp dữ liệu Tₑ đầy đủ (có dòng DESignSolvents)")
    a = ap.parse_args(argv)
    cb = json.loads((THU_MUC_KQ / "SO_CONG_BO.json").read_text(encoding="utf-8"))
    w = json.loads((GOC / "NADES_AGENT" / "CAU_HINH_WINNER.json").read_text(encoding="utf-8"))
    dem = {"MATCH": 0, "LÀM TRÒN": 0, "KHÁC": 0, THIEU: 0}
    for nh in ("visc", "cond", "co2", "te"):
        tv = [THU_MUC_DD / ("%s__%s.csv.gz" % (nh, Path(v["thu_muc"]).parent.name)) for v in w[nh]["thanh_vien"]]
        moc = [THU_MUC_KQ / "du_doan_mo_hinh_moc" / ("%s__%s.csv.gz" % (nh, M.MOC[nh]))]
        kq = {}
        du_ca = True
        for ten, tep in (("duoc_chon", tv), ("moc", moc)):
            d, du = bang_diem(nh, tep, a.du_lieu_te)
            du_ca &= du
            kq[ten] = tinh(nh, d, ten == "duoc_chon")
        for k, gt in phang(cb[nh]):
            tinh_ra = dict(phang(kq)).get(k)
            if not du_ca:
                muc = THIEU
            elif gt is None and tinh_ra is None:
                muc = "MATCH"
            elif gt is None or tinh_ra is None:
                muc = "KHÁC"
            else:
                lech = abs(float(tinh_ra) - float(gt))
                muc = "MATCH" if lech <= DUNG_SAI else ("LÀM TRÒN" if lech <= DUNG_SAI_LAM_TRON * max(1.0, abs(float(gt))) else "KHÁC")
            dem[muc] += 1
            print("%s%s  %-9s tính lại %s · công bố %s" % (nh, k, muc, tinh_ra, gt))
    print("KẾT QUẢ: %d số so, %d MATCH, %d khớp trong sai số làm tròn, %d chưa tính lại được, %d KHÁC" % (
        sum(dem.values()), dem["MATCH"], dem["LÀM TRÒN"], dem[THIEU], dem["KHÁC"]))
    return 1 if dem["KHÁC"] else 0


if __name__ == "__main__":
    sys.exit(main())
