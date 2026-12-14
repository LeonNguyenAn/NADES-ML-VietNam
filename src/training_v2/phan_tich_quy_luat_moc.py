# -*- coding: utf-8 -*-
"""17/11/2026 (soát độc lập báo cáo mô hình, mục A3 đến A5, B12): thêm MỐC SO SÁNH cho phép kiểm quy luật vật lý của
phan_tich_quy_luat_bai_bao.py, vẫn chỉ đọc dự đoán ngoài mẫu đã lưu, không huấn luyện lại.
1. Mô hình mốc (chỉ phần mol và điều kiện đo) chạy cùng phép kiểm: nếu mốc cũng đúng chiều 100% thì "đúng chiều" chỉ là hiệu ứng trung
   bình của nhiệt độ, áp suất; chỉ số phân biệt hỗn hợp là hệ số Spearman của Eₐ, độ dốc giữa các dãy.
2. Từng lượt chạy riêng (không lấy trung bình dự đoán qua các phép chia, hạt giống): tỉ lệ đúng chiều, đơn điệu.
3. Mốc hằng số: MAE của Eₐ, độ dốc khi đoán mọi dãy bằng trung vị thực nghiệm (và độ dốc 1 với CO₂).
4. Nhiệt độ cộng tinh: tỉ lệ dãy có cực tiểu dự đoán nằm giữa, mốc đoán vị trí cực tiểu 0,5.
5. Số nguồn của các dãy.
Ra: results/quy_luat_bai_bao_1711/MOC_SO_SANH.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
from src.training_v2 import engine as EN                    # noqa: E402
from src.training_v2 import phan_tich_quy_luat_bai_bao as Q  # noqa: E402

MOC = {"te": "xgb__chi_dieu_kien", "visc": "catboost__chi_dieu_kien", "cond": "catboost__chi_dieu_kien", "co2": "rf__chi_dieu_kien"}


def bang_diem(n, thu_muc=None):
    goc = Q.thu_muc_kq
    if thu_muc:
        Q.thu_muc_kq = lambda _n: EN.KET_QUA / _n / thu_muc
    try:
        d = Q.ngoai_mau(n)
    finally:
        Q.thu_muc_kq = goc
    d["hon_hop"] = Q.khoa_hon_hop(d)
    return d


def chi_so(n, p):
    """p: bảng điểm (đã gộp hoặc một lượt). Trả dict chỉ số theo tính chất."""
    if n in ("visc", "cond"):
        e = Q.ea_day(n, p)
        if not len(e):
            return None
        chieu = -1 if n == "visc" else 1
        ro = e[(e["rho_t_that"] * chieu) > 0.5]
        return dict(so_day=len(e), dung_chieu=float(((ro["rho_t_du_doan"] * chieu) > 0).mean()),
                    don_dieu=float(((ro["rho_t_du_doan"] * chieu) >= 0.999).mean()),
                    spearman_ea=float(spearmanr(e["ea_that"], e["ea_du_doan"])[0]),
                    mae_ea=float(np.mean(np.abs(e["ea_that"] - e["ea_du_doan"]))),
                    mae_ea_hang_so=float(np.mean(np.abs(e["ea_that"] - e["ea_that"].median()))), _e=e)
    if n == "co2":
        ep, et = Q.co2_day(p)
        if not len(ep):
            return None
        rp = ep[ep["doc_that"] > 0.1]
        rt = et[et["rho_t_that"] < -0.5] if len(et) else et
        return dict(so_day=len(ep), dung_chieu=float((rp["doc_du_doan"] > 0).mean()),
                    dung_chieu_t=float((rt["rho_t_du_doan"] < 0).mean()) if len(rt) else None,
                    spearman_doc=float(spearmanr(ep["doc_that"], ep["doc_du_doan"])[0]),
                    mae_doc=float(np.mean(np.abs(ep["doc_that"] - ep["doc_du_doan"]))),
                    mae_doc_hang_so=float(np.mean(np.abs(ep["doc_that"] - ep["doc_that"].median()))),
                    mae_doc_bang_1=float(np.mean(np.abs(ep["doc_that"] - 1.0))), _e=ep)
    t = Q.te_day(p)
    c = t[t["cuc_tieu_trong"]]
    return dict(so_day=len(t), rho_trung_vi=float(t["rho"].median()), so_day_cuc_tieu_trong=len(c),
                ti_le_rho_duoi_0_8=float((c["rho"] < 0.8).mean()),
                lech_x_min=float(np.median(np.abs(c["x_min_that"] - c["x_min_du_doan"]))),
                lech_x_min_moc_0_5=float(np.median(np.abs(c["x_min_that"] - 0.5))), _e=t)


def _nguon(e):
    cot = "cap" if "cap" in e.columns else "hon_hop"
    return e[cot].str.split("#").str[0]


def chi_so_e(n, e):
    """Các chỉ số dùng để lấy khoảng tin cậy, tính trên bảng dãy e."""
    if n in ("visc", "cond"):
        return {"spearman_ea": spearmanr(e["ea_that"], e["ea_du_doan"])[0]}
    if n == "co2":
        return {"spearman_doc": spearmanr(e["doc_that"], e["doc_du_doan"])[0]}
    return {"rho_trung_vi": float(e["rho"].median())}


def ktc_theo_nguon(n, e, B=1000, hat=20261117):
    """Khoảng tin cậy 95% lấy mẫu lại theo NGUỒN (các dãy cùng nguồn không độc lập)."""
    rng = np.random.default_rng(hat)
    ng = _nguon(e).to_numpy()
    ds = np.unique(ng)
    nhom = {k: np.where(ng == k)[0] for k in ds}
    mau = []
    for _ in range(B):
        chon = rng.choice(ds, size=len(ds), replace=True)
        idx = np.concatenate([nhom[k] for k in chon])
        mau.append(chi_so_e(n, e.iloc[idx]))
    return {k: [float(np.percentile([m[k] for m in mau], 2.5)), float(np.percentile([m[k] for m in mau], 97.5))] for k in mau[0]}


def spearman_rieng(x, y, z):
    """Tương quan hạng riêng phần của x và y khi khử z."""
    from scipy.stats import rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    r = np.corrcoef([rx, ry, rz])
    return float((r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2)))


def gop_lan(d):
    cot = [c for c in ("temperature_k", "pressure_bar", "x1", "x2", "x3", "doi_chuan", "id_vai_tro_1", "id_vai_tro_2",
                       "nhiet_do_gia_dinh", "component1_pure_tmelt_k", "component2_pure_tmelt_k") if c in d.columns]
    return Q.gom_diem(d, cot)


def main():
    ra = {}
    for n in ("visc", "cond", "co2", "te"):
        kq = {}
        for ten, thu_muc in (("duoc_chon", None), ("moc", MOC[n])):
            d = bang_diem(n, thu_muc)
            c = chi_so(n, gop_lan(d))
            e = c.pop("_e")
            kq[ten] = c
            c["ktc95_theo_nguon"] = ktc_theo_nguon(n, e)
            if n in ("visc", "cond"):
                # khử mức của tính chất: Eₐ tương quan với mức độ nhớt, nên đo thêm tương quan riêng phần
                c["spearman_ea_rieng_khu_muc"] = spearman_rieng(e["ea_that"], e["ea_du_doan"], e["muc_that"])
            if ten == "duoc_chon":
                # số nguồn của các dãy (khóa hỗn hợp bắt đầu bằng nguồn)
                cot = "cap" if "cap" in e.columns else "hon_hop"
                kq["so_nguon"] = int(e[cot].str.split("#").str[0].nunique())
                if n == "co2":
                    _ep, _et = Q.co2_day(gop_lan(d))
                    kq["so_day_nhiet_do"] = len(_et)
                    kq["so_nguon_nhiet_do"] = int(_et["hon_hop"].str.split("#").str[0].nunique())
                if n == "te":
                    # cực tiểu dự đoán nằm giữa: tính lại từ bảng điểm gộp
                    p = gop_lan(d)
                    nguon = p["doi_chuan"].fillna("").astype(str)
                    p["cap"] = nguon + "#" + p["id_vai_tro_1"].astype(str) + "|" + p["id_vai_tro_2"].astype(str)
                    giua = []
                    for cap in e.loc[e["cuc_tieu_trong"], "cap"]:
                        g = p[(p["cap"] == cap) & (p["x3"].fillna(0) == 0)]
                        g = g.assign(x1=g["x1"].round(3)).groupby("x1", as_index=False)["y_du_doan"].mean()
                        i = int(np.argmin(g["y_du_doan"]))
                        giua.append(0 < i < len(g) - 1)
                    kq["ti_le_cuc_tieu_du_doan_nam_giua"] = float(np.mean(giua))
                # từng lượt chạy riêng
                if n != "te":
                    tung = []
                    for (pc, sd), g in d.groupby(["phep_chia", "seed"]):
                        c1 = chi_so(n, gop_lan(g))
                        if c1:
                            c1.pop("_e")
                            tung.append((c1["so_day"], c1["dung_chieu"], c1.get("don_dieu")))
                    w = np.array([t[0] for t in tung], float)
                    kq["tung_luot"] = dict(so_luot=len(tung), so_day=int(w.sum()),
                                           dung_chieu=float(np.average([t[1] for t in tung], weights=w)),
                                           don_dieu=(float(np.average([t[2] for t in tung], weights=w))
                                                     if tung and tung[0][2] is not None else None))
        ra[n] = kq
        print(n, json.dumps(kq, ensure_ascii=False))
    (Q.RA / "MOC_SO_SANH.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
