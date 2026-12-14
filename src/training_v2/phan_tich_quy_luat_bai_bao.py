# -*- coding: utf-8 -*-
"""17/11/2026 (tác giả: "làm bộ hình kết quả riêng về mô hình dự đoán tính chất DES ... ta đã có chứng minh là mô hình học được quy luật,
nên bổ sung các hình báo cáo kết quả đó").

Kiểm mô hình được chọn có tái lập quy luật vật lý trên CHẤT CHƯA GẶP hay không, chỉ dùng dự đoán ngoài mẫu ĐÃ LƯU (không huấn luyện lại):
- tập kiểm tra của mọi phép giữ riêng chất theo vai ổn định (giu_*, trừ giu_mot_*, như hình mật độ của poster), dựng lại bằng
  engine._sinh_du_hat_giong và KIỂM y_that khớp dữ liệu (lệch là DỪNG);
- một "dãy" là các điểm cùng nguồn (doi_chuan), cùng cấu tử, cùng phần mol, chỉ khác nhiệt độ (độ nhớt, độ dẫn điện, CO₂ theo T) hoặc
  chỉ khác áp suất (CO₂ đẳng nhiệt), hoặc cùng cặp cấu tử, cùng nguồn, khác phần mol (đường lỏng Tₑ). Dự đoán của cùng một điểm ở nhiều
  phép chia, hạt giống được lấy trung bình (mọi giá trị đều là ngoài mẫu);
- độ nhớt, độ dẫn điện: năng lượng hoạt hóa biểu kiến Ea = R·|dln(tính chất)/d(1/T)| theo hồi quy tuyến tính trên dãy (≥3 nhiệt độ, dải
  ≥15 K), so Ea dự đoán với Ea thực nghiệm và chiều biến đổi;
- CO₂: độ dốc dln x/dln P trên dãy đẳng nhiệt (≥3 áp suất, tỉ số áp suất ≥2), và chiều theo nhiệt độ;
- Tₑ: dãy theo phần mol (≥5 phần mol), tương quan hạng giữa đường lỏng dự đoán và thực nghiệm, vị trí cực tiểu.
Ra: results/quy_luat_bai_bao_1711/ (CSV từng dãy, TOM_TAT.json).
Chạy từ DES_MPL: python -X utf8 src/training_v2/phan_tich_quy_luat_bai_bao.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GOC))
from src.training_v2 import cau_hinh as CH   # noqa: E402
from src.training_v2 import dac_trung as DT  # noqa: E402
from src.training_v2 import engine as EN     # noqa: E402

RA = GOC / "results/quy_luat_bai_bao_1711"
WINNER = json.loads((GOC / "NADES_AGENT/CAU_HINH_WINNER.json").read_text(encoding="utf-8"))
R = 8.314462618e-3   # kJ/(mol·K)


def thu_muc_kq(n):
    w = WINNER[n]
    return EN.KET_QUA / n / (("ENSEMBLE__" + w["ten"]) if w.get("loai") == "ensemble" else w["ten"])


def ngoai_mau(n):
    """Bảng các điểm kiểm tra: cột dữ liệu gốc + y_that, y_du_doan (thang huấn luyện), phép chia, hạt giống."""
    th = thu_muc_kq(n)
    tt = json.loads((th / "tom_tat.json").read_text(encoding="utf-8"))["theo_phep_chia"]
    pcs = [k for k, v in tt.items() if v.get("trang_thai") == "on_dinh" and k.startswith("giu_") and not k.startswith("giu_mot")]
    df = DT.nap_du_lieu(n)
    y = DT.muc_tieu(n, df)
    hl = np.isfinite(y)
    df, y = df.loc[hl].reset_index(drop=True), y[hl]
    kieu = {t[0]: (t[1], t[2]) for t in CH.danh_sach_phep_chia(n)}
    phan = []
    for pc in pcs:
        cac, _ = EN._sinh_du_hat_giong(n, df, *kieu[pc])
        for seed, _tr, te, _m in cac:
            f = th / pc / ("seed_%d" % seed) / "ket_qua.json"
            if not f.exists():
                continue
            k = json.loads(f.read_text(encoding="utf-8"))["du_doan_test"]
            yt = np.asarray(k["y_that"], float)
            if len(yt) != len(te) or not np.allclose(yt, y[te], atol=1e-4):
                raise SystemExit("[DỪNG] %s %s seed %d: tập kiểm tra dựng lại không khớp" % (n, pc, seed))
            d = df.iloc[te].copy()
            d["chi_so"] = np.asarray(te)
            d["y_that"], d["y_du_doan"], d["phep_chia"], d["seed"] = yt, np.asarray(k["y_du_doan"], float), pc, seed
            phan.append(d)
    return pd.concat(phan, ignore_index=True)


def khoa_hon_hop(d):
    nguon = d["doi_chuan"].fillna(d.get("doi", pd.Series("", index=d.index))).astype(str)
    ids = d[["id_vai_tro_1", "id_vai_tro_2", "id_vai_tro_3"]].fillna("").astype(str).agg("|".join, axis=1)
    xs = d[["x1", "x2", "x3"]].fillna(0).astype(float).round(3).astype(str).agg("|".join, axis=1)
    return nguon + "#" + ids + "#" + xs


def gom_diem(d, cot_bien):
    """Một dòng mỗi điểm dữ liệu (chi_so), dự đoán lấy trung bình trên các phép chia, hạt giống có chứa điểm đó."""
    g = d.groupby("chi_so").agg(y_that=("y_that", "first"), y_du_doan=("y_du_doan", "mean"), so_lan=("y_du_doan", "size"),
                                hon_hop=("hon_hop", "first"), **{c: (c, "first") for c in cot_bien})
    return g.reset_index()


def doc(x, y):
    return np.polyfit(x, y, 1)[0]


def ea_day(n, d):
    """Độ nhớt, độ dẫn điện: một dòng mỗi dãy theo nhiệt độ."""
    d = d[d["temperature_k"].notna()]
    if n == "visc":
        d = d[d.get("nhiet_do_gia_dinh", pd.Series(False, index=d.index)).fillna(False) == False]   # noqa: E712
        ln_t, ln_d = d["y_that"] * np.log(10), d["y_du_doan"] * np.log(10)          # log10 η -> ln η
    else:
        d = d[d.get("nhiet_do_gia_dinh", pd.Series(False, index=d.index)).fillna(False) == False]   # noqa: E712
        st, sd = np.expm1(d["y_that"]), np.expm1(d["y_du_doan"])
        ok = (st > 0) & (sd > 0)
        d, st, sd = d[ok], st[ok], sd[ok]
        ln_t, ln_d = np.log(st), np.log(sd)
    d = d.assign(ln_t=ln_t, ln_d=ln_d, inv_t=1.0 / d["temperature_k"])
    dong = []
    for hh, g in d.groupby("hon_hop"):
        g = g.groupby("temperature_k", as_index=False)[["ln_t", "ln_d", "inv_t"]].mean()
        if len(g) < 3 or g["temperature_k"].max() - g["temperature_k"].min() < 15:
            continue
        bt, bd = doc(g["inv_t"], g["ln_t"]), doc(g["inv_t"], g["ln_d"])
        rho_t = spearmanr(g["temperature_k"], g["ln_t"])[0]
        rho_d = spearmanr(g["temperature_k"], g["ln_d"])[0]
        dong.append(dict(hon_hop=hh, so_nhiet_do=len(g), t_min=g["temperature_k"].min(), t_max=g["temperature_k"].max(),
                         ea_that=R * bt * (1 if n == "visc" else -1), ea_du_doan=R * bd * (1 if n == "visc" else -1),
                         rho_t_that=rho_t, rho_t_du_doan=rho_d, muc_that=float(g["ln_t"].mean()),
                         muc_du_doan=float(g["ln_d"].mean())))
    return pd.DataFrame(dong)


def co2_day(d):
    d = d[d["temperature_k"].notna() & d["pressure_bar"].notna() & (d["pressure_bar"] > 0)]
    d = d.assign(ln_p=np.log(d["pressure_bar"]), t_tron=d["temperature_k"].round(0))
    dp, dt = [], []
    for (hh, t), g in d.groupby(["hon_hop", "t_tron"]):
        g = g.groupby("ln_p", as_index=False)[["y_that", "y_du_doan"]].mean()
        if len(g) < 3 or np.exp(g["ln_p"].max() - g["ln_p"].min()) < 2:
            continue
        dp.append(dict(hon_hop=hh, t_k=t, so_ap_suat=len(g), p_min=np.exp(g["ln_p"].min()), p_max=np.exp(g["ln_p"].max()),
                       doc_that=doc(g["ln_p"], g["y_that"]), doc_du_doan=doc(g["ln_p"], g["y_du_doan"])))
    # 17/11 tối (soát lượt 1, V2): bản trước gộp áp suất làm tròn 0,1 bar, có dãy lệch áp suất tới 14%. Nay gộp theo khoảng 2% của
    # áp suất (log cơ số 1,02) và chỉ giữ dãy có áp suất lớn nhất không quá 1,02 lần áp suất nhỏ nhất.
    d = d.assign(p_tron=np.round(np.log(d["pressure_bar"]) / np.log(1.02)))
    for (hh, p), g in d.groupby(["hon_hop", "p_tron"]):
        if g["pressure_bar"].max() > 1.02 * g["pressure_bar"].min():
            continue
        p = float(g["pressure_bar"].median())
        g = g.groupby("temperature_k", as_index=False)[["y_that", "y_du_doan"]].mean()
        if len(g) < 3 or g["temperature_k"].max() - g["temperature_k"].min() < 15:
            continue
        dt.append(dict(hon_hop=hh, p_bar=p, so_nhiet_do=len(g), rho_t_that=spearmanr(g["temperature_k"], g["y_that"])[0],
                       rho_t_du_doan=spearmanr(g["temperature_k"], g["y_du_doan"])[0]))
    return pd.DataFrame(dp), pd.DataFrame(dt)


def te_day(d):
    nguon = d["doi_chuan"].fillna(d.get("doi", pd.Series("", index=d.index))).astype(str)
    d = d.assign(cap=nguon + "#" + d["id_vai_tro_1"].astype(str) + "|" + d["id_vai_tro_2"].astype(str))
    d = d[d["x3"].fillna(0) == 0]
    dong = []
    for cap, g in d.groupby("cap"):
        g = g.groupby(g["x1"].round(3), as_index=True)[["y_that", "y_du_doan"]].mean().reset_index()
        if len(g) < 5:
            continue
        i_t, i_d = int(np.argmin(g["y_that"])), int(np.argmin(g["y_du_doan"]))
        dong.append(dict(cap=cap, so_phan_mol=len(g), rho=spearmanr(g["y_that"], g["y_du_doan"])[0],
                         x_min_that=g["x1"].iloc[i_t], x_min_du_doan=g["x1"].iloc[i_d],
                         te_min_that=g["y_that"].min(), te_min_du_doan=g["y_du_doan"].min(),
                         cuc_tieu_trong=bool(0 < i_t < len(g) - 1)))
    return pd.DataFrame(dong)


def main():
    RA.mkdir(parents=True, exist_ok=True)
    tom = {}
    for n in ("visc", "cond", "co2", "te"):
        d = ngoai_mau(n)
        d["hon_hop"] = khoa_hon_hop(d)
        cot = [c for c in ("temperature_k", "pressure_bar", "x1", "x2", "x3", "doi_chuan", "id_vai_tro_1", "id_vai_tro_2",
                           "nhiet_do_gia_dinh", "component1_pure_tmelt_k", "component2_pure_tmelt_k") if c in d.columns]
        p = gom_diem(d, cot)
        p.to_csv(RA / ("diem_ngoai_mau_%s.csv" % n), index=False, encoding="utf-8-sig")
        if n in ("visc", "cond"):
            e = ea_day(n, p)
            e.to_csv(RA / ("day_nhiet_do_%s.csv" % n), index=False, encoding="utf-8-sig")
            chieu = -1 if n == "visc" else 1          # η giảm, σ tăng theo nhiệt độ
            ro = e[(e["rho_t_that"] * chieu) > 0.5]  # dãy có chiều thực nghiệm rõ
            tom[n] = dict(so_diem=len(p), so_day=len(e), so_day_chieu_ro=len(ro),
                          ti_le_cung_chieu=float(((ro["rho_t_du_doan"] * chieu) > 0).mean()),
                          ti_le_don_dieu_dung=float(((ro["rho_t_du_doan"] * chieu) >= 0.999).mean()),
                          ea_that_trung_vi=float(e["ea_that"].median()), ea_du_doan_trung_vi=float(e["ea_du_doan"].median()),
                          pearson_ea=float(np.corrcoef(e["ea_that"], e["ea_du_doan"])[0, 1]),
                          spearman_ea=float(spearmanr(e["ea_that"], e["ea_du_doan"])[0]),
                          mae_ea=float(np.mean(np.abs(e["ea_that"] - e["ea_du_doan"]))))
        elif n == "co2":
            ep, et = co2_day(p)
            ep.to_csv(RA / "day_ap_suat_co2.csv", index=False, encoding="utf-8-sig")
            et.to_csv(RA / "day_nhiet_do_co2.csv", index=False, encoding="utf-8-sig")
            rp = ep[ep["doc_that"] > 0.1]
            rt = et[et["rho_t_that"] < -0.5]
            tom[n] = dict(so_diem=len(p), so_day_ap_suat=len(ep), ti_le_tang_theo_p=float((rp["doc_du_doan"] > 0).mean()),
                          doc_that_trung_vi=float(ep["doc_that"].median()), doc_du_doan_trung_vi=float(ep["doc_du_doan"].median()),
                          spearman_doc=float(spearmanr(ep["doc_that"], ep["doc_du_doan"])[0]),
                          so_day_nhiet_do=len(et), so_day_nhiet_do_chieu_ro=len(rt),
                          ti_le_giam_theo_t=float((rt["rho_t_du_doan"] < 0).mean()) if len(rt) else None)
        else:
            t = te_day(p)
            t.to_csv(RA / "day_phan_mol_te.csv", index=False, encoding="utf-8-sig")
            c = t[t["cuc_tieu_trong"]]
            tom[n] = dict(so_diem=len(p), so_day=len(t), rho_trung_vi=float(t["rho"].median()),
                          so_day_cuc_tieu_trong=len(c),
                          lech_x_min_trung_vi=float(np.median(np.abs(c["x_min_that"] - c["x_min_du_doan"]))) if len(c) else None,
                          lech_te_min_trung_vi=float(np.median(np.abs(c["te_min_that"] - c["te_min_du_doan"]))) if len(c) else None)
        print(n, json.dumps(tom[n], ensure_ascii=False))
    (RA / "TOM_TAT.json").write_text(json.dumps(tom, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
