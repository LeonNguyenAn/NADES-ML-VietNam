# -*- coding: utf-8 -*-
"""Bước ④ của công cụ Tính chất: mô hình của nhánh có đủ tư cách trả lời hệ này không.

Ngưỡng độ giống và khoảng dự đoán 90 % đọc từ `NADES_AGENT/MIEN_AP_DUNG.json` (do `hieu_chinh_mien.py` tính trên phần dư
ngoài mẫu của lưới cho đúng mô hình thắng). Chưa có tệp đó thì dùng ngưỡng TẠM 0,5 (quy ước) và kết quả mang cờ `ban_tam`.
Độ giống của hệ = nhỏ nhất trên các cấu tử (trừ nước) của Tanimoto lớn nhất tới dữ liệu học - cùng định nghĩa lúc hiệu chỉnh.

Mức: "trong_mien" · "can_than" (vẫn báo số, kèm cờ) · "ngoai_mien" (báo số nhưng cảnh báo mạnh,
hoặc từ chối khi mô hình không thể nhận đầu vào, ví dụ CO₂ ba cấu tử, hoặc Tₑ của cặp có cấu tử thiếu Tm - LY_DO_THIEU_TM, tác giả
08/10/2026).
12/10/2026 (tác giả): η, σ, CO₂ kiểm thêm phần mol chất nhận so với dải dữ liệu học (`ly_do_thanh_phan`), như nhiệt độ và áp suất.
12/10/2026 tối: σ của hỗn hợp khô không có chất mang điện và không có cặp acid với base là NGOÀI MIỀN (`khong_tao_ion`).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from nades_agent import GOC_DES, dung_hang as DH
from src.training_v2 import cau_hinh as CH

NGUONG_GIONG = 0.5          # TẠM, chỉ dùng khi chưa có MIEN_AP_DUNG.json cho nhánh
LY_DO_THIEU_TM = "thiếu Tm cấu tử tinh khiết (mô hình Tₑ không dự đoán được khi thiếu Tm, R² âm khi che Tm): "   # 08/10/2026
F_HIEU_CHINH = GOC_DES / "NADES_AGENT" / "MIEN_AP_DUNG.json"
_FP: Dict[str, tuple] = {}
_HC = None


def hieu_chinh(nhanh: str):
    """Mục của nhánh trong MIEN_AP_DUNG.json, hoặc None (chưa hiệu chỉnh)."""
    global _HC
    if _HC is None:
        import json
        _HC = json.loads(F_HIEU_CHINH.read_text(encoding="utf-8")) if F_HIEU_CHINH.exists() else {}
    return _HC.get(nhanh)


def q90_theo_do_giong(nhanh: str, do_giong: float):
    """Lượng tử 0,9 của |phần dư| (thang học) ở nhóm độ giống chứa hệ; None nếu chưa hiệu chỉnh hoặc nhóm trống."""
    hc = hieu_chinh(nhanh)
    if not hc:
        return None
    for b in hc["bang_theo_do_giong"]:
        if b["khoang"][0] <= do_giong < b["khoang"][1] + (1e-9 if b["khoang"][1] >= 1.0 else 0) and b["n"]:
            return b["q90_abs"]
    return hc["tong"]["q90_abs"]
F_TM_UV = GOC_DES / "data" / "processed" / "screening_library" / "TM_UNG_VIEN_VIETHERB.csv"


def _fp(smiles: str):
    from rdkit import Chem, DataStructs, RDLogger  # noqa: F401
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def _kho_fp(nhanh: str):
    if nhanh not in _FP:
        ref = DH.tham_chieu(nhanh)
        cap = {}
        for i in (1, 2, 3):
            for k, s in ref[["id_vai_tro_%d" % i, "smiles%d" % i]].dropna().drop_duplicates().itertuples(index=False):
                cap.setdefault(str(k), s)
        khoa = list(cap)
        fps = [_fp(cap[k]) for k in khoa]
        _FP[nhanh] = (khoa, [f for f in fps if f is not None], set(khoa))
    return _FP[nhanh]


def giong_nhat(nhanh: str, smiles: str) -> float:
    from rdkit import DataStructs
    f = _fp(smiles)
    _, fps, _ = _kho_fp(nhanh)
    return 0.0 if f is None or not fps else float(max(DataStructs.BulkTanimotoSimilarity(f, fps)))


NHANH_KIEM_THANH_PHAN = ("visc", "cond", "co2")
NGUONG_THUA_THANH_PHAN = 0.10     # cùng mức "vùng thưa" của áp suất CO₂ (dưới 10 % điểm học ở phía đó thì cẩn trọng)
_TP: Dict[str, np.ndarray] = {}


def _ti_le_hoc(nhanh: str) -> np.ndarray:
    """Phần mol chất nhận x1/(x1 + x2) của mọi dòng dữ liệu học của nhánh (đã quy chiều như lúc học), sắp tăng dần."""
    if nhanh not in _TP:
        ref = DH.tham_chieu(nhanh)
        x1 = pd.to_numeric(ref["x1"], errors="coerce").to_numpy(float)
        x2 = pd.to_numeric(ref["x2"], errors="coerce").to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = x1 / (x1 + x2)
        _TP[nhanh] = np.sort(r[np.isfinite(r)])
    return _TP[nhanh]


def ly_do_thanh_phan(nhanh: str, x_hba) -> tuple:
    """12/10/2026 (quyết định của đề tài): phần mol chất nhận của hệ hỏi so với dữ liệu học của η, σ, CO₂, đúng
    cách đang kiểm nhiệt độ và áp suất. Ngoài [nhỏ nhất, lớn nhất] của dữ liệu học → NGOÀI MIỀN (vd CO₂: dữ liệu học thấp nhất 0,091
    tức 1:10, nên tỉ lệ cộng tinh 1:16 là ngoại suy). Trong dải mà phía đó có dưới 10 % điểm học (phía loãng: điểm có x ≤ 1,2·x hỏi;
    phía giàu chất nhận: điểm có 1 − x ≤ 1,2·(1 − x hỏi)) → CẨN TRỌNG. Tₑ không kiểm (đường hoá lỏng học trên cả dải thành phần).
    x_hba: một số hoặc danh sách số (DES loại V: phần mol chất ở vai 1 của CẢ HAI thứ tự). Trả (lý do ngoài miền, lý do cẩn trọng)."""
    if nhanh not in NHANH_KIEM_THANH_PHAN or x_hba is None:
        return [], []
    r = _ti_le_hoc(nhanh)
    if not r.size:
        return [], []
    ngoai, can = [], []
    for x in (x_hba if isinstance(x_hba, (list, tuple)) else [x_hba]):
        x = float(x)
        lo, hi = float(r[0]), float(r[-1])
        if not lo - 1e-9 <= x <= hi + 1e-9:
            ngoai.append("phần mol chất nhận %.3f ngoài dải học %.3f–%.3f" % (x, lo, hi))
            continue
        if x <= float(np.median(r)):
            moc = x * 1.2
            ti = np.searchsorted(r, moc, side="right") / r.size
            mo_ta = "≤ %.3f" % moc
        else:
            moc = 1.0 - (1.0 - x) * 1.2
            ti = 1.0 - np.searchsorted(r, moc, side="left") / r.size
            mo_ta = "≥ %.3f" % moc
        if ti < NGUONG_THUA_THANH_PHAN:
            can.append("phần mol chất nhận %.3f thuộc vùng thưa dữ liệu (%.0f %% điểm học có phần mol chất nhận %s)"
                       % (x, 100 * ti, mo_ta))
    return ngoai, can


# 12/10/2026 tối (soát lượt 11, quyết định của đề tài): σ của hỗn hợp KHÔ không có chất mang điện
# và không có cặp acid với base để trao proton tạo ion → NGOÀI MIỀN. Trên chính dữ liệu học, mô hình σ khớp mọi nhóm khác (tỉ số dự đoán
# trên thực nghiệm khoảng 1) nhưng dự đoán nhóm này cao hơn thực nghiệm nhiều lần (số ở LY_DO_KHONG_ION, kiểm bằng
# NADES_AGENT/kiem_thu/kiem_sigma_khong_ion.py); lượt DES loại V điện ly v1.4 xếp đầu DMSO với formamide 4,47 mS/cm. Hỗn hợp có nước
# không xét (nước làm acid phân li, nhóm có nước trong dữ liệu học khớp tốt).
NHANH_KIEM_ION = ("cond",)
LY_DO_KHONG_ION = ("hỗn hợp khô không có chất mang điện và không có cặp acid với base để tạo ion: trên chính dữ liệu học, mô hình độ dẫn "
                   "điện dự đoán nhóm này cao hơn giá trị thực nghiệm khoảng 14 lần (trung vị, 54 điểm của 7 hỗn hợp)")
_SMARTS_AXIT = ("[CX3](=O)[OX2H1]", "[SX4](=O)(=O)[OX2H1]", "[PX4](=O)[OX2H1]")
# base: amin béo (bỏ amit, thioamit, amin gắn vòng thơm, sulfonamit, nitro, N-oxit), N nối đôi kiểu imin, amidin, guanidin, N thơm kiểu
# pyridin, imidazol (rộng tay: chỉ cần có thể nhận proton là không xếp vào nhóm không tạo ion)
_SMARTS_BAZO = ("[NX3;!$(N-C=[O,S]);!$(N-a);!$(N-[S,P]=O);!$(N-O);!$(N=*);!$(N#*)]", "[NX2;!$(N=O);!$(N-O)]=[#6]", "[nX2]")
_ION: Dict[str, tuple] = {}


def _nhom_axit_bazo(smiles: str) -> tuple:
    """(có nhóm acid, có nhóm base) của một chất, nhớ theo SMILES."""
    if smiles not in _ION:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            _ION[smiles] = (False, False)
        else:
            _ION[smiles] = (any(m.HasSubstructMatch(Chem.MolFromSmarts(s)) for s in _SMARTS_AXIT),
                            any(m.HasSubstructMatch(Chem.MolFromSmarts(s)) for s in _SMARTS_BAZO))
    return _ION[smiles]


def khong_tao_ion(ds_smiles: List[str]) -> bool:
    """True khi hỗn hợp (không tính nước) không có chất mang điện (`dung_hang.mang_dien`) và không có đồng thời nhóm acid và nhóm base
    (kể cả trong cùng một phân tử, ví dụ axit amin)."""
    ds = [str(s) for s in ds_smiles if s is not None and str(s) not in ("O", "nan", "")]
    if not ds or any(DH.mang_dien(s) for s in ds):
        return False
    nhom = [_nhom_axit_bazo(s) for s in ds]
    return not (any(a for a, _ in nhom) and any(b for _, b in nhom))


def _co_tm(inchikey: str, inchikey14: str) -> bool:
    """Có Tm trong ĐÚNG bảng mô hình nhận lúc dự đoán (bảng huấn luyện + ứng viên đã bỏ mục can_soat)."""
    from src.training_v2 import khoi_tm_hm as TM
    from nades_agent import goi_mo_hinh as GM
    GM.bo_sung_tm_ung_vien()
    b = TM.bang_tm_hm()
    v = b.get(inchikey) or b.get(inchikey14)
    return bool(v and v[0] is not None)


def kiem(nhanh: str, bang_he: pd.DataFrame, cau_tu: List[dict], phan_loai: dict) -> dict:
    ref = DH.tham_chieu(nhanh)
    h = bang_he.iloc[0]
    ly_do_ngoai, ly_do_can_than = [], []
    co_nuoc = any(c["smiles"] == "O" for c in cau_tu)
    n_ct = len(cau_tu)
    for sc in phan_loai["chi_tiet"]:
        if not sc["dat_np_like"]:          # kim loại, bảng cấm: đã bị loại khỏi MỌI nhánh, mô hình chưa từng thấy
            ly_do_ngoai.append("%s thuộc nhóm bị loại khỏi dữ liệu học (%s)" % (sc["ten"], "; ".join(sc["ly_do"])))
    if nhanh in ("te", "co2"):
        if n_ct != 2:
            ly_do_ngoai.append("mô hình chỉ học hỗn hợp 2 cấu tử (hỗn hợp hỏi có %d)" % n_ct)
        if co_nuoc:
            ly_do_ngoai.append("mô hình chỉ học hỗn hợp khô, hỗn hợp hỏi có nước")
        if phan_loai["co_thanh_phan_il"]:
            ly_do_ngoai.append("có ion kiểu chất lỏng ion (cation hoặc anion), đã bị loại khỏi dữ liệu nhánh này")
    elif phan_loai["co_thanh_phan_il"]:
        ly_do_can_than.append("chất lỏng ion chỉ có trong dữ liệu học phụ")
    if nhanh != "te":
        t, t0, t1 = float(h["temperature_k"]), ref["temperature_k"].min(), ref["temperature_k"].max()
        if not t0 <= t <= t1:
            ly_do_ngoai.append("T = %.2f K ngoài dải học %.2f–%.2f K" % (t, t0, t1))
    if nhanh == "co2":
        p, q = float(h["pressure_bar"]), ref["pressure_bar"]
        if not q.min() <= p <= q.max():
            ly_do_ngoai.append("P = %.3g bar ngoài dải học %.3g–%.3g bar" % (p, q.min(), q.max()))
        elif (q <= p * 1.2).mean() < 0.1:
            ly_do_can_than.append("P = %.3g bar thuộc vùng thưa dữ liệu (%.0f %% điểm ≤ %.3g bar)"
                                  % (p, 100 * (q <= p * 1.2).mean(), p * 1.2))
    if nhanh in NHANH_KIEM_THANH_PHAN:      # 12/10/2026: phần mol chất nhận trong dải dữ liệu học (ly_do_thanh_phan)
        x1_, x2_ = float(h.get("x1") or 0), float(h.get("x2") or 0)
        if x1_ + x2_ > 0:
            ng_, ca_ = ly_do_thanh_phan(nhanh, x1_ / (x1_ + x2_))
            ly_do_ngoai += ng_
            ly_do_can_than += ca_
    if nhanh in NHANH_KIEM_ION and not co_nuoc and khong_tao_ion([c["smiles"] for c in cau_tu]):
        ly_do_ngoai.append(LY_DO_KHONG_ION)          # 12/10/2026 tối: σ của hỗn hợp khô không tạo ion (khong_tao_ion)
    _, _, da_gap = _kho_fp(nhanh)
    hc = hieu_chinh(nhanh)
    nguong = hc["nguong_can_than"] if hc else NGUONG_GIONG
    ct_ra, sims = [], []
    for c in cau_tu:
        gap = c["inchikey14"] in da_gap
        sim = 1.0 if gap else giong_nhat(nhanh, c["smiles"])
        ct_ra.append({"ten": c["ten"], "da_gap_khi_hoc": gap, "tanimoto_lon_nhat": round(sim, 3)})
        if c["smiles"] != "O":
            sims.append(sim)
        if not gap and sim < nguong:
            ly_do_can_than.append("%s lạ với dữ liệu học (Tanimoto lớn nhất %.2f, dưới ngưỡng %.1f)" % (c["ten"], sim, nguong))
    do_giong = min(sims) if sims else 1.0
    if nhanh == "te":
        # 08/10/2026 (đã duyệt): thiếu Tm là NGOÀI MIỀN, không còn là cẩn trọng - thí nghiệm che Tm (HAN_CHE C8): thiếu Tm của một
        # cấu tử thì mọi mô hình Tₑ cho R² âm, MAE 66–79 K (đủ Tm 0,83, 18 K). Chuỗi mở đầu "thiếu Tm cấu tử tinh khiết" được
        # tinh_chat dò để không báo số Tₑ; sang_loc.Mien.kiem phải trùng luật này (kiem_sang_loc.py phép 2).
        # 16/12/2026 (đã duyệt thiết kế Tₘ dự đoán, THIET_KE.md mục 5.3): "thiếu" nay là KHÔNG có Tₘ nào. Cấu tử mang Tₘ dự đoán
        # không hạ mức miền (dàn ý bài báo Mục 4.1, 6.2); nó đi qua loai_tm, biên lỏng và khoảng 90 % riêng (bien_tm_du_doan).
        thieu = [c["ten"] for c in cau_tu if not _co_tm(c["inchikey"], c["inchikey14"])]
        if thieu:
            ly_do_ngoai.append(LY_DO_THIEU_TM + ", ".join(thieu))
    muc = "ngoai_mien" if ly_do_ngoai else ("can_than" if ly_do_can_than else "trong_mien")
    ra = {"muc": muc, "ly_do": ly_do_ngoai + ly_do_can_than, "cau_tu": ct_ra,
          "do_giong_he": round(do_giong, 3), "q90_thang_hoc": q90_theo_do_giong(nhanh, do_giong),
          "nguong_can_than": nguong, "ban_tam": not hc}
    if nhanh == "te":
        ra.update(thong_tin_tm_du_doan(cau_tu))
    return ra


def thong_tin_tm_du_doan(cau_tu: List[dict]) -> dict:
    """{cau_tu_tm_du_doan: tên các cấu tử dùng Tₘ dự đoán, so_cau_tu_tm_du_doan, loai_tm} (16/12/2026). Nước không tính."""
    from nades_agent import goi_mo_hinh as GM
    from nades_agent.bien_tm_du_doan import loai_tm
    du = [c["ten"] for c in cau_tu if c["smiles"] != "O" and GM.nguon_tm_chat(c["inchikey"], c["inchikey14"]) == "du_doan"]
    return {"cau_tu_tm_du_doan": du, "so_cau_tu_tm_du_doan": len(du), "loai_tm": loai_tm(len(du))}
