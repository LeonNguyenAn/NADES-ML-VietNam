# -*- coding: utf-8 -*-
"""Nạp gói mô hình của 4 nhánh và dự đoán cho bảng hệ mới.

Khai báo ở `NADES_AGENT/CAU_HINH_WINNER.json`:

    {"te": {"loai": "don" | "ensemble",
            "thanh_vien": [{"thuat_toan": "xgb", "nen": "rdkit_only", "peoe": false,
                            "thu_muc": "results/.../MO_HINH_WINNER"}],
            "hieu_nang": {"r2_thuc_dung": 0.0, "r2_nho_nhat": 0.0, ..., "nguon": "results/.../tom_tat.json"},
            "tam": false}, ...}

`tam: true` = mô hình TẠM để phát triển Agent trước khi có winner (học nhanh một cấu hình, KHÔNG qua
lưới). Mọi kết quả từ gói tạm mang cờ `mo_hinh_tam` và câu trả lời của trợ lý phải in cảnh báo; số của nó
KHÔNG được đưa vào luận văn, slide, bài báo. Từ 12/10/2026 cả bốn tính chất dùng mô hình được chọn (`tam: false`, Tₑ và η là
mô hình ghép ba thành viên); cơ chế gói tạm giữ nguyên.

Chốt chặn: băm tệp dữ liệu hiện hành phải khớp `bam_du_lieu` trong kê khai, băm tệp mô hình phải khớp
`bam_mo_hinh` (án lệ: mô hình trước 28/09 chết vì dữ liệu đã đổi mà mô hình vẫn được dùng).
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List

import numpy as np
import pandas as pd

from nades_agent import GOC_DES, THU_MUC_AGENT
from src.training_v2 import cau_hinh as CH
from src.training_v2 import dac_trung as DT

F_CAU_HINH = THU_MUC_AGENT / "CAU_HINH_WINNER.json"
F_TM_UV = GOC_DES / "data" / "processed" / "screening_library" / "TM_UNG_VIEN_VIETHERB.csv"
_GOI: Dict[str, dict] = {}
_DA_BO_SUNG_TM = False


def _bam(p) -> str:
    bam = hashlib.sha256()
    with p.open("rb") as tep:
        for khoi in iter(lambda: tep.read(1024 * 1024), b""):
            bam.update(khoi)
    return bam.hexdigest()[:16]


def bo_sung_tm_ung_vien() -> int:
    """Thêm Tm/ΔH của chất ỨNG VIÊN vào bảng Tm TRONG BỘ NHỚ (không ghi tệp).

    Không sửa `BANG_TM_HM.csv`: bảng đó nằm trong vân tay, sửa là mọi kết quả Tₑ mất hiệu lực.
    Bảng chính được ưu tiên; dòng `can_soat` = True (mâu thuẫn nguồn) không dùng → cờ 0 như lúc học.
    """
    global _DA_BO_SUNG_TM
    from src.training_v2 import khoi_tm_hm as TM
    b = TM.bang_tm_hm()
    if _DA_BO_SUNG_TM:
        return 0
    uv = pd.read_csv(F_TM_UV)
    n = 0
    for _, r in uv.iterrows():
        if str(r.get("can_soat")).lower() == "true":
            continue
        tm, hm = TM._so(r.get("tm_k")), TM._so(r.get("hm_kj_mol"))
        if tm is None or not 120 <= tm <= 700:
            continue
        for k in (str(r["inchikey"]), str(r["inchikey14"])):
            if k in b:
                break
        else:
            b[str(r["inchikey14"])] = (tm, hm)
            n += 1
    _DA_BO_SUNG_TM = True
    return n


def _nap_mo_hinh(tt: str, f):
    if tt == "xgb":
        from xgboost import XGBRegressor
        m = XGBRegressor()
        m.load_model(str(f))
        return m
    if tt == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor().load_model(str(f))
    import joblib
    return joblib.load(str(f))


def nap(nhanh: str) -> dict:
    if nhanh in _GOI:
        return _GOI[nhanh]
    if not F_CAU_HINH.exists():
        raise RuntimeError("chưa có %s - chưa khai gói mô hình nào" % F_CAU_HINH.name)
    kh = json.loads(F_CAU_HINH.read_text(encoding="utf-8")).get(nhanh)
    if not kh:
        raise RuntimeError("nhánh %s chưa khai gói mô hình" % nhanh)
    bam_dl = _bam(CH.NHANH[nhanh]["csv"])
    tv = []
    for v in kh["thanh_vien"]:
        tm = GOC_DES / v["thu_muc"]
        kk = json.loads((tm / "ke_khai.json").read_text(encoding="utf-8"))
        f = tm / kk["file_mo_hinh"]
        if kk["bam_du_lieu"] != bam_dl:
            raise RuntimeError("[%s] TỪ CHỐI: mô hình học trên dữ liệu khác bản hiện hành (%s ≠ %s)"
                               % (nhanh, kk["bam_du_lieu"], bam_dl))
        if not kk.get("bam_mo_hinh") or kk["bam_mo_hinh"] != _bam(f):
            raise RuntimeError("[%s] TỪ CHỐI: thiếu băm mô hình hoặc tệp mô hình đã bị thay sau khi xuất" % nhanh)
        if not kh.get("tam"):
            # gói thật: mã lõi, khai báo nhánh, siêu tham số phải còn y như lúc lưới chấm cấu hình này
            from src.training_v2 import engine as EN
            ch = {"thuat_toan": v["thuat_toan"], "nen": v["nen"], "peoe": bool(v["peoe"])}
            vt = EN._sach_nan(EN._van_tay(nhanh, ch, kk["n_dong"], kk["so_chieu_dac_trung"]))
            moi = json.loads(json.dumps(vt, default=str))
            cu = json.loads(json.dumps(kk.get("van_tay", {}), default=str))
            lech = sorted(k for k in set(moi) | set(cu) if moi.get(k) != cu.get(k))
            if lech:
                raise RuntimeError("[%s] TỪ CHỐI: vân tay hiện hành lệch gói ở %s" % (nhanh, lech))
        tv.append({**v, "mo_hinh": _nap_mo_hinh(v["thuat_toan"], f), "ke_khai": kk})
    _GOI[nhanh] = {**kh, "thanh_vien": tv}
    return _GOI[nhanh]


def du_doan(nhanh: str, bang: pd.DataFrame) -> dict:
    """Dự đoán ở THANG HỌC (log10 η, log1p σ, ln x CO₂, Tₑ K) → {y, lech_thanh_vien, tam}."""
    goi = nap(nhanh)
    if CH.NHANH[nhanh].get("them_tm_hm"):
        bo_sung_tm_ung_vien()
    nho: Dict[tuple, np.ndarray] = {}
    ys: List[np.ndarray] = []
    for v in goi["thanh_vien"]:
        k = (v["nen"], bool(v["peoe"]))
        if k not in nho:
            nho[k], _ = DT.dung_dac_trung(nhanh, bang, v["nen"], bool(v["peoe"]))
        ys.append(np.asarray(v["mo_hinh"].predict(nho[k]), float))
    Y = np.vstack(ys)
    return {"y": Y.mean(axis=0), "lech_thanh_vien": Y.std(axis=0) if len(ys) > 1 else None,
            "tam": bool(goi.get("tam")), "loai": goi.get("loai"),
            "hieu_nang": goi.get("hieu_nang"),
            "cau_hinh": [{"thuat_toan": v["thuat_toan"], "nen": v["nen"], "peoe": v["peoe"]} for v in goi["thanh_vien"]]}
