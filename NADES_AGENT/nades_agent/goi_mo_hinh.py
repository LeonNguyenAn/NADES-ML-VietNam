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
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from nades_agent import GOC_DES, THU_MUC_AGENT
from src.training_v2 import cau_hinh as CH
from src.training_v2 import dac_trung as DT
from src.training_v2 import dac_trung_nhanh as _DTN

# 17/12/2026: đường dựng đặc trưng NHANH (nhớ theo chất, ghép bằng mảng), khớp từng số với hàm gốc (kiem_dac_trung_nhanh.py).
# Không áp dụng được (hệ ba cấu tử) thì trả về hàm gốc. Tắt bằng NADES_DAC_TRUNG_GOC=1.
_BFM_GOC = DT.build_feature_matrix


def _bfm_nhanh(df, n_bits=2048, radius=2, fingerprint_type="morgan", include_rdkit_descriptors=False,
               include_advanced_mixture_features=False, include_role_aware=True, include_family_features=False):
    import os
    if (os.environ.get("NADES_DAC_TRUNG_GOC") == "1" or fingerprint_type != "morgan"
            or not include_role_aware or include_family_features):
        return _BFM_GOC(df, n_bits, radius, fingerprint_type, include_rdkit_descriptors,
                        include_advanced_mixture_features, include_role_aware, include_family_features)
    r = _DTN.dung(df, n_bits, radius, include_rdkit_descriptors, include_advanced_mixture_features, False)
    if r is None:
        return _BFM_GOC(df, n_bits, radius, fingerprint_type, include_rdkit_descriptors,
                        include_advanced_mixture_features, include_role_aware, include_family_features)
    return r


DT.build_feature_matrix = _bfm_nhanh

# Hai khối theo từng SMILES của dac_trung (đối ion, lập thể): nhớ kết quả từng chuỗi, gọi hàm gốc cho chuỗi chưa gặp.
_NHO_KHOI: Dict[tuple, np.ndarray] = {}


def _nho_khoi(ten_ham: str):
    goc = getattr(DT, ten_ham)

    def ham(cot_smiles):
        ds = list(pd.unique(cot_smiles.dropna()))
        moi = [s for s in ds if (ten_ham, s) not in _NHO_KHOI]
        if moi:
            if len(_NHO_KHOI) > 400_000:
                _NHO_KHOI.clear()
                moi = ds
            v = goc(pd.Series(moi))
            for s, row in zip(moi, v):
                _NHO_KHOI[(ten_ham, s)] = row
        rong = None
        out = []
        for s in cot_smiles:
            if isinstance(s, str) and (ten_ham, s) in _NHO_KHOI:
                out.append(_NHO_KHOI[(ten_ham, s)])
            else:                                   # NaN hoặc ô không phải chuỗi: đúng như hàm gốc (hàng 0)
                if rong is None:
                    rong = np.zeros_like(goc(pd.Series(["C"]))[0])
                out.append(rong)
        return np.vstack(out)
    return ham


for _t in ("_khoi_doi_ion_va_kich_thuoc", "_khoi_lap_the"):
    setattr(DT, _t, _nho_khoi(_t))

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
    nguon = nguon_tm()          # 16/12/2026 (soát F4): đọc nguồn TRƯỚC mọi thay đổi bảng; sai thì lỗi ở mọi lần gọi, không nạp dở
    if che_do_kho() == "ba_tang" and nguon != "co_du_doan":
        raise ValueError("NADES_KHO=ba_tang cần NADES_NGUON_TM=co_du_doan (Tₘ của chất kho toàn cầu nạp cùng bước Tₘ dự đoán)")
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
    if nguon == "co_du_doan":
        n += bo_sung_tm_du_doan()
    _DA_BO_SUNG_TM = True       # chỉ đặt cờ khi mọi bước đã xong (soát F4)
    return n


# 16/12/2026 (đã duyệt thiết kế Tₘ dự đoán, results/tm_du_doan_sang_loc_1612/THIET_KE.md mục 5.1, 5.2): chất thiếu Tₘ thực nghiệm mà có
#   Tₘ dự đoán (mô hình Tₘ của bài báo, kho toàn cầu) thì dùng Tₘ dự đoán. Biến NADES_NGUON_TM chọn nguồn: co_du_doan (mặc định) hoặc
#   thuc_nghiem (luật cũ 08/10/2026, thiếu Tₘ là ngoài miền). Nguồn đọc MỘT lần mỗi tiến trình, cùng lúc nạp bảng Tₘ.
F_TM_DU_DOAN = GOC_DES / "data" / "processed" / "screening_library" / "TM_DU_DOAN_KHO_TOAN_CAU.csv"
# 17/12/2026 (web DES-Agent, results/kho_toan_cau_web_1712/THIET_KE.md): kho ba tầng đọc bản v2 của kho toàn cầu. Biến NADES_KHO chọn
#   kho của Sàng lọc: vietherb (mặc định, luận văn, đúng như v1.8) hoặc ba_tang (web). F_TM_DU_DOAN giữ nguyên là bản v1 của bài báo.
F_TM_DU_DOAN_V2 = GOC_DES / "data" / "processed" / "screening_library" / "TM_DU_DOAN_KHO_TOAN_CAU_V2.csv"
# 20/12/2026 (sang_loc v1.12, tầng 1 mở rộng): Tₘ (thực nghiệm hay dự đoán) của chất tầng 1 mới không có trong kho v2, cột như F_TM_DU_DOAN_V2,
#   do src/training_v2/dung_tang1_mo_rong.py dựng bằng cùng mô hình Tₘ v1. Kho ba tầng đọc cả hai tệp; kho vietherb không đọc.
F_TM_DU_DOAN_TANG1 = GOC_DES / "data" / "processed" / "screening_library" / "TM_DU_DOAN_TANG1_MO_RONG.csv"
KHO_HOP_LE = ("vietherb", "ba_tang")
_CHE_DO_KHO = None
NGUON_TM_HOP_LE = ("co_du_doan", "thuc_nghiem")
_NGUON_TM = None


def che_do_kho() -> str:
    """Kho của tiến trình: "vietherb" hoặc "ba_tang" (biến NADES_KHO, đọc MỘT lần). Giá trị khác thì ValueError."""
    global _CHE_DO_KHO
    if _CHE_DO_KHO is None:
        import os
        v = os.environ.get("NADES_KHO", "vietherb").strip() or "vietherb"
        if v not in KHO_HOP_LE:
            raise ValueError("NADES_KHO phải là một trong %s, nhận %r" % (list(KHO_HOP_LE), v))
        _CHE_DO_KHO = v
    return _CHE_DO_KHO


def f_tm_du_doan() -> Path:
    """Tệp Tₘ dự đoán của kho đang dùng: bản v1 (kho VietHerb, luận văn) hoặc bản v2 (kho ba tầng, web)."""
    return F_TM_DU_DOAN_V2 if che_do_kho() == "ba_tang" else F_TM_DU_DOAN
_KHOA_TM_DU_DOAN: Dict[str, float] = {}      # khoá trong bảng Tₘ → rmse dự kiến (K) của Tₘ dự đoán


def nguon_tm() -> str:
    """Nguồn Tₘ của tiến trình: "co_du_doan" hoặc "thuc_nghiem". Giá trị khác của NADES_NGUON_TM thì ValueError."""
    global _NGUON_TM
    if _NGUON_TM is None:
        import os
        v = os.environ.get("NADES_NGUON_TM", "co_du_doan").strip() or "co_du_doan"
        if v not in NGUON_TM_HOP_LE:
            raise ValueError("NADES_NGUON_TM phải là một trong %s, nhận %r" % (list(NGUON_TM_HOP_LE), v))
        _NGUON_TM = v
    return _NGUON_TM


def bo_sung_tm_du_doan() -> int:
    """Thêm Tₘ dự đoán vào bảng Tₘ TRONG BỘ NHỚ cho chất bảng chưa có Tₘ (không ghi tệp). Trả số khoá đã thêm.

    Theo khoá InChIKey ĐẦY ĐỦ; khoá 14 chỉ thêm khi mọi đồng phân cùng khoá 14 trong tệp có cùng Tₘ dự đoán (2.726 nhóm đồng phân lập
    thể lệch tới 188 K). Dòng có Tₘ thực nghiệm trong tệp (nguon_tm_dung = thuc_nghiem) không dùng ở phần này. Chất bảng đã có ΔHfus mà
    thiếu Tₘ thì giữ ΔHfus đó. Nhận Tₘ trong 120–700 K như bảng chính."""
    from src.training_v2 import khoi_tm_hm as TM
    b = TM.bang_tm_hm()
    ba_tang = che_do_kho() == "ba_tang"
    cot = ["inchikey", "inchikey14", "tm_du_doan_k", "rmse_du_kien_k", "nguon_tm_dung"] + (["tm_dung_k"] if ba_tang else [])
    tat_ca = pd.read_csv(f_tm_du_doan(), usecols=cot)
    if ba_tang and F_TM_DU_DOAN_TANG1.exists():
        tat_ca = pd.concat([tat_ca, pd.read_csv(F_TM_DU_DOAN_TANG1, usecols=cot)], ignore_index=True)
    tn = tat_ca[tat_ca["nguon_tm_dung"].astype(str) == "thuc_nghiem"] if ba_tang else None
    tat_ca = tat_ca[tat_ca["tm_du_doan_k"].between(120.0, 700.0)]
    d = tat_ca[tat_ca["nguon_tm_dung"].astype(str) == "du_doan"]
    # Dựng xong phần thêm rồi mới ghi vào bảng một lần (soát F4: lỗi giữa chừng không để bảng nạp dở).
    them: Dict[str, tuple] = {}
    khoa: Dict[str, float] = {}
    if ba_tang:
        # 17/12/2026 (kho ba tầng): Tₘ THỰC NGHIỆM của chất kho toàn cầu (PubChem, Wikidata, đã bỏ can_soat; `tm_dung_k` ưu tiên bảng đã
        #   chốt) cũng phải vào bảng, trước đây v1 chỉ đọc dòng du_doan nên chất đó thiếu Tₘ. Khoá đầy đủ, không thêm khoá 14 (đồng phân
        #   lập thể lệch Tₘ). Không ghi vào _KHOA_TM_DU_DOAN: đây là Tₘ thực nghiệm. Chất đã có Tₘ trong bảng thì giữ nguyên.
        for ik, tm in zip(tn["inchikey"].astype(str), pd.to_numeric(tn["tm_dung_k"], errors="coerce")):
            if not pd.notna(tm) or not 120.0 <= float(tm) <= 700.0:
                continue
            v = b.get(ik) or b.get(ik[:14])
            if v and v[0] is not None:
                continue
            them[ik] = (float(tm), v[1] if v else None)
    for ik, tm, rmse in zip(d["inchikey"].astype(str), d["tm_du_doan_k"].astype(float), d["rmse_du_kien_k"].astype(float)):
        v = b.get(ik) or b.get(ik[:14])
        if v and v[0] is not None:
            continue
        them[ik] = (tm, v[1] if v else None)
        khoa[ik] = rmse
    # Khoá 14: nhóm tính trên CẢ tệp (soát F3, 16/12/2026). Nhóm có dòng Tₘ thực nghiệm hay nhiều Tₘ dự đoán khác nhau thì không thêm,
    #   để chất khác cùng khung không mượn Tₘ dự đoán của một đồng phân.
    co_tn = set(tat_ca.loc[tat_ca["nguon_tm_dung"].astype(str) != "du_doan", "inchikey14"].astype(str))
    mot = d.groupby("inchikey14")["tm_du_doan_k"].agg(["nunique", "first"])
    rm = d.groupby("inchikey14")["rmse_du_kien_k"].max()
    for k14, (so, tm) in mot.iterrows():
        k14 = str(k14)
        if so != 1 or k14 in b or k14 in co_tn:
            continue
        them[k14] = (float(tm), None)
        khoa[k14] = float(rm[k14])
    b.update(them)
    _KHOA_TM_DU_DOAN.update(khoa)
    return len(them)


def _khoa_dung(inchikey: str, inchikey14: str):
    """Khoá của bảng Tₘ mà công cụ dùng cho chất này, theo đúng thứ tự tra `b.get(inchikey) or b.get(inchikey14)`."""
    from src.training_v2 import khoi_tm_hm as TM
    bo_sung_tm_ung_vien()
    b = TM.bang_tm_hm()
    for k in (str(inchikey), str(inchikey14)):
        if b.get(k):
            return k if b[k][0] is not None else None
    return None


def nguon_tm_chat(inchikey: str, inchikey14: str) -> Optional[str]:
    """"thuc_nghiem", "du_doan" hoặc None (không có Tₘ nào) cho Tₘ mà công cụ dùng."""
    k = _khoa_dung(inchikey, inchikey14)
    return None if k is None else ("du_doan" if k in _KHOA_TM_DU_DOAN else "thuc_nghiem")


def rmse_tm_du_doan(inchikey: str, inchikey14: str) -> Optional[float]:
    """Sai số dự kiến (K) của Tₘ dự đoán theo dải Tanimoto; None khi Tₘ là thực nghiệm hoặc không có."""
    k = _khoa_dung(inchikey, inchikey14)
    return _KHOA_TM_DU_DOAN.get(k) if k else None


def so_khoa_tm_du_doan() -> int:
    bo_sung_tm_ung_vien()
    return len(_KHOA_TM_DU_DOAN)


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


LO_CON = 2000      # số dòng tối đa mỗi lần dựng ma trận đặc trưng trong du_doan (~95 MB với 12.406 cột float32; 19/12 hạ từ 4000 vì máy cạn bộ nhớ ảo)


def du_doan(nhanh: str, bang: pd.DataFrame) -> dict:
    """Dự đoán ở THANG HỌC (log10 η, log1p σ, ln x CO₂, Tₑ K) → {y, lech_thanh_vien, tam}."""
    goi = nap(nhanh)
    if CH.NHANH[nhanh].get("them_tm_hm"):
        bo_sung_tm_ung_vien()
    # 17/12 tối: lượt kho ba tầng hết RAM vì mỗi lô 20.000 dòng dựng ma trận ~1 GB kèm vài bản sao. Chia thành lô con
    # LO_CON dòng (mỗi dòng dự đoán độc lập, số không đổi); mỗi nền dựng một lần cho mỗi lô con rồi bỏ ngay.
    tv = goi["thanh_vien"]
    nen_thu_tu: Dict[tuple, List[int]] = {}
    for i, v in enumerate(tv):
        nen_thu_tu.setdefault((v["nen"], bool(v["peoe"])), []).append(i)
    ys_lo: List[List[np.ndarray]] = [[] for _ in tv]
    for s in range(0, max(len(bang), 1), LO_CON):
        con = bang.iloc[s:s + LO_CON] if len(bang) > LO_CON else bang
        for (nen, peoe), ds_i in nen_thu_tu.items():
            X, _ = DT.dung_dac_trung(nhanh, con, nen, peoe)
            for i in ds_i:
                ys_lo[i].append(np.asarray(tv[i]["mo_hinh"].predict(X), float))
            del X
    ys = [np.concatenate(a) for a in ys_lo]
    Y = np.vstack(ys)
    return {"y": Y.mean(axis=0), "lech_thanh_vien": Y.std(axis=0) if len(ys) > 1 else None,
            "tam": bool(goi.get("tam")), "loai": goi.get("loai"),
            "hieu_nang": goi.get("hieu_nang"),
            "cau_hinh": [{"thuat_toan": v["thuat_toan"], "nen": v["nen"], "peoe": v["peoe"]} for v in goi["thanh_vien"]]}
