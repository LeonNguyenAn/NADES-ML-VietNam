# -*- coding: utf-8 -*-
"""Nguồn gốc tự nhiên của cấu tử (13/10/2026 tối, quyết định của đề tài).

Đề cương V14 (đoạn P88): "NADES là DES mà mọi cấu tử đều có nguồn gốc tự nhiên". Tiêu chí NP-like của đề tài (không kim loại, không
H334/H317 hài hoà, không ion kiểu chất lỏng ion) KHÔNG đòi nguồn gốc tự nhiên, nên trước đây công cụ gắn nhãn "NADES" cho cả hỗn hợp
chỉ gồm chất tổng hợp (ví dụ tetramethylammonium chloride với 1,2,3-triazole). Từ nay:
* "NADES": mọi cấu tử đạt NP-like VÀ có căn cứ nguồn gốc tự nhiên;
* "DES đạt NP-like": mọi cấu tử đạt NP-like nhưng có ít nhất một cấu tử CHƯA XÁC NHẬN nguồn gốc tự nhiên. Không gọi các cấu tử này là
  "chất tổng hợp": nhiều chất có trong tự nhiên nhưng không có trong VietHerb hay danh mục (ví dụ nonanoic acid, fenchyl alcohol),
  nên nhãn NADES ở đây là nhãn THẬN TRỌNG, chỉ gắn khi có căn cứ.

Cấu tử có nguồn gốc tự nhiên khi (1) có trong VietHerb (hợp chất ghi nhận trong cây thuốc Việt Nam, `vietherb_component_pool_v3.csv`,
so theo InChIKey 14 ký tự), hoặc (2) thuộc DANH MỤC chất chuyển hoá sơ cấp tự nhiên thường dùng làm NADES dưới đây (muối choline,
betaine, carnitine, urê, glycerol, đường, polyol, acid hữu cơ, amino acid protein), hoặc (3) là nước. Danh mục viết tường minh để soát;
tên không định danh được thì bỏ qua và in cảnh báo khi nạp.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

from nades_agent.dinh_danh import KHO_VH

DANH_MUC_TU_NHIEN = [
    # muối và ion lưỡng tính gốc chuyển hoá sơ cấp
    "choline chloride", "choline acetate", "acetylcholine chloride", "betaine", "betaine hydrochloride", "L-carnitine",
    # amino acid protein
    "glycine", "L-alanine", "L-proline", "L-serine", "L-threonine", "L-valine", "L-leucine", "L-isoleucine", "L-histidine",
    "L-lysine", "L-arginine", "L-glutamic acid", "L-aspartic acid", "L-glutamine", "L-asparagine", "L-cysteine", "L-methionine",
    "L-phenylalanine", "L-tryptophan",
    # đường và polyol
    "glucose", "D-glucose", "fructose", "D-fructose", "sucrose", "maltose", "xylose", "D-xylose", "arabinose", 
    "mannose", "ribose", "sorbitol", "D-sorbitol", "xylitol", "mannitol", "D-mannitol", "erythritol",
    "glycerol",
    # acid hữu cơ của chu trình chuyển hoá
    "citric acid", "malic acid", "L-malic acid", "lactic acid", "L-lactic acid", "tartaric acid", "L-tartaric acid", "oxalic acid",
    "succinic acid", "malonic acid", "glycolic acid", "pyruvic acid", "ascorbic acid", 
    # khác
    "urea",
]

_TU_NHIEN = None


def tap_tu_nhien() -> Dict[str, str]:
    """{InChIKey14: căn cứ} của mọi chất có nguồn gốc tự nhiên theo ba điều kiện trên (nhớ đệm trong phiên)."""
    global _TU_NHIEN
    if _TU_NHIEN is not None:
        return _TU_NHIEN
    from nades_agent import dinh_danh as DD
    ra = {}
    vh = pd.read_csv(KHO_VH, usecols=["inchikey14"])["inchikey14"].dropna().astype(str)
    for k in vh:
        ra[k] = "VietHerb"
    thieu = []
    for t in DANH_MUC_TU_NHIEN:
        d = DD.dinh_danh_chat(t, cho_phep_mang=False)
        if d.get("ok"):
            ra.setdefault(d["inchikey14"], "danh mục chất chuyển hoá tự nhiên")
        else:
            thieu.append(t)
    nuoc = DD.dinh_danh_chat("water")
    ra[nuoc["inchikey14"]] = "nước"
    if thieu:
        print("  nguon_goc: không định danh được trong danh mục (bỏ qua): %s" % ", ".join(thieu))
    _TU_NHIEN = ra
    return ra


def can_cu(inchikey14: str):
    """Căn cứ tự nhiên ('VietHerb', 'danh mục chất chuyển hoá tự nhiên', 'nước') hoặc None nếu chưa xác nhận nguồn gốc tự nhiên."""
    return tap_tu_nhien().get(str(inchikey14))


# 15/10/2026: thông
#   tin VietHerb của cấu tử gồm mã VietHerb, số loài cây, họ thực vật và các loài cây chứa chất. Tên khoa học lấy từ kho
#   `vietherb_component_pool_v3.csv`; tên tiếng Việt và họ của từng loài lấy từ bảng cây của bản tải VietHerb
#   (`data/Np_VietNam/vietherb_dump.json`, khoá "plants": eng, vn, fam), vì hai cột tên Việt và tên Latin của kho được sắp xếp riêng nên
#   không ghép cặp được theo vị trí. Thiếu bảng cây (ví dụ kho công khai chưa có phép của nhóm VietHerb) thì chỉ có tên khoa học.
VH_CAY = KHO_VH.parents[2] / "Np_VietNam" / "vietherb_dump.json"
NGUON_VIETHERB = "VietHerb (Nguyen-Vo và cộng sự, J. Chem. Inf. Model. 2019, 59, 1-9)"
SO_CAY_TOI_DA = 8
_VH = None


def _ten_khoa_hoc(t: str) -> str:
    """'Mentha Piperita' → 'Mentha piperita' (tên chi viết hoa chữ đầu, các chữ sau viết thường, như cách viết tên loài)."""
    p = str(t).strip().split()
    return " ".join([p[0][:1].upper() + p[0][1:].lower()] + [x.lower() for x in p[1:]]) if p else str(t)


def _bang_vietherb():
    """({InChIKey14: {"ma", "latin", "ho"}}, {tên khoa học viết thường: (tên tiếng Việt, họ)}), nhớ đệm trong phiên."""
    global _VH
    if _VH is not None:
        return _VH
    import json
    cot = {"inchikey14", "vn_id", "vh_plants_latin_final", "vh_families_final"}
    d = pd.read_csv(KHO_VH, usecols=lambda c: c in cot)
    bang = {}
    for _, r in d.iterrows():
        e = bang.setdefault(str(r["inchikey14"]), {"ma": set(), "latin": set(), "ho": set()})
        if pd.notna(r.get("vn_id")):
            v = r["vn_id"]
            e["ma"].add(str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v))
        e["latin"].update(c.strip() for c in str(r.get("vh_plants_latin_final") or "").split("|")
                          if c.strip() and not c.strip().startswith("+") and c.strip().lower() != "nan")
        e["ho"].update(h.strip() for h in str(r.get("vh_families_final") or "").split("|")
                       if h.strip() and h.strip().lower() != "nan")
    cay = {}
    if VH_CAY.exists():
        for p in json.loads(VH_CAY.read_text(encoding="utf-8")).get("plants", []):
            cay[str(p.get("eng", "")).strip().lower()] = (p.get("vn") or None, p.get("fam") or None)
    _VH = (bang, cay)
    return _VH


def thong_tin_vietherb(inchikey14: str, so_cay: int = SO_CAY_TOI_DA):
    """Thông tin VietHerb của một cấu tử, hoặc None nếu chất không có trong VietHerb."""
    bang, cay = _bang_vietherb()
    e = bang.get(str(inchikey14))
    if not e or not (e["latin"] or e["ma"]):
        return None
    ds = []
    for l in sorted(e["latin"], key=lambda s: s.lower()):
        vn, ho = cay.get(l.lower(), (None, None))
        ds.append({"ten_khoa_hoc": _ten_khoa_hoc(l), "ten_viet": vn, "ho": ho})
    ho_thuc_vat = sorted(e["ho"] | {x["ho"] for x in ds if x["ho"]})
    return {"ma_vietherb": sorted(e["ma"]), "so_loai_cay": len(ds), "ho_thuc_vat": ho_thuc_vat, "cay": ds[:so_cay],
            "so_cay_khong_liet_ke": max(0, len(ds) - so_cay), "nguon": NGUON_VIETHERB}


def nguon_goc_cau_tu(cau_tu: List[dict]) -> List[dict]:
    """cau_tu: kết quả định danh (có 'ten', 'inchikey14'). Cấu tử có trong VietHerb mang thêm khoá 'vietherb' (15/10/2026)."""
    ra = []
    for c in cau_tu:
        h = {"ten": c.get("ten"), "tu_nhien": can_cu(c.get("inchikey14")) is not None, "can_cu": can_cu(c.get("inchikey14"))}
        vh = thong_tin_vietherb(c.get("inchikey14"))
        if vh:
            h["vietherb"] = vh
        ra.append(h)
    return ra


_TEN_KHO = None


def _ik_theo_ten() -> Dict[str, str]:
    global _TEN_KHO
    if _TEN_KHO is None:
        from nades_agent import sang_loc as SL
        k = SL.dung_kho()
        _TEN_KHO = {str(t).lower(): str(ik) for t, ik in zip(k["ten"], k["inchikey14"])}
    return _TEN_KHO


def them_nguon_goc_ung_vien(ung_vien: list) -> list:
    """Gắn 'nguon_goc' cho từng ứng viên của công cụ Sàng lọc ('tự nhiên' khi cả hai cấu tử có căn cứ nguồn gốc tự nhiên, ngược lại
    'chưa xác nhận tự nhiên' kèm tên ở 'cau_tu_chua_xac_nhan_tu_nhien'). Tên cấu tử tra InChIKey qua kho cấu tử; ứng viên đã có khoá
    thì giữ."""
    m = _ik_theo_ten()
    for u in ung_vien or []:
        if not isinstance(u, dict) or "nguon_goc" in u:
            continue
        ten = [u.get("hba"), u.get("hbd")]
        chua = [t for t in ten if t and can_cu(m.get(str(t).lower(), "")) is None]
        u["nguon_goc"] = "tự nhiên" if not chua else "chưa xác nhận tự nhiên"
        if chua:
            u["cau_tu_chua_xac_nhan_tu_nhien"] = chua
        # 15/10/2026: họ thực vật và vài loài cây chứa chất (VietHerb) cho chất nhận, chất cho của ứng viên, rút gọn ba loài
        for vai, t in (("hba", ten[0]), ("hbd", ten[1])):
            vh = thong_tin_vietherb(m.get(str(t).lower(), "")) if t else None
            if vh and "vietherb_" + vai not in u:
                u["vietherb_" + vai] = {k: vh[k] for k in ("ma_vietherb", "so_loai_cay", "ho_thuc_vat")}
                u["vietherb_" + vai]["cay"] = vh["cay"][:3]
                u["vietherb_" + vai]["so_cay_khong_liet_ke"] = max(0, vh["so_loai_cay"] - 3)
    return ung_vien
