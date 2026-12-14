# -*- coding: utf-8 -*-
"""`dinh_danh()` - tên hoặc SMILES → cấu trúc chuẩn; tỉ lệ → phần mol; % khối lượng nước → cấu tử 3.

Nguồn tra (1–2 gộp ĐỒNG THỜI theo khoá định danh; 3 chỉ khi 1–2 không có; PubChem chỉ khi 1–3 không có):
  1. `data/tu_dien_chat` (curated_smiles_manual, alias_map, abbreviation_lookup) - đã soát tay / OPSIN.
  2. Tên ↔ SMILES trong 4 nhánh dữ liệu (component*_canonical, HBA_name/HBD_name).
  3. Kho VietHerb v3 (`compound_name`) - chỉ khi 1–2 không có, kể cả qua tiền tố lập thể, để tên đã định danh được trước khi
     VietHerb tra được theo tên (15/10/2026) giữ nguyên cấu trúc ("glucose" vẫn là D-glucose của dữ liệu, không mơ hồ với
     alpha-D-glucose của VietHerb).
  4. PubChem PUG-REST (trực tuyến, có bộ đệm `NADES_AGENT/_bo_dem/pubchem_ten.json`) - chỉ khi 1–3 không có.
Một tên khớp nhiều cấu trúc (khác InChIKey14) thì BÁO MƠ HỒ, không tự chọn.
LLM chỉ gợi ý tên tiếng Anh; hàm này mới là nơi quyết định cấu trúc (luật "LLM đề xuất, mã quyết").
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

import pandas as pd

from nades_agent import GOC_DES, THU_MUC_AGENT

TU_DIEN = GOC_DES / "data" / "tu_dien_chat"
KHO_VH = GOC_DES / "data" / "processed" / "screening_library" / "vietherb_component_pool_v3.csv"
BO_DEM = THU_MUC_AGENT / "_bo_dem" / "pubchem_ten.json"

NUOC = {"water", "nuoc", "nước", "h2o", "wat"}
# 21/10/2026:
# công tắc tra PubChem TRỰC TUYẾN. Mặc định bật để lượt đánh giá đã đóng và các script trên máy giữ hành vi cũ; bản web
# (`giao_dien_web.py`) tắt khi khởi động, chỉ tra dữ liệu đã lưu sẵn (từ điển chất có các tên tra PubChem trước, dữ liệu, VietHerb).
CHO_PHEP_PUBCHEM = True
_BANG: Optional[Dict[str, list]] = None


def chuan_ten(t: str) -> str:
    """Khoá so tên: chữ thường, bỏ mọi ký tự không phải chữ/số (như cột alias_chuan_hoa)."""
    return re.sub(r"[^0-9a-zà-ỹđ]", "", str(t).lower())


def _mol(smiles: str):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(str(smiles)) if smiles else None


def thong_tin_cau_truc(smiles: str) -> Optional[dict]:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    m = _mol(smiles)
    if m is None:
        return None
    ik = Chem.MolToInchiKey(m)
    return {"smiles": Chem.MolToSmiles(m), "inchikey": ik, "inchikey14": ik[:14],
            "mw": round(Descriptors.MolWt(m), 3), "so_manh": len(Chem.GetMolFrags(m))}


def _them(bang, ten, smiles, ten_chuan, nguon):
    k = chuan_ten(ten)
    if not k or not isinstance(smiles, str) or not smiles.strip():
        return
    bang.setdefault(k, []).append((smiles.strip(), str(ten_chuan), nguon))


def _dung_bang() -> Dict[str, list]:
    global _BANG
    if _BANG is not None:
        return _BANG
    bang: Dict[str, list] = {}
    cur = pd.read_csv(TU_DIEN / "curated_smiles_manual.csv", encoding="utf-8-sig")
    smi_chuan = dict(zip(cur["ten_chuan"].astype(str), cur["smiles"]))
    hien = dict(zip(cur["ten_chuan"].astype(str), cur["ten_hien_thi"].astype(str)))     # tên đọc được để báo cáo
    for _, r in cur.iterrows():
        _them(bang, r["ten_chuan"], r["smiles"], r["ten_hien_thi"], "tu_dien_chat")
        _them(bang, r["ten_hien_thi"], r["smiles"], r["ten_hien_thi"], "tu_dien_chat")
    al = pd.read_csv(TU_DIEN / "alias_map.csv", encoding="utf-8-sig")
    for _, r in al.iterrows():
        s = smi_chuan.get(str(r["ten_chuan"]))
        if s:
            _them(bang, r["alias"], s, hien.get(str(r["ten_chuan"]), r["ten_chuan"]), "tu_dien_chat (bí danh)")
    ab = pd.read_csv(TU_DIEN / "abbreviation_lookup.csv", encoding="utf-8-sig")
    for _, r in ab.iterrows():
        s = smi_chuan.get(str(r["ten_chuan"]))
        if s and "LOAI" not in str(r.get("ghi_chu", "")).upper():
            _them(bang, r["viet_tat"], s, hien.get(str(r["ten_chuan"]), r["ten_chuan"]), "tu_dien_chat (viết tắt)")
    from nades_agent import dung_hang as DH
    for nhanh in ("te", "co2", "visc", "cond"):
        d = DH.tham_chieu(nhanh)
        for i in (1, 2, 3):
            ct, cs = "component%d_canonical" % i, "smiles%d" % i
            if ct in d.columns and cs in d.columns:
                for t, s in d[[ct, cs]].dropna().drop_duplicates().itertuples(index=False):
                    _them(bang, t, s, t, "dữ liệu nhánh %s" % nhanh)
    vh = pd.read_csv(KHO_VH, usecols=["compound_name", "canonical_smiles"])
    # Chọn cột theo TÊN: usecols giữ thứ tự cột của tệp (canonical_smiles đứng trước); đọc theo vị trí thì khoá tra là SMILES,
    # VietHerb không tra được theo tên (bản tới 15/10/2026, HAN_CHE G22).
    for t, s in vh[["compound_name", "canonical_smiles"]].dropna().itertuples(index=False):
        _them(bang, t, s, t, "VietHerb v3")
    _BANG = bang
    return bang


def _tra_pubchem(ten: str) -> Tuple[Optional[str], Optional[str]]:
    """(SMILES, None) khi PubChem trả một cấu trúc; (None, None) khi PubChem không có tên hoặc trả nhiều cấu trúc;
    (None, lý do) khi không tra được (lỗi mạng, NCBI chặn, PubChem quá tải), để câu báo lỗi không nói "không tìm thấy trên PubChem"."""
    dem = json.loads(BO_DEM.read_text(encoding="utf-8")) if BO_DEM.exists() else {}
    if ten in dem:
        return dem[ten], None
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/%s/property/IsomericSMILES/JSON"
           % urllib.parse.quote(ten))
    smi = None
    try:
        with urllib.request.urlopen(url, timeout=20) as f:
            p = json.loads(f.read().decode("utf-8"))["PropertyTable"]["Properties"]
        cac = {(x.get("IsomericSMILES") or x.get("SMILES")) for x in p}
        cac.discard(None)
        if len({thong_tin_cau_truc(s)["inchikey14"] for s in cac if thong_tin_cau_truc(s)}) == 1:
            smi = sorted(cac)[0]
    except urllib.error.HTTPError as e:   # 404: PubChem không có tên này; cả hai trường hợp không ghi bộ đệm, lần sau tra lại
        return None, (None if e.code == 404 else "PubChem trả mã HTTP %d" % e.code)
    except Exception as e:               # lỗi mạng, hoặc NCBI chặn (chuyển sang trang HTML, không đọc được JSON)
        return None, "lỗi mạng hoặc NCBI chặn máy (%s)" % type(e).__name__
    dem[ten] = smi
    BO_DEM.parent.mkdir(parents=True, exist_ok=True)
    BO_DEM.write_text(json.dumps(dem, ensure_ascii=False, indent=1), encoding="utf-8")
    return smi, None


def _pubchem(ten: str) -> Optional[str]:
    """SMILES theo tên từ PubChem; None khi không có hoặc không tra được."""
    return _tra_pubchem(ten)[0]


# 21/10/2026 (chế độ định danh chất của bản web, `tra_dinh_danh.py`): hàm RIÊNG, không đổi `_tra_pubchem` mà hai công cụ kia và lượt
#   đánh giá đang dùng. `_tra_pubchem` gộp mọi CID: nhiều cấu trúc khác InChIKey14 thì trả None (câu báo nói "không tìm thấy", sai vì
#   thật ra là mơ hồ), cùng InChIKey14 khác lập thể thì lấy `sorted(cac)[0]` (chọn đại một đồng phân). Hàm này trả cả CID, tên và SMILES
#   của từng CID để lớp web báo mơ hồ hoặc "chưa xác định lập thể" kèm danh sách, không tự chọn. Bộ đệm riêng; yêu cầu không mang
#   thông tin người dùng (chỉ tên chất trong đường dẫn, không thêm tiêu đề); lỗi mạng không ghi đệm.
BO_DEM_UNG_VIEN = THU_MUC_AGENT / "_bo_dem" / "pubchem_ung_vien.json"
PUBCHEM_THOI_GIAN_CHO = 20      # giây, như `_tra_pubchem`


def _doc_url(url: str, timeout: float) -> bytes:
    """Đọc một URL (tách riêng để bộ kiểm thay bằng phản hồi giả, không gọi mạng)."""
    with urllib.request.urlopen(url, timeout=timeout) as f:
        return f.read()


def tra_pubchem_ung_vien(ten: str) -> dict:
    """{'cid_cau_truc': [{'cid', 'ten', 'smiles', 'inchikey', 'inchikey14'}, ...] (mỗi InChIKey đầy đủ một mục, CID nhỏ nhất, xếp theo
    CID), 'so_cid': số CID PubChem trả, 'loi': None} hoặc {'cid_cau_truc': [], 'so_cid': 0, 'loi': lý do không tra được}.

    InChIKey tính lại bằng RDKit từ SMILES của PubChem (cùng cách khoá của đề tài), không tin trường InChIKey của phản hồi."""
    dem = json.loads(BO_DEM_UNG_VIEN.read_text(encoding="utf-8")) if BO_DEM_UNG_VIEN.exists() else {}
    if ten in dem:
        return dem[ten]
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/%s/property/Title,IUPACName,IsomericSMILES/JSON"
           % urllib.parse.quote(ten))
    try:
        p = json.loads(_doc_url(url, PUBCHEM_THOI_GIAN_CHO).decode("utf-8"))["PropertyTable"]["Properties"]
    except urllib.error.HTTPError as e:   # 404: PubChem không có tên này (không ghi đệm, lần sau tra lại như `_tra_pubchem`)
        if e.code == 404:
            return {"cid_cau_truc": [], "so_cid": 0, "loi": None}
        return {"cid_cau_truc": [], "so_cid": 0, "loi": "PubChem trả mã HTTP %d" % e.code}
    except Exception as e:               # lỗi mạng, NCBI chặn (trang HTML), phản hồi sai dạng
        return {"cid_cau_truc": [], "so_cid": 0, "loi": "lỗi mạng hoặc NCBI chặn máy (%s)" % type(e).__name__}
    theo_khoa = {}
    for x in p if isinstance(p, list) else []:
        smi = x.get("IsomericSMILES") or x.get("SMILES")
        tt = thong_tin_cau_truc(smi) if isinstance(smi, str) else None
        if tt is None or not isinstance(x.get("CID"), int):
            continue
        cu = theo_khoa.get(tt["inchikey"])
        if cu is None or x["CID"] < cu["cid"]:
            theo_khoa[tt["inchikey"]] = {"cid": x["CID"], "ten": str(x.get("Title") or x.get("IUPACName") or ten),
                                         "smiles": tt["smiles"], "inchikey": tt["inchikey"], "inchikey14": tt["inchikey14"]}
    ra = {"cid_cau_truc": sorted(theo_khoa.values(), key=lambda v: v["cid"]), "so_cid": len(p) if isinstance(p, list) else 0,
          "loi": None}
    dem[ten] = ra
    BO_DEM_UNG_VIEN.parent.mkdir(parents=True, exist_ok=True)
    BO_DEM_UNG_VIEN.write_text(json.dumps(dem, ensure_ascii=False, indent=1), encoding="utf-8")
    return ra


def _ung_vien(k: str, vietherb: bool):
    """Mục khớp khoá k của VietHerb (vietherb=True) hoặc của từ điển và dữ liệu (False), kèm ghi chú nếu khớp qua tiền tố."""
    chon = lambda ds: [x for x in ds if (x[2] == "VietHerb v3") == vietherb]  # noqa: E731
    cac = chon(_dung_bang().get(k, []))
    if cac:
        return cac, ""
    # Dữ liệu thường ghi kèm tiền tố lập thể ("D-glucose", "L-proline"); người hỏi thường bỏ. Thử các tiền tố,
    # nhiều cấu trúc khác nhau thì vẫn báo mơ hồ để hỏi lại, không tự chọn.
    for tien_to in ("d", "l", "dl", "alpha", "beta", "α", "β", "alphad", "betad"):
        cac += chon(_dung_bang().get(tien_to + k, []))
    return cac, (" (khớp qua tiền tố lập thể, kiểm lại dạng đồng phân)" if cac else "")


def dinh_danh_chat(ten: str = None, smiles: str = None, cho_phep_mang: bool = True) -> dict:
    """Một cấu tử → {ok, ten, smiles, inchikey, inchikey14, mw, nguon} hoặc {ok: False, loi, ung_vien}."""
    if smiles:
        tt = thong_tin_cau_truc(smiles)
        if tt is None:
            return {"ok": False, "loi": "SMILES không đọc được: %s" % smiles}
        return {"ok": True, "ten": ten or tt["smiles"], "nguon": "SMILES người dùng", **tt}
    if not ten:
        return {"ok": False, "loi": "thiếu cả tên lẫn SMILES"}
    k = chuan_ten(ten)
    if k in {chuan_ten(x) for x in NUOC}:
        return {"ok": True, "ten": "water", "nguon": "quy ước", **thong_tin_cau_truc("O")}
    cac, ghi_chu = _ung_vien(k, vietherb=False)
    if not cac:
        cac, ghi_chu = _ung_vien(k, vietherb=True)          # VietHerb chỉ khi từ điển và dữ liệu không có
    # Mơ hồ xét theo CÙNG khoá định danh của dữ liệu (`ho_duong.khoa_chat`): InChIKey14, riêng họ đường dùng khoá đầy đủ,
    # nếu không glucose và mannose (chung khoá 14) sẽ bị coi là một chất.
    from src.training_v2.ho_duong import khoa_chat
    theo_khoa = {}
    for s, tc, ng in cac:
        tt = thong_tin_cau_truc(s)
        if tt:
            theo_khoa.setdefault(khoa_chat(tt["smiles"]), (tt, tc, ng))
    if len(theo_khoa) == 1:
        tt, tc, ng = next(iter(theo_khoa.values()))
        return {"ok": True, "ten": tc, "nguon": ng + ghi_chu, **tt}
    if len(theo_khoa) > 1:
        return {"ok": False, "loi": "tên '%s' khớp %d cấu trúc khác nhau" % (ten, len(theo_khoa)),
                "ung_vien": [{"ten": v[1], "smiles": v[0]["smiles"], "nguon": v[2]} for v in theo_khoa.values()]}
    if not cho_phep_mang or not CHO_PHEP_PUBCHEM:
        return {"ok": False, "loi": "không tìm thấy '%s' trong từ điển, dữ liệu hay VietHerb (chưa tra PubChem)" % ten}
    s, loi_mang = _tra_pubchem(ten)
    if s:
        return {"ok": True, "ten": ten, "nguon": "PubChem (tra trực tuyến)", **thong_tin_cau_truc(s)}
    if loi_mang:
        return {"ok": False, "loi": "không tìm thấy '%s' trong từ điển, dữ liệu hay VietHerb; không tra được PubChem: %s"
                % (ten, loi_mang)}
    return {"ok": False, "loi": "không tìm thấy '%s' trong từ điển, dữ liệu, VietHerb hay PubChem" % ten}


def ti_le_sang_x(ti_le: List[float]) -> List[float]:
    """Tỉ lệ mol (vd 1:2) → phần mol theo MOL PHÂN TỬ như bài ghi (muối tính là một đơn vị)."""
    tong = float(sum(ti_le))
    return [v / tong for v in ti_le]


def them_nuoc_theo_khoi_luong(x: List[float], mw: List[float], w_nuoc: float) -> List[float]:
    """Thêm nước w_nuoc (phần khối lượng, 0–1) vào DES khô có phần mol x → phần mol 3 cấu tử (tổng 1).

    4,5 % khối lượng nước trong ChCl:urea ≈ 27 % mol - đừng nhập % khối lượng như phần mol.
    """
    if not 0 <= w_nuoc < 1:
        raise ValueError("phần khối lượng nước phải trong [0, 1)")
    mw_des = sum(xi * mi for xi, mi in zip(x, mw))
    n_des = (1 - w_nuoc) / mw_des
    n_nuoc = w_nuoc / 18.015
    tong = n_des + n_nuoc
    return [xi * n_des / tong for xi in x] + [n_nuoc / tong]
