# -*- coding: utf-8 -*-
"""Các phép chia dữ liệu, MỘT bản duy nhất dùng chung cho cả bốn nhánh.

VÌ SAO CÓ FILE NÀY
------------------
Quy trình cũ chép cùng một hàm chia vào mười tám script, và chúng đã trôi thành
mười hai biến thể khác nhau. Khi rà mã huấn luyện ngày 08/09/2026, ba lỗi nặng
được tìm thấy trong chính những bản chép đó:

  1. Phép chia giữ chất mới chỉ lọc theo MỘT cột vai trò. Một chất bị giữ ra ở
     vai trò chất nhận vẫn xuất hiện ở vai trò chất cho trong tập huấn luyện.
     Đo lại trên chính các phép chia đã chạy: 77,5 phần trăm dòng kiểm tra của
     nhánh Tₑ, 42,8 của độ nhớt, 16,7 của CO₂, 3,5 của độ dẫn.
  2. Phép chia giữ ĐỒNG THỜI hai chất lấy giao làm tập kiểm tra rồi lấy phần bù
     của giao làm tập huấn luyện, nên chất bị giữ ra vẫn nằm trong tập huấn
     luyện ở 89 phần trăm số dòng kiểm tra.
  3. Phép phân tầng Tanimoto cũng chỉ lọc một cột, cùng bệnh với mục 1.

NGUYÊN TẮC CỦA BẢN NÀY
----------------------
Tập kiểm tra giữ nguyên định nghĩa cũ, để so sánh được với vòng trước. Tập huấn
luyện thì loại bỏ MỌI dòng có chất bị giữ ra ở BẤT KỲ vai trò nào. Những dòng
rơi khỏi cả hai bên gọi là dòng cầu nối, số lượng được ghi vào siêu dữ liệu để
báo cáo khai được.

Điểm cô lập Tanimoto tính trên toàn bộ tập, đây là hạn chế đã biết và được khai
trong siêu dữ liệu, xem khoá `canh_bao`.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    _CO_RDKIT = True
except Exception:                                    # pragma: no cover
    _CO_RDKIT = False


# ⚠⚠ 25/09/2026 (soát η/σ theo khuôn CO₂): NƯỚC KHÔNG BAO GIỜ bị giữ ra như "chất mới".
#   Vài hệ hai cấu tử ghi nước ở VAI TRÒ 2 (L-proline:nước, betaine:nước, ChCl:nước), nên nước lọt vào danh sách ứng viên
#   HBD. Khi bị bốc trúng, MỌI dòng có nước (η > 5.000, σ > 1.800) thành dòng cầu nối, rời tập học — đo trên η v252 / σ v92:
#   η 17, σ 16 lượt (phép chia × hạt giống) giữ ra nước, `tanimoto_hbd_kho` ở MỌI hạt giống (nước cô lập cấu trúc nhất).
#   Nước là đồng dung môi, không phải chất cấu thành DES cần ngoại suy; câu hỏi "chất mới" chỉ đặt cho HBA/HBD thật.
KHONG_GIU_RA = frozenset({"XLYOFNOQVPJJNP"})     # InChIKey14 của nước


# ---------------------------------------------------------------------------
# Lõi chống rò rỉ qua vai trò
# ---------------------------------------------------------------------------
def cot_dinh_danh(df: pd.DataFrame, cot: Sequence[str]) -> List[str]:
    """Những cột định danh cấu tử thực sự có trong khung dữ liệu."""
    return [c for c in cot if c and c in df.columns]


def _cham_chat_giu_ra(df: pd.DataFrame, cot: Sequence[str],
                      giu_ra: Iterable) -> np.ndarray:
    """Mặt nạ True cho mọi dòng chạm tới ít nhất một chất bị giữ ra."""
    giu = set(giu_ra)
    cham = np.zeros(len(df), dtype=bool)
    for c in cot_dinh_danh(df, cot):
        cham |= df[c].isin(giu).values
    return cham


def _dung_ket_qua(df: pd.DataFrame, cot: Sequence[str], giu_ra: Iterable,
                  mat_na_test: np.ndarray, meta: Dict) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Dựng cặp chỉ số huấn luyện và kiểm tra theo đúng nguyên tắc của file này."""
    cham = _cham_chat_giu_ra(df, cot, giu_ra)
    test_pos = np.where(mat_na_test)[0]
    train_pos = np.where(~cham)[0]
    meta = dict(meta)
    meta.update({
        # Danh sách chất bị giữ ra, ghi ở ĐÂY cho mọi phép chia giữ chất, để
        # thước đo rò rỉ không phải suy ngược từ tập kiểm tra. Suy ngược sẽ gom
        # nhầm cả cấu tử BẠN ĐỒNG HÀNH, vốn được phép nằm trong huấn luyện.
        "chat_giu_ra": sorted(str(x) for x in set(giu_ra)),
        "n_chat_giu_ra_thuc": len(set(giu_ra)),
        "n_train": int(len(train_pos)),
        "n_test": int(len(test_pos)),
        # Dòng cầu nối: có chất bị giữ ra ở vai trò khác nên không được vào tập
        # huấn luyện, nhưng cũng không thoả điều kiện của tập kiểm tra.
        "n_dong_cau_noi": int(cham.sum() - mat_na_test.sum()),
        "cot_dinh_danh": cot_dinh_danh(df, cot),
    })
    return train_pos, test_pos, meta


# ---------------------------------------------------------------------------
# Phép chia ngẫu nhiên
# ---------------------------------------------------------------------------
def chia_ngau_nhien(df: pd.DataFrame, seed: int,
                    ty_le_test: float = 0.30) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Chia ngẫu nhiên theo DÒNG. Chỉ để đối chiếu, không đo năng lực chất mới."""
    from sklearn.model_selection import train_test_split
    vt = np.arange(len(df))
    train_pos, test_pos = train_test_split(vt, test_size=ty_le_test,
                                           random_state=seed)
    return np.array(train_pos), np.array(test_pos), {
        "phuong_phap": "ngau_nhien_theo_dong",
        "ty_le_test": ty_le_test,
        "seed": seed,
        "n_train": int(len(train_pos)),
        "n_test": int(len(test_pos)),
        "canh_bao": ("Cùng một hệ có thể nằm ở cả hai bên, nên chỉ số của phép "
                     "chia này KHÔNG đo năng lực với chất mới."),
    }


# ---------------------------------------------------------------------------
# Giữ chất mới ở MỘT vai trò
# ---------------------------------------------------------------------------
def giu_chat_mot_vai_tro(df: pd.DataFrame, cot_vai_tro: str,
                         cot_dinh_danh_tat_ca: Sequence[str],
                         ty_le: float, seed: int,
                         so_dong_toi_thieu: int = 1) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Giữ một phần chất của cột vai trò cho trước ra khỏi tập huấn luyện.

    Tập kiểm tra là các dòng có chất bị giữ ra Ở CỘT ĐÓ, giống bản cũ. Tập huấn
    luyện loại mọi dòng chạm chất bị giữ ra ở BẤT KỲ cột vai trò nào.
    """
    rng = np.random.default_rng(seed)
    dem = df[cot_vai_tro].value_counts()
    hop_le = sorted(c for c in dem.index
                    if c and not pd.isna(c) and str(c).strip() != ""
                    and dem[c] >= so_dong_toi_thieu and c not in KHONG_GIU_RA)
    if not hop_le:
        return (np.arange(len(df)), np.array([], dtype=int),
                {"loi": "khong_co_chat_hop_le"})
    n_giu = max(1, int(np.round(len(hop_le) * ty_le)))
    giu_ra = set(rng.choice(hop_le, size=n_giu, replace=False).tolist())
    mat_na_test = df[cot_vai_tro].isin(giu_ra).values
    meta = {
        "phuong_phap": "giu_chat_mot_vai_tro",
        "cot_vai_tro": cot_vai_tro,
        "ty_le": ty_le,
        "seed": seed,
        "n_chat_hop_le": len(hop_le),
        "n_chat_giu_ra": n_giu,
    }
    return _dung_ket_qua(df, cot_dinh_danh_tat_ca, giu_ra, mat_na_test, meta)


# ---------------------------------------------------------------------------
# Giữ chất mới ở CẢ HAI vai trò
# ---------------------------------------------------------------------------
def giu_chat_hai_vai_tro(df: pd.DataFrame, cot1: str, cot2: str,
                         cot_dinh_danh_tat_ca: Sequence[str],
                         ty_le: float, seed: int,
                         kieu: str = "va") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Giữ chất ở cả hai vai trò.

    kieu = "va"    tập kiểm tra là dòng có CẢ HAI cấu tử đều bị giữ ra.
    kieu = "hoac"  tập kiểm tra là dòng có ÍT NHẤT MỘT cấu tử bị giữ ra.

    Cả hai kiểu đều dùng chung một tập huấn luyện: các dòng không chạm bất kỳ
    chất nào trong hợp của hai danh sách giữ ra. Đây là điểm khác bản cũ, bản cũ
    lấy phần bù của tập kiểm tra nên chất bị giữ ra vẫn lọt vào huấn luyện.
    """
    rng = np.random.default_rng(seed)
    hl1 = sorted(c for c in df[cot1].unique() if c and not pd.isna(c) and c not in KHONG_GIU_RA)
    hl2 = sorted(c for c in df[cot2].unique() if c and not pd.isna(c) and c not in KHONG_GIU_RA)
    n1 = max(1, int(np.round(len(hl1) * ty_le)))
    n2 = max(1, int(np.round(len(hl2) * ty_le)))
    g1 = set(rng.choice(hl1, size=n1, replace=False).tolist())
    g2 = set(rng.choice(hl2, size=n2, replace=False).tolist())
    if kieu == "va":
        mat_na_test = (df[cot1].isin(g1) & df[cot2].isin(g2)).values
    else:
        mat_na_test = (df[cot1].isin(g1) | df[cot2].isin(g2)).values
    meta = {
        "phuong_phap": "giu_chat_hai_vai_tro_" + kieu,
        "kieu": kieu,
        "ty_le": ty_le,
        "seed": seed,
        "n_chat_giu_ra_cot1": n1,
        "n_chat_giu_ra_cot2": n2,
    }
    return _dung_ket_qua(df, cot_dinh_danh_tat_ca, g1 | g2, mat_na_test, meta)


# ---------------------------------------------------------------------------
# Giữ theo ION CHÍNH (phép tham chiếu, 28/09/2026 — Leon: "thêm phép chia tham chiếu giữ theo ion chính cho các nhánh")
# ---------------------------------------------------------------------------
# Khoá chia là InChIKey14 của CẢ muối, nên ChCl, ChBr, choline acetate là ba "chất" khác nhau; trong khi lõi đặc trưng chỉ vân
# tay MẢNH CHÍNH (`_select_feature_mol`: mảnh nhiều carbon nhất). Giữ HBA "chưa thấy" vì thế chỉ là giữ MUỐI chưa thấy: soát mã
# G3 (27/09) đo 16–44 % chất giữ ra ở giu_hba có mảnh chính đã nằm trong tập học dưới muối khác. Phép chia này gom chất theo mảnh
# chính rồi giữ ra CẢ NHÓM, để đo câu hỏi "ion chưa thấy". Chất một mảnh giữ nguyên khoá chia (họ đường vẫn theo khoá đầy đủ).
def khoa_ion_chinh(smiles, khoa_chat) -> str:
    """Khoá nhóm ion chính của một chất: InChIKey14 của mảnh chính nếu chất nhiều mảnh, ngược lại chính khoá chia."""
    if not isinstance(smiles, str) or "." not in smiles:
        return khoa_chat
    from src.modeling_core.des_mpl_modeling import _select_feature_mol
    m, _ = _select_feature_mol(smiles)
    if m is None:
        return khoa_chat
    # KHÔNG gắn tiền tố: InChIKey14 không mang trạng thái proton hoá, nên betaine·HCl rơi đúng nhóm betaine, cholinium prolinat
    #   (mảnh chính prolinat) đúng nhóm L-prolin — cùng không gian khoá với chất một mảnh.
    return Chem.MolToInchiKey(m)[:14]


def manh_huu_co(smiles, khoa_chat) -> frozenset:
    """Tập khoá mọi mảnh HỮU CƠ (≥ 2 C) của một chất — gồm cả đối ion; chất một mảnh -> {khoá chia}.

    29/09/2026 (soát mã lượt 3, N1): giữ theo mảnh chính thôi thì ion bị giữ ra vẫn lọt vào tập học dưới dạng ĐỐI ION của muối
    khác (choline trong cholinium phenolat, TEA trong TEA thymolat), mà khối đối ion của đặc trưng vẫn "thấy" nó. Ngưỡng ≥ 2 C bỏ
    ion vô cơ / một-carbon dùng chung khắp nơi (Cl⁻, Br⁻, CO₃²⁻, SCN⁻, formiat) — giữ chúng ra thì mất gần hết tập học.
    """
    if not isinstance(smiles, str) or "." not in smiles:
        return frozenset([khoa_chat])
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return frozenset([khoa_chat])
    ra = set()
    for f in Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True):
        if sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 6) >= 2:
            ra.add(Chem.MolToInchiKey(f)[:14])
    ra.add(khoa_ion_chinh(smiles, khoa_chat))          # mảnh chính luôn có mặt (kể cả khi nó < 2 C)
    return frozenset(ra)


def bang_manh_huu_co(df: pd.DataFrame, cot_dinh_danh_tat_ca: Sequence[str],
                     cot_smiles_tat_ca: Sequence[str]) -> Dict[str, frozenset]:
    """Ánh xạ khoá chia -> tập khoá mảnh hữu cơ (xem `manh_huu_co`), dựng trên mọi cột vai trò."""
    ra: Dict[str, frozenset] = {}
    for c_id, c_smi in zip(cot_dinh_danh_tat_ca, cot_smiles_tat_ca):
        if not c_id or c_id not in df.columns or not c_smi or c_smi not in df.columns:
            continue
        for k, s in df[[c_id, c_smi]].dropna(subset=[c_id]).drop_duplicates(c_id).values:
            if k and k not in ra:
                ra[k] = manh_huu_co(s, k)
    return ra


def _so_c_nhom(df: pd.DataFrame, cot_dinh_danh_tat_ca: Sequence[str], cot_smiles_tat_ca: Sequence[str],
               nhom: Dict[str, str]) -> Dict[str, int]:
    """Số carbon của mảnh chính mỗi nhóm (lấy nhỏ nhất trên các chất của nhóm)."""
    from src.modeling_core.des_mpl_modeling import _select_feature_mol
    ra: Dict[str, int] = {}
    for c_id, c_smi in zip(cot_dinh_danh_tat_ca, cot_smiles_tat_ca):
        if not c_id or c_id not in df.columns or not c_smi or c_smi not in df.columns:
            continue
        for k, s in df[[c_id, c_smi]].dropna().drop_duplicates(c_id).values:
            if k not in nhom:
                continue
            m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            if m is None:
                continue
            if "." in s:
                m, _ = _select_feature_mol(s)
                if m is None:
                    continue
            n_c = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6)
            g = nhom[k]
            ra[g] = min(ra.get(g, n_c), n_c)
    return ra


def bang_ion_chinh(df: pd.DataFrame, cot_dinh_danh_tat_ca: Sequence[str],
                   cot_smiles_tat_ca: Sequence[str]) -> Dict[str, str]:
    """Ánh xạ khoá chia -> khoá nhóm ion chính, dựng trên mọi cột vai trò của khung dữ liệu."""
    ra: Dict[str, str] = {}
    for c_id, c_smi in zip(cot_dinh_danh_tat_ca, cot_smiles_tat_ca):
        if not c_id or c_id not in df.columns or not c_smi or c_smi not in df.columns:
            continue
        for k, s in df[[c_id, c_smi]].dropna(subset=[c_id]).drop_duplicates(c_id).values:
            if k and k not in ra:
                ra[k] = khoa_ion_chinh(s, k)
    return ra


def giu_ion_chinh_mot_vai_tro(df: pd.DataFrame, cot_vai_tro: str,
                              cot_dinh_danh_tat_ca: Sequence[str],
                              cot_smiles_tat_ca: Sequence[str],
                              ty_le: float, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Như `giu_chat_mot_vai_tro` nhưng bốc NHÓM ion chính thay vì từng chất.

    Ứng viên là các nhóm của chất ở cột vai trò đã cho; giữ ra MỌI chất (ở mọi vai trò) thuộc nhóm bị bốc. Tập kiểm tra là dòng có
    chất giữ ra Ở CỘT ĐÓ; tập huấn luyện loại mọi dòng chạm chất giữ ra ở bất kỳ vai trò nào — cùng lõi `_dung_ket_qua`.
    """
    rng = np.random.default_rng(seed)
    nhom = bang_ion_chinh(df, cot_dinh_danh_tat_ca, cot_smiles_tat_ca)
    # 29/09 (soát mã lượt 4, N1): BỎ khỏi ứng viên nhóm có mảnh chính < 2 C (SCN⁻ của NH₄SCN, Cl⁻ của NH₄Cl, guanidinium…) — các ion
    #   ấy không nằm trong tập mảnh `manh_huu_co` (ngưỡng ≥ 2 C) nên giữ nhóm của chúng ra vẫn để lọt chúng làm đối ion ở tập học.
    so_c = _so_c_nhom(df, cot_dinh_danh_tat_ca, cot_smiles_tat_ca, nhom)
    hop_le = sorted({nhom[c] for c in df[cot_vai_tro].dropna().unique()
                     if c and str(c).strip() != "" and c not in KHONG_GIU_RA and c in nhom
                     and so_c.get(nhom[c], 2) >= 2})
    if not hop_le:
        return (np.arange(len(df)), np.array([], dtype=int),
                {"loi": "khong_co_nhom_hop_le"})
    n_giu = max(1, int(np.round(len(hop_le) * ty_le)))
    nhom_giu = set(rng.choice(hop_le, size=n_giu, replace=False).tolist())
    # 29/09 (N1): giữ ra MỌI chất có một mảnh hữu cơ thuộc nhóm bị bốc — kể cả khi mảnh ấy chỉ là đối ion của muối khác
    manh = bang_manh_huu_co(df, cot_dinh_danh_tat_ca, cot_smiles_tat_ca)
    giu_ra = {k for k, g in nhom.items()
              if k not in KHONG_GIU_RA and (g in nhom_giu or manh.get(k, frozenset()) & nhom_giu)}
    mat_na_test = df[cot_vai_tro].isin(giu_ra).values
    meta = {
        "phuong_phap": "giu_ion_chinh_mot_vai_tro",
        "cot_vai_tro": cot_vai_tro,
        "ty_le": ty_le,
        "seed": seed,
        "n_nhom_hop_le": len(hop_le),
        "n_nhom_giu_ra": n_giu,
        "nhom_giu_ra": sorted(nhom_giu),
        "n_nhom_nhieu_chat": int(sum(1 for g in set(nhom.values())
                                     if sum(1 for v in nhom.values() if v == g) > 1)),
        "canh_bao": ("Phép THAM CHIẾU, không vào R² Thực dụng hay R² nhỏ nhất. Nhóm bốc theo mảnh chính (nhiều carbon nhất) ở vai "
                     "trò HBA; giữ ra mọi chất chứa mảnh hữu cơ (≥ 2 C) thuộc nhóm, kể cả khi là đối ion. Ion vô cơ / một-carbon "
                     "(Cl⁻, Br⁻, CO₃²⁻, SCN⁻, formiat…) vẫn có thể đã gặp ở tập học."),
    }
    return _dung_ket_qua(df, cot_dinh_danh_tat_ca, giu_ra, mat_na_test, meta)


# ---------------------------------------------------------------------------
# Phân tầng theo độ tương đồng Tanimoto
# ---------------------------------------------------------------------------
def _dau_van_tay(df: pd.DataFrame, cot_vai_tro: str, cot_smiles: str,
                 n_bit: int = 1024, ban_kinh: int = 2) -> Dict[str, object]:
    if not _CO_RDKIT:
        raise RuntimeError("Cần RDKit để phân tầng Tanimoto")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=ban_kinh, fpSize=n_bit)
    ra: Dict[str, object] = {}
    for chat, smi in zip(df[cot_vai_tro], df[cot_smiles]):
        if chat in ra or chat in KHONG_GIU_RA or not isinstance(smi, str) or not smi.strip():
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            ra[chat] = gen.GetFingerprint(mol)
    return ra


def _diem_co_lap(van_tay: Dict[str, object]) -> Dict[str, float]:
    """Độ tương đồng lớn nhất của mỗi chất so với mọi chất khác trong tập."""
    ten = list(van_tay.keys())
    ra: Dict[str, float] = {}
    for i, c in enumerate(ten):
        khac = [van_tay[t] for j, t in enumerate(ten) if j != i]
        if not khac:
            ra[c] = 0.0
            continue
        ra[c] = float(max(DataStructs.BulkTanimotoSimilarity(van_tay[c], khac)))
    return ra


def phan_tang_tanimoto(df: pd.DataFrame, cot_vai_tro: str, cot_smiles: str,
                       cot_dinh_danh_tat_ca: Sequence[str],
                       tang: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Giữ ra nhóm chất theo tầng độ cô lập cấu trúc.

    tang = "kho" là nhóm chất khác biệt nhất so với phần còn lại, "vua" là nhóm
    giống vừa phải, "de" là nhóm giống nhiều nhất.
    """
    van_tay = _dau_van_tay(df, cot_vai_tro, cot_smiles)
    diem = _diem_co_lap(van_tay)
    if not diem:
        return (np.arange(len(df)), np.array([], dtype=int),
                {"loi": "khong_dung_duoc_dau_van_tay"})
    ten = np.array(list(diem.keys()))
    gia = np.array([diem[c] for c in ten])
    n1 = float(np.percentile(gia, 33.33))
    n2 = float(np.percentile(gia, 66.67))
    if tang == "kho":
        mat_na = gia <= n1
    elif tang == "vua":
        mat_na = (gia > n1) & (gia <= n2)
    else:
        mat_na = gia > n2
    giu_ra = set(ten[mat_na].tolist())
    mat_na_test = df[cot_vai_tro].isin(giu_ra).values
    meta = {
        "phuong_phap": "phan_tang_tanimoto",
        "cot_vai_tro": cot_vai_tro,
        "tang": tang,
        "n_chat_giu_ra": len(giu_ra),
        "diem_co_lap_trung_binh": (round(float(np.mean([diem[c] for c in giu_ra])), 4)
                                   if giu_ra else None),
        "canh_bao": ("Điểm cô lập tính trên TOÀN BỘ tập trước khi chia, không "
                     "phải khoảng cách tới tập huấn luyện sau khi chia. Phép "
                     "chia này tất định, không đổi theo hạt giống."),
    }
    return _dung_ket_qua(df, cot_dinh_danh_tat_ca, giu_ra, mat_na_test, meta)


# ---------------------------------------------------------------------------
# Chia theo thành phần, chỉ dùng cho nhánh có hệ ba cấu tử
# ---------------------------------------------------------------------------
def chia_theo_x3(df: pd.DataFrame, x3_dich: float,
                 dung_sai: float = 0.005) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Giữ ra dải thành phần cấu tử ba. Không liên quan tới định danh chất."""
    mat_na_test = (df["num_components"].eq(3)
                   & df["x3"].between(x3_dich - dung_sai, x3_dich + dung_sai)).values
    test_pos = np.where(mat_na_test)[0]
    train_pos = np.where(~mat_na_test)[0]
    return train_pos, test_pos, {
        "phuong_phap": "x3_exact_noi_suy",
        "x3_dich": x3_dich,
        "dai_x3": [round(x3_dich - dung_sai, 4), round(x3_dich + dung_sai, 4)],
        "n_train": int(len(train_pos)),
        "n_test": int(len(test_pos)),
        "n_dong_cau_noi": 0,
    }
