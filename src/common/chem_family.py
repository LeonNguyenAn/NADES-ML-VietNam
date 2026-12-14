# -*- coding: utf-8 -*-
"""
chem_family.py — BỘ PHÂN LOẠI NHÓM HOÁ HỌC CANONICAL (dùng chung toàn dự án).
2026-06-11: hợp nhất 3 bộ family rời rạc (report_database, build_3strategy_pools,
build_separate_reports) → 1 nguồn duy nhất. Chỉ phụ thuộc RDKit.
2026-06-18: tách "Amoni bậc 4" (chỉ N⁺ bậc 4 thật, H0) khỏi "Amoni proton hoá"
(amin proton hoá R-NHx⁺ còn N-H) + thêm "Onium khác" (As/Se/Sb/Te) để As⁺ không
bị rơi nhầm vào "Alcohol".

API:
  classify_family(smiles) -> nhãn tiếng Việt (1 trong FAMILY_LABELS)
  FAMILY_LABELS           -> list nhãn theo thứ tự ưu tiên
  FAMILY_DISPLAY          -> [(nhãn, mô tả SMARTS, ví dụ chất)] cho bảng chú giải

Thứ tự = ưu tiên (cụ thể → tổng quát), match-first-wins. Chất có kim loại
hoặc không có carbon → "Muối vô cơ/halide" (ưu tiên cao nhất).
"""
from rdkit import Chem

# (nhãn, [SMARTS...], "ví dụ chất")
_FAMILY = [
    ("Choline & dẫn xuất",        ["[OX2]CC[N+](C)(C)C"],                     "Choline chloride, acetylcholine"),
    ("Betaine/Zwitterion",        ["[NX4+].C(=O)[O-]", "C(=O)[O-]"],          "Betaine, glycine zwitterion"),
    ("Amoni bậc 4",               ["[NX4+;H0]"],                               "TMA, TEA, tetrabutylammonium (N⁺ không H)"),
    ("Amoni proton hoá",          ["[NX4+;!H0]"],                              "R-NH₃⁺, amin proton hoá (cation, còn N-H)"),
    ("Imidazolium",               ["[n+]1cncc1", "c1c[n+](C)cn1"],            "1-alkyl-3-methylimidazolium"),
    ("Pyridinium",                ["[n+]1ccccc1"],                            "N-alkylpyridinium"),
    ("Phosphonium",               ["[P+]"],                                    "Tetraalkylphosphonium"),
    ("Sulfonium",                 ["[S+]"],                                    "Trialkylsulfonium"),
    ("Onium khác",                ["[As+]", "[Se+]", "[Sb+]", "[Te+]"],       "Arsonium, selenonium (onium hiếm)"),
    # ⭐ 26/09/2026: azole trung hoà hoặc anion (imidazole, pyrazole, triazole) trước đây rơi
    #   vào "Khác" (CO₂: imidazole 204 lượt). Đặt SAU các cation vòng thơm.
    ("Azole",                     ["[n;r5]"],                                  "Imidazole, pyrazole, 1,2,4-triazole"),
    ("Amino acid",                ["[NX3,NX4+][CX4][CX3](=O)[OX1-,OX2H1]"],   "Glycine, alanine, proline"),
    # ⭐ 26/09/2026: PTSA·H₂O từng bị gắn "Nước" vì không nhóm nào khớp phần axit sulfonic.
    ("Acid sulfonic",             ["[SX4](=O)(=O)[OX2H1]"],                   "p-Toluenesulfonic, methanesulfonic acid"),
    ("Đường/Polyol",              ["[CX4](O)[CX4](O)[CX4]O"],                 "Glucose, glycerol, sorbitol"),
    ("Acid carboxylic mạch dài",  ["CCCCCCCCC(=O)[OX2H1]"],                   "Decanoic, lauric, palmitic acid"),
    ("Acid carboxylic",           ["C(=O)[OX2H1]"],                           "Acetic, oxalic, malic acid"),
    ("Amide/Urea",                ["[NX3][CX3](=O)"],                         "Urea, acetamide"),
    ("Phenol",                    ["c[OX2H]"],                                "Phenol, hydroquinone, catechol"),
    ("Diol",                      ["[CX4][OX2H].[CX4][OX2H]"],                "Ethylene glycol, 1,4-butanediol"),
    ("Amine",                     ["[NX3;H2,H1;!$(NC=O);!$(N=*)]"],           "MEA, DEA, ethylenediamine"),
    ("Ester",                     ["[#6][CX3](=O)[OX2][#6]"],                 "Methyl acetate, lactate"),
    ("Ether",                     ["[OD2]([#6])[#6]"],                        "Dioxolane, glyme"),
    ("Nitrile",                   ["C#N"],                                     "Acetonitrile, glutaronitrile"),
    ("Ketone",                    ["[#6][CX3](=O)[#6]"],                      "Camphor, menthone"),
    ("Aldehyde",                  ["[CX3H1](=O)[#6]"],                        "Citronellal, cinnamaldehyde"),
    ("Phosphine oxide",           ["[PX4](=O)([#6])([#6])[#6]"],              "Trioctylphosphine oxide (TOPO)"),
    ("Alcohol",                   ["[CX4][OX2H]"],                            "Ethanol, methanol"),
    ("Nước",                      ["[OX2H2]"],                                "H₂O"),
]

# kim loại thường gặp trong muối DES/IL
_METALS = {3, 11, 12, 13, 19, 20, 24, 25, 26, 28, 29, 30, 47}

def _compile():
    out = []
    for label, smarts_list, ex in _FAMILY:
        mols = []
        for s in smarts_list:
            q = Chem.MolFromSmarts(s) or Chem.MolFromSmiles(s)
            if q is not None:
                mols.append(q)
        out.append((label, mols, ex))
    return out

_PATTERNS = _compile()
_cache = {}

FAMILY_LABELS = [lbl for lbl, _, _ in _FAMILY] + ["Muối vô cơ/halide", "Khác", "Không xác định"]
FAMILY_DISPLAY = [(lbl, " / ".join(s), ex) for lbl, s, ex in _FAMILY] + [
    ("Muối vô cơ/halide", "kim loại hoặc không có C", "NaCl, KBr, ZnCl₂"),
]

def classify_family(smi):
    """Trả về nhãn nhóm hoá học canonical (tiếng Việt) cho 1 SMILES."""
    if not isinstance(smi, str) or not smi.strip() or smi.strip().lower() == "nan":
        return "Không xác định"
    if smi in _cache:
        return _cache[smi]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        _cache[smi] = "Không xác định"; return "Không xác định"
    # ⭐ 26/09/2026: chất NGẬM NƯỚC (hydrate, vd PTSA·H₂O) phân loại theo phần không phải
    #   nước; chỉ gọi là "Nước" khi chất CHỈ là nước.
    frags = Chem.GetMolFrags(m, asMols=True)
    khong_nuoc = [f for f in frags if Chem.MolToSmiles(f) != "O"]
    if khong_nuoc and len(khong_nuoc) < len(frags):
        m = khong_nuoc[0]
        for f in khong_nuoc[1:]:
            m = Chem.CombineMols(m, f)
    if not khong_nuoc:
        _cache[smi] = "Nước"; return "Nước"
    ncarbon = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6)
    if any(a.GetAtomicNum() in _METALS for a in m.GetAtoms()) or ncarbon == 0:
        _cache[smi] = "Muối vô cơ/halide"; return "Muối vô cơ/halide"
    for label, qs, _ in _PATTERNS:
        for q in qs:
            try:
                if m.HasSubstructMatch(q):
                    _cache[smi] = label; return label
            except Exception:
                continue
    _cache[smi] = "Khác"; return "Khác"
