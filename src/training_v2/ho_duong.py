# -*- coding: utf-8 -*-
"""NGOẠI LỆ HỌ ĐƯỜNG cho khoá định danh chất. Lệnh Leon 15/09/2026.

VÌ SAO CÓ FILE NÀY
------------------
Khoá định danh của dự án là **InChIKey14** — 14 ký tự đầu, tức mã hoá BỘ KHUNG và
bỏ lập thể. Án lệ `feedback_giu_inchikey14` chốt giữ nó, vì đo 36 ca thấy khoá 14
chỉ gộp *từ đồng nghĩa* (`lactate` ≡ `lactic acid`) hay *bất nhất lập thể của cùng
một chất*. Đổi sang khoá đầy đủ sẽ TÁCH chúng và phá phép khử trùng lặp.

⚠⚠ Rà lại 15/09/2026 thấy câu ấy **không còn đúng cho HỌ ĐƯỜNG**. Bốn khoá 14 gộp
hai chất THẬT SỰ khác nhau, vì đường và rượu đường là đồng phân lập thể của nhau:

```
FBPFZTCFMRRESA   mannitol  ≠ sorbitol       (Tₑ với ChCl: 385,15 với 284,15 K)
HEBKCHPVOIAQTA   xylitol   ≠ adonitol
SRBFZHDQGSBBOR   arabinose ≠ d-ribose ≠ d-xylose
WQZGKKKJIJFFOK   d-glucose ≠ d-mannose
```

Thiệt hại đo được trước khi vá: **η 77 điểm · Tₑ 5 · σ 0 · CO₂ 0** bị gom sai.

CÁCH LÀM — ngoại lệ CÓ MỤC TIÊU, không đổi toàn bộ
--------------------------------------------------
`la_ho_duong(mol)` nhận ra đường và rượu đường bằng CẤU TRÚC. Với riêng họ ấy,
khoá định danh dùng **InChIKey ĐẦY ĐỦ**; mọi chất khác giữ nguyên khoá 14, nên lý
do giữ khoá 14 cho họ axit/bazơ liên hợp vẫn còn nguyên hiệu lực.

⚠⚠ ĐIỀU KIỆN "KHÔNG CÓ NHÓM CARBONYL" LÀ BẮT BUỘC. Bỏ nó thì luật vơ luôn **axit
tartric** (`FEWJPZIEWOKRBE`, ba cách ghi `tartaric acid` · `l-tartaric acid` ·
`dl-tartaric acid`) và **axit ascorbic** — chúng có COOH nên không phải đường, và
tách `l-` khỏi `dl-` là tách oan đúng cái mà án lệ cấm.

⚠⚠ ĐỔI KHOÁ CHƯA ĐỦ — PHẢI THỐNG NHẤT SMILES TRƯỚC. Dữ liệu ghi cùng một chất
bằng nhiều SMILES khác độ đầy lập thể: `sorbitol` có 211 ô đủ lập thể và 48 ô
KHÔNG lập thể; `mannose` có hai cách ghi khác nhau ở tâm anome. Nếu đổi sang khoá
đầy đủ mà không thống nhất trước thì một chất bị TÁCH làm hai — đúng cái bẫy án
lệ cảnh báo. Việc thống nhất do `thong_nhat_smiles_duong.py` làm, theo bằng chứng
của chính dữ liệu (TÊN -> SMILES đủ lập thể phổ biến nhất mang tên ấy), không do
ai đoán lập thể.
"""
from __future__ import annotations

_OH = None


def _mau_oh():
    global _OH
    if _OH is None:
        from rdkit import Chem
        _OH = Chem.MolFromSmarts("[OX2H]")
    return _OH


def la_ho_duong(m) -> bool:
    """Phân tử có phải đường hoặc rượu đường không.

    Điều kiện, tất cả phải đúng:
      1. chỉ gồm C, H, O            — loại muối, amin, chất lỏng ion
      2. không thơm, không mang điện
      3. 3 tới 12 carbon
      4. >= 3 nhóm hydroxyl
      5. KHÔNG có carbonyl          — loại axit tartric, axit ascorbic (xem đầu file)
      6. >= 2 tâm lập thể           — dưới mức này thì khoá 14 và khoá đầy đủ
                                      trùng nhau, đổi cũng không được gì
                                      (glyxerol, etylen glycol nằm ngoài vì điều này)
      7. mạch hở, hoặc đúng MỘT vòng chứa đúng MỘT oxy (furanose / pyranose)
    """
    from rdkit import Chem
    if m is None:
        return False
    if any(a.GetSymbol() not in ("C", "H", "O") for a in m.GetAtoms()):
        return False
    if any(a.GetIsAromatic() for a in m.GetAtoms()):
        return False
    if Chem.GetFormalCharge(m) != 0:
        return False
    nc = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C")
    if not (3 <= nc <= 12):
        return False
    if len(m.GetSubstructMatches(_mau_oh())) < 3:
        return False
    for b in m.GetBonds():                       # điều kiện 5
        if b.GetBondType().name == "DOUBLE":
            s = {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()}
            if s == {"C", "O"}:
                return False
    tam = Chem.FindMolChiralCenters(m, includeUnassigned=True,
                                    useLegacyImplementation=False)
    if len(tam) < 2:
        return False
    ri = m.GetRingInfo()
    if ri.NumRings() == 0:
        return True
    if ri.NumRings() != 1:
        return False
    vong = ri.AtomRings()[0]
    return sum(1 for i in vong if m.GetAtomWithIdx(i).GetSymbol() == "O") == 1


def khoa_chat(smiles: str) -> str:
    """Khoá định danh: InChIKey ĐẦY ĐỦ cho họ đường, 14 ký tự cho mọi chất khác.

    Đọc không ra phân tử thì trả lại chính chuỗi đã cắt khoảng trắng — y như
    `dac_trung._dinh_danh_chat` vẫn làm.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    t = str(smiles).strip()
    m = Chem.MolFromSmiles(t) if t else None
    if m is None:
        return t
    k = Chem.MolToInchiKey(m)
    return k if la_ho_duong(m) else k[:14]


def _tu_kiem() -> bool:
    """Luật phải BẮT họ đường và THA mọi thứ dễ nhầm. Án lệ bắt buộc hai chiều."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    print("TỰ KIỂM luật họ đường")
    ca_bat = [("sorbitol", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO"),
              ("d-mannitol", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
              ("d-glucose", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"),
              ("d-xylose", "O[C@@H]1[C@H](O)[C@H](O)CO[C@H]1O"),
              ("adonitol", "OC[C@@H](O)[C@@H](O)[C@@H](O)CO")]
    ca_tha = [("glyxerol (0 tâm lập thể)", "OCC(O)CO"),
              ("etylen glycol", "OCCO"),
              ("axit tartric (CÓ carbonyl)", "O=C(O)[C@H](O)[C@@H](O)C(=O)O"),
              ("axit ascorbic (CÓ carbonyl)", "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O"),
              ("cholin clorua", "C[N+](C)(C)CCO.[Cl-]"),
              ("menthol (1 OH)", "CC(C)[C@H]1CC[C@@H](C)C[C@@H]1O"),
              ("axit decanoic", "CCCCCCCCCC(=O)O")]
    ok = True
    for ten, smi in ca_bat:
        r = la_ho_duong(Chem.MolFromSmiles(smi))
        ok &= r
        print("   %s BẮT %s" % ("✅" if r else "✖", ten))
    for ten, smi in ca_tha:
        r = la_ho_duong(Chem.MolFromSmiles(smi))
        ok &= not r
        print("   %s tha  %s" % ("✅" if not r else "✖", ten))
    # khoá: hai chất khác nhau PHẢI khác khoá; cùng chất PHẢI cùng khoá
    k_sor = khoa_chat("OC[C@@H](O)[C@@H](O)[C@H](O)[C@@H](O)CO")
    k_man = khoa_chat("OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO")
    k_cho = khoa_chat("C[N+](C)(C)CCO.[Cl-]")
    tach = k_sor != k_man
    dai = len(k_sor) == 27 and len(k_cho) == 14
    ok &= tach and dai
    print("   %s sorbitol và mannitol nay KHÁC khoá (%s ≠ %s)"
          % ("✅" if tach else "✖", k_sor[:20], k_man[:20]))
    print("   %s khoá đường dài 27, khoá chất thường dài 14" % ("✅" if dai else "✖"))
    print("   -> %s" % ("ĐẠT" if ok else "HỎNG"))
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _tu_kiem() else 2)
