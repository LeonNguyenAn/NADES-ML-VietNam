# -*- coding: utf-8 -*-
"""Rà bốn nhánh: dữ liệu có ĐÚNG chuẩn NP-Like không.

quyết định của đề tài

BA QUY TẮC phải soi, theo quyết định của đề tài:
  1. KHÔNG kim loại.
  2. KHÔNG chất độc hại.
  3. Đúng kiểu "giống sản phẩm tự nhiên".

⚠ Bộ này soi CẤU TRÚC THẬT (SMILES), không tin cột `np_like_filter_pass`. Lý do:
ở nhánh σ cột đó bằng True cho TẤT CẢ 5.823 dòng, kể cả dòng thuần chất lỏng ion
— tức nó không lọc gì.

Chạy:
    python src/training_v2/kiem_np_like.py            # cả bốn nhánh
    python src/training_v2/kiem_np_like.py co2 te     # chọn nhánh
"""
from __future__ import annotations

import io
import re
import sys
from collections import Counter
from pathlib import Path

# Bọc stdout cho chữ Việt. ⚠ Phải AN TOÀN khi mô đun khác đã bọc rồi: bản cũ
# `io.TextIOWrapper(sys.stdout.buffer, ...)` làm bản bọc trước bị thu gom rác và
# ĐÓNG buffer, nên mọi lệnh print sau đó nổ "I/O operation on closed file".
# Đã cắn ba lần. Mở lại thẳng từ mô tả tệp 1 thì bọc bao nhiêu lần cũng được.
if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
    import os as _os
    sys.stdout = io.TextIOWrapper(_os.fdopen(_os.dup(1), "wb"),
                                  encoding="utf-8", errors="replace",
                                  line_buffering=True)

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

# --- 1. KIM LOẠI: ký hiệu nguyên tố trong SMILES, dạng [Xx...] ---
KIM_LOAI = [
    "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba",
    "Al", "Ga", "In", "Tl", "Sn", "Pb", "Bi", "Sb",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "La", "Ce", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Er", "Yb", "Lu",
    "Th", "U",
]
# Bắt trong ngoặc vuông của SMILES: [Zn+2], [Fe++], [Na+]…
RE_KIM = re.compile(r"\[(?:\d+)?(" + "|".join(sorted(KIM_LOAI, key=len, reverse=True))
                    + r")(?![a-z])[^\]]*\]")

# --- 2. CHẤT ĐỘC HẠI: theo TÊN, vì độc tính không đọc được từ công thức ---
DOC_HAI = {
    # ⚠⚠ KHOP THEO BIEN, khong khop chuoi con. Vong ra dau tien khop chuoi con
    # cho 21 + 83 + 1 dong DUONG TINH GIA:
    #   "benzene-1,2-diol" la CATECHOL — hop chat tu nhien, HBD chinh hieu cua NADES
    #   "benzene-1,2,3-triol" la PYROGALLOL — cung tu nhien
    #   "nicotinohydrazide" chua chuoi "azide" nhung khong he la azua
    # Nen moi luat duoi day deu la BIEU THUC CO RANH GIOI TU.
    r"\bcyanide\b": "xyanua",
    r"\barsen": "arsenic",
    r"\bthallium\b": "tali",
    r"\bcadmium\b": "cadimi",
    r"\bmercury\b": "thuỷ ngân",
    r"\bdichromate\b|\bchromate\b": "cromat",
    r"\bperchlorate\b": "perclorat, dễ nổ",
    r"(?<!hydr)(?<!sulfon)\bazide\b": "azua, dễ nổ",
    r"\bpicrate\b": "picrat, dễ nổ",
    r"\bphosgene\b": "phosgen",
    # benzen NGUYÊN CHẤT: không dính dấu nối hay chữ số (benzene-1,2-diol là
    # catechol, chất tự nhiên) và không là hậu tố (…sulfonate, …diol).
    r"(?<![a-z\-])benzene(?![\-,0-9a-z])": "benzen nguyên chất, gây ung thư",
    r"\bformaldehyde\b": "formaldehyd, gây ung thư",
    r"\bhydrazine\b": "hydrazin",
    r"\bcarbon tetrachloride\b": "carbon tetraclorua",
    r"\bchloroform\b": "cloroform",
    r"\bdioxane\b": "dioxan",
    r"\bnitrosamine\b": "nitrosamin",
    r"\bacrylamide\b": "acrylamid",
    # ⚠⚠ AMIN THƠM GÂY UNG THƯ BÀNG QUANG. Bảng cũ KHÔNG có nhóm này, nên bài
    # `10.1016/j.ces.2025.121904` (DES isoquinolin / 1-naphthylamin) lẽ ra đã
    # lọt vào nhánh CO₂. 1-naphthylamin và 2-naphthylamin (2-naphthalenamin),
    # benzidin, 4-aminobiphenyl, o-toluidin đều thuộc nhóm 1 hoặc 2A của IARC.
    # ⚠ Mẫu phải KHỚP ĐUÔI TÊN, không khớp chuỗi con: `-amine` chung sẽ bắt oan
    # ethanolamin, phenylalanin và cả loạt HBD tự nhiên.
    r"naphth(?:yl|alen)amine": "amin thơm gây ung thư",
    r"\bbenzidine\b": "amin thơm gây ung thư",
    r"\baminobiphenyl\b": "amin thơm gây ung thư",
    r"\bo-?toluidine\b": "amin thơm gây ung thư",
}
RE_DOC = {re.compile(k): v for k, v in DOC_HAI.items()}


# --- 3. KHÔNG giống sản phẩm tự nhiên: cation/anion tổng hợp ---
TONG_HOP = {
    # ⚠⚠ KHONG dung "imidazol": no bat CA `imidazole` TRUNG TINH — vong
    # imidazol cua histidin, HBD tu nhien that su cua NADES. Luat cu da go
    # OAN nhieu dong Te va se go oan 122 dong η + 52 dong σ. Chi cation
    # moi la chat tong hop, va cation luon co duoi -ium.
    "imidazolium": "cation imidazolium",
    "imidazol-3-ium": "cation imidazolium",
    "imidazol-1-ium": "cation imidazolium",
    "pyridinium": "cation pyridinium",
    "pyrrolidin": "cation pyrrolidinium",
    "phosphonium": "cation phosphonium",
    "sulfonium": "cation sulfonium",
    "piperidinium": "cation piperidinium",
    "bis(trifluoromethyl": "anion flo hoá",
    "bis((trifluoromethyl": "anion flo hoá",
    "trifluoromethanesulfon": "anion flo hoá",
    "tetrafluoroborate": "anion flo hoá",
    "hexafluorophosphate": "anion flo hoá",
    "bis(fluorosulfonyl": "anion flo hoá",
    "dicyanamide": "anion tổng hợp",
    "tricyanomethanide": "anion tổng hợp",
    # 28/09/2026: cùng họ dicyanamid/tricyanomethanid — anion tổng hợp kiểu IL (bài aic.18319)
    "dicyanomethanide": "anion tổng hợp",
    "malononitrile anion": "anion tổng hợp",
}
# --- 3c. CATION TONG HOP, soi CAU TRUC chu khong soi TEN ---
# ⚠⚠ Bang `TONG_HOP` o tren khop theo TEN, va ten thi khong dang tin:
#   * (truoc v156) nhanh CO₂ khong co cot ten that — `component*_canonical` bi dien bang SMILES;
#     tu v156 da co ten, nhung van soi CAU TRUC vi ten khong dang tin;
#   * nhieu nguon ghi viet tat: `[C2Mim]Cl`, `[C4Py]Cl`, `[C2OHmim]Cl`;
#   * IUPAC viet `phosphanium` chu khong phai `phosphonium`.
# Do do phep soi TEN de lot 142 dong CO₂ va 51 dong Tₑ. Soi CAU TRUC thi bat het.
#
# ⚠ KHONG dua amoni bac bon vao day: cholin clorua va betain deu la amoni bac
# bon, va chung la DES chinh hieu cua du an.
SMARTS_TONG_HOP = {
    "cation imidazolium": "c1c[n+]cn1",
    "cation pyridinium": "c1cc[n+]cc1",
    "cation phosphonium": "[P+]",
    "cation sulfonium": "[S+;!$([S+]~[O-])]",
    # 24/09/2026 - da chot: pyrrolidinium kieu IL ([C4mpyr]Cl) "khong thuoc he NADES,
    #   khong co nguon goc tu nhien". Mau HEP: N+ vong nam mang HAI nhanh alkyl ngoai vong
    #   va bon CH2 vong KHONG the - nen KHONG bat stachydrin (prolin betain, tu nhien, co
    #   COO- tren vong), prolin, nicotin, hygrin. Do 24/09: Te 19 dong, CO2 0.
    "cation pyrrolidinium": "[N+;X4;R1]1([CX4;!R])([CX4;!R])[CH2][CH2][CH2][CH2]1",
}
_PAT_TONG_HOP = None


def cation_tong_hop(smiles: str):
    """Ten cation tong hop tim thay trong CAU TRUC, hoac None."""
    global _PAT_TONG_HOP
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if _PAT_TONG_HOP is None:
        _PAT_TONG_HOP = [(t, Chem.MolFromSmarts(s))
                         for t, s in SMARTS_TONG_HOP.items()]
    s = str(smiles).strip()
    if not s or s in ("nan", "None"):
        return None
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    for ten, pat in _PAT_TONG_HOP:
        if pat is not None and m.HasSubstructMatch(pat):
            return ten
    return None


# --- 3d. CHAT LONG ION (IL): cation tong hop HOAC anion tong hop, soi CAU TRUC ---
# 24/09/2026. Dinh nghia DUY NHAT cua "dong IL" cho ca du an: thi nghiem
# `thi_nghiem_il_co_giup_nades_2409.py`, co che "IL lam du lieu huan luyen PHU" cua
# nhanh η/σ (`engine._tao_phep_chia`), va bao cao. Choline, betain, amoni bac bon
# don gian (TBAB, TEACl) KHONG phai IL — la HBA kinh dien cua DES.
ANION_TONG_HOP = {
    "anion NTf2/triflat": "C(F)(F)(F)S(=O)(=O)",
    "anion BF4": "[B-](F)(F)(F)F",
    "anion PF6": "[P-](F)(F)(F)(F)(F)F",
    "anion FSI": "FS(=O)(=O)[N-]",
    "anion dicyanamid": "N#C[N-]C#N",
    "anion tricyanomethanid": "N#C[C-](C#N)C#N",
    # 28/09/2026 (tác giả): dicyanomethanid CH(CN)2- — mẫu tricyanomethanid KHÔNG bắt (đòi 3 nhóm CN); đo trước khi thêm: 0 chất ở 4 nhánh
    "anion dicyanomethanid": "N#C[CH-]C#N",
    "cation piperidinium": "[N+;X4;R1]1([CX4;!R])([CX4;!R])[CH2][CH2][CH2][CH2][CH2]1",
}
_PAT_ANION = None
_NHO_IL = {}


def la_chat_long_ion(smiles: str):
    """Nhan loai IL (cation hay anion tong hop) tim thay trong CAU TRUC, hoac None."""
    global _PAT_ANION
    s = str(smiles).strip()
    if s in _NHO_IL:
        return _NHO_IL[s]
    kq = None
    if s and s not in ("nan", "None"):
        kq = cation_tong_hop(s)
        if kq is None:
            from rdkit import Chem
            if _PAT_ANION is None:
                _PAT_ANION = [(t, Chem.MolFromSmarts(p)) for t, p in ANION_TONG_HOP.items()]
            m = Chem.MolFromSmiles(s)
            if m is not None:
                for t, p in _PAT_ANION:
                    if m.HasSubstructMatch(p):
                        kq = t
                        break
    _NHO_IL[s] = kq
    return kq


# ⭐ 25/09/2026 — IL THEO NGUỒN, bổ sung cho IL theo cấu trúc.
#   CSDL ILThermo (NIST) CHỈ chứa chất lỏng ion (tinh khiết hoặc pha loãng). Soát η/σ thấy 254 dòng MỖI nhánh là IL
#   tinh khiết mà phép soi cấu trúc KHÔNG bắt (choline–amino acid, morpholinium, alkylammonium formate/nitrate, borat,
#   trifluoroacetat…) nên đang lọt vào TẬP KIỂM TRA NADES. Mọi dòng nguồn này là dữ liệu học PHỤ.
#   Cấu trúc vẫn là định nghĩa CHÍNH (dòng IL từ bài báo thường vẫn bị bắt như cũ); nguồn chỉ BỔ SUNG.
NGUON_IL = ("CSDL:ILThermo",
            # 25/09/2026: Moss 2026 J. Ionic Liquids (σ, 80 dòng) nhập với quyết định "IL, dữ liệu phụ" (nhật ký dự án
            #   mục 15.2) nhưng mặt nạ cấu trúc chỉ bắt 40 dòng [C4mim]Cl; 40 dòng betaine·HCl : nước 0,5–7 % mol (dung dịch
            #   muối loãng, không phải DES) lọt tập kiểm tra NADES -> cả bài theo NGUỒN là học phụ.
            "10.1016/j.jil.2026.100191",
            # 27/09/2026 (soát η, N1): Jin 2026 iecr.6c01414 — muối triazolium proton hoá
            #   [1,2,3-TrizH2][NO3]2 / [TrizH2][CF3SO3]2 : EG. SMARTS chỉ bắt 11 dòng triflat, 30 dòng nitrat lọt tập kiểm tra
            #   NADES dù bài tự gọi các muối này là IL -> cả bài theo NGUỒN là học phụ.
            "10.1021/acs.iecr.6c01414")


def la_nguon_il(doi_chuan) -> bool:
    """True nếu dòng đến từ một CSDL chỉ chứa chất lỏng ion (theo `doi_chuan`)."""
    return str(doi_chuan).startswith(NGUON_IL)


# --- 2b. AMIN GAY MAN CAM: soi CAU TRUC bang khoa InChIKey14 ---
# da chot 13/09/2026. Ranh gioi cua luat "chat doc hai":
#   LOAI chat mang GHS H334 (gay hen qua duong ho hap) hoac H317 (gay man cam da).
#   GIU  chat chi an mon (H314) hoac chi co hai cap tinh (H302 H312 H332).
# Ranh gioi nay loai EDA, DETA, TETA va azua; GIU monoetanolamin (MEA), cholin,
# betain. MEA an mon va co hai nhung KHONG gay man cam ho hap, va DES goc
# etanolamin la mot lop DES chinh thong, dang chiem 472 dong tren bon nhanh.
#
# ⚠⚠ KHOP THEO KHOA CHAT CHINH XAC, tuyet doi KHONG khop chuoi con va KHONG
# khop SMARTS. An le da can nhieu lan: mau `NCCN` bat ca polyamin TU NHIEN
# (putrescin, cadaverin, spermidin, spermin) von la san pham tu nhien that su;
# con khop TEN thi mu voi viet tat `EDA` lan ten IUPAC `ethane-1,2-diamine`.
CHAT_BI_LOAI_SMILES = {
    # Amin gay man cam ho hap, chot lenh 1
    "NCCN": ("ethylenediamine (EDA)", "H314 H317 H334"),
    "NCCNCCN": ("diethylenetriamine (DETA)", "H314 H317 H334"),
    "NCCNCCNCCN": ("triethylenetetramine (TETA)", "H314 H317 H334"),
    "NCCNCCNCCNCCN": ("tetraethylenepentamine (TEPA)", "H314 H317 H334"),
    # ⚠⚠ THEM 17/09/2026. PEHA la dong dang NGAY SAU TEPA va mang cung bo GHS,
    # nhung danh sach nay khai TUNG CHAT nen no LOT: do that thi EDA, DETA,
    # TETA, TEPA deu bi chan con PEHA thi khong. Lo ra khi dien ten chuan cho
    # 107 dong eta — dat ten xong moi nhin ra chat. Cung lop loi DABCO va DBU:
    # danh sach dung tay khong bao gio du.
    "NCCNCCNCCNCCNCCN": ("pentaethylenehexamine (PEHA)", "H314 H317 H334"),
    # 18/09/2026: khai luon dong dang KE TIEP de danh sach khong thung o dung
    # cho da thung mot lan (PEHA lot vi chi khai toi TEPA). Do 17/09: 0 dong.
    "NCCNCCNCCNCCNCCNCCN": ("hexaethyleneheptamine (HEHA)", "H314 H317 H334"),
    # Chot lenh 2 cung ngay: xep ca nam chat duoi day la doc, loai het.
    "C1CNCCN1": ("piperazine", "H314 H317 H334"),
    "CC(N)CN": ("1,2-propanediamine", "H314 H317"),
    # ⚠⚠ THEM 20/09/2026, da chot cam. Danh sach da khai DONG PHAN 1,2 tu truoc
    # ma bo sot dong phan 1,3 — dung lop loi "khai tung chat thi thung o dong
    # dang / dong phan ke tiep". Luc phat hien, nhanh eta DANG CO 36 dong
    # 1,3-propanediamine voi 1,4-butanediol (10.1007/s13738-021-02371-0), va no
    # cung chan bai 10.1021/acs.jced.5c00036. Da go 36 dong bang
    # go_visc_13_propanediamine.py.
    "NCCCN": ("1,3-propanediamine", "H314 H317"),
    "CNCCCN": ("3-(methylamino)propylamine (MAPA)", "H314 H317"),
    "O=S1(=O)CCCC1": ("sulfolane", "dung moi tong hop, doc"),
    # ⚠ MPA 3-amino-1-propanol: TRUOC day nam trong tu kiem voi nhan "PHAI GIU".
    # dao lenh 13/09 — loai, va soi ca du lieu cu. Da go 11 dong khoi η.
    "NCCCO": ("3-amino-1-propanol (MPA)", "xep la doc, 13/09/2026"),
    # ⚠ AEEA 2-(2-aminoethylamino)ethanol, CAS 111-41-1. Mang H317 gay man cam
    # da. da chot loai 13/09/2026. Hau qua: 121 dong cua
    # 10.1016/j.molliq.2025.127463 (he ChCl:AEEA) khong duoc nhap.
    "NCCNCCO": ("2-(2-aminoethylamino)ethanol (AEEA)", "H302 H314 H317"),
    # ⚠⚠ Chot lenh 14/09/2026. Hai amin VONG TONG HOP nay da LOT QUA TRON BO chot
    # chan tu dong: khong nam trong danh sach, khong kim loai, khong phai cation
    # tong hop (chung TRUNG TINH, khong mang dien). Chung chi lo ra khi doc bai.
    # xep la chat doc, loai.
    #
    # ⟶ BAI HOC: danh sach nay dung TAY nen khong bao gio day du. Gap chat LA ma
    #   ba phep soi deu im thi van phai MO BAI ra doc, dung tin "qua het la sach".
    #   Hai chat duoi day da suyt dua 189 + N dong vao nhanh CO2.
    "C1CN2CCN1CC2": ("triethylenediamine / DABCO", "xep la doc, 14/09/2026"),
    "C1CCC2=NCCCN2CC1": ("DBU 1,8-diazabicyclo[5.4.0]undec-7-ene",
                         "xep la doc, 14/09/2026"),
    # ⚠⚠ Chot lenh 15/09/2026. DBN la DONG DANG VONG NAM cua DBU — cung ho amidin
    # bicyclic sieu baz, cung ho tinh doc..
    #
    # ⭐ CHI CAN khai dang TRUNG TINH: khoa InChIKey14 GOP ca dang da proton hoa,
    #   do lai ngay 15/09 — `C1CC2=NCCCN2C1`, `N12C(CCC1)=[NH+]CCC2`,
    #   `[NH+]1=C2N(CCC1)CCC2` va `N12CCC[NH+]=C1CCC2` deu cho SGUVLZREKBPKCE.
    #   Nho vay mot dong khai bat tron moi cach viet cua cation [DBNH]+.
    #
    # ⚠ Hau qua tren du lieu CU: nhanh η co 75 dong [DBNH]+ ghep etylen glycol
    #   (nguon `fpe2024_visc_114108`) — da go ngay trong ngay, xem muc 2q cua
    #   ghi chú trạng thái dự án. Dung lai bai hoc: them chat vao danh sach cam KHONG
    #   tu don du lieu cu, phai quet lai CA BON nhanh.
    "C1CC2=NCCCN2C1": ("DBN 1,5-diazabicyclo[4.3.0]non-5-ene",
                       "xep la doc, 15/09/2026"),
    # ⚠ 17/09/2026: HYDROQUINONE mang H317 (ECHA: H302 H317 H318 H341 H351
    # H400). KHONG phai amin, nhung nguong da chot 13/09 la GHS H334/H317 bat
    # ke ho chat — AEEA cung bi loai chi vi H317. Lo ra khi doc bai curcumin
    # (10.1016/j.ijpharm.2012.09.045, he CUR–HQ). Do 17/09: nhanh Te co 3 dong
    # (fluid.2017.05.009 · trac.2021.116187 · c9cc04846d), ba nhanh kia 0.
    "Oc1ccc(O)cc1": ("hydroquinone", "H317 H341 H351"),
    # ⚠⚠ 18/09/2026 tối, lenh quyết định của đề tài: BAY chat huong lieu /
    # terpen mang phan loai HAI HOA CLP Skin Sens. 1/1B (H317). Lo ra khi soi lai
    # foods-14-02371 (hES eugenol/geraniol/cinnamyl/linalool + acid oleic) — ca
    # bon la chat gay man cam, chua ai khai. Do 18/09 tren CO2 v73 · Te v53 ·
    # η v121 · σ v37: 145 dong (co2 67 carvone · te 10 · visc 64 · cond 4).
    # Da go bang `go_chat_man_cam_h317_mot_nhanh.py`, moi nhanh mot lenh co vet.
    # THYMOL (H314), l-MENTHOL, BENZYL ALCOHOL (H302), CINNAMIC ACID: GIU.
    # geraniol va nerol la dong phan E/Z, cung InChIKey14 -> mot dong khai du.
    # 09/11/2026 doi chieu ECHA CHEM (Phu luc VI): chi carvone, limonene, linalool (ATP10),
    #   geraniol (ATP15) co H317 HAI HOA. Eugenol, cinnamyl alcohol, citronellol CHUA co muc
    #   Phu luc VI, H317 chi do doanh nghiep tu khai. tác giả 09/11 chot GIU LOAI ca bay chat
    #   theo luat thu ba (danh sach chat doc cua de tai), chi sua ma H ghi kem.
    "COc1cc(CC=C)ccc1O": ("eugenol", "H317 H319 thong bao ECHA C&L, chua co muc Phu luc VI"),
    "C=CC(C)(O)CCC=C(C)C": ("linalool", "H317 hai hoa ATP10"),
    "CC(C)=CCC/C(C)=C/CO": ("geraniol (va nerol, cung khoa)", "H317 hai hoa ATP15"),
    "OC/C=C/c1ccccc1": ("cinnamyl alcohol", "H302 H317 H411 thong bao ECHA C&L, chua co muc Phu luc VI"),
    "CC(CCO)CCC=C(C)C": ("citronellol", "H315 H317 H319 thong bao ECHA C&L, chua co muc Phu luc VI"),
    "CC1=CCC(CC1=O)C(C)=C": ("carvone", "H317"),
    "CC1=CCC(CC1)C(C)=C": ("limonene", "H315 H317 H410"),
    # 18/09/2026 toi, vong kiem toan agent thu hai — bon chat H317 HAI HOA CLP nua:
    #   aniline (CO2 1 dong, con Carc. 2 H351; 09/11 sua: truoc ghi H350, ECHA khong co), 4-methoxyphenol/mequinol (Te 6 dong, cung lop
    #   hydroquinone), ammonium persulfate (σ 6 dong, H334 + H317), catechol/benzene-
    #   1,2-diol (σ 16 dong; 09/11/2026 ECHA CHEM: muc Phu luc VI ATP13 la Carc. 1B H350 + Muta. 2 H341,
    #   KHONG co Skin Sens./H317, truoc ghi nham "ATP 15 them Skin Sens 1"; van loai theo luat thu ba — ghi chu
    #   "catechol tu nhien" o phep soi TEN ben tren chi noi ve duong tinh gia cua
    #   regex 'benzene', khong phai quyet dinh giu). Da go, moi nhanh mot lenh co vet.
    "Nc1ccccc1": ("aniline", "H301 H317 H341 H351 hai hoa"),
    "COc1ccc(O)cc1": ("4-methoxyphenol (mequinol)", "H302 H317 H319 hai hoa"),
    "[O-]S(=O)(=O)OOS(=O)(=O)[O-].[NH4+].[NH4+]": ("ammonium persulfate", "H272 H317 H334"),
    "Oc1ccccc1O": ("catechol (benzene-1,2-diol)", "H301 H311 H341 H350 hai hoa"),
    # 18/09/2026 toi, agent η: acid maleic — CLP hai hoa (607-095-00-3) Skin Sens. 1
    # H317 + H302 H315 H319 H335 (09/11 ECHA CHEM; truoc ghi nham H318). η co 20 dong ChCl:maleic `jct.2021.106713` -> da go.
    # (acid fumaric, dong phan trans, KHONG H317 -> giu.)
    "OC(=O)/C=C\\C(=O)O": ("maleic acid", "H302 H315 H317 H319 hai hoa"),
    # 22/09/2026 - DA CHOT "TBHQ va BHA go luon", sau khi mo SI `Family_HBA_HBD`.
    #   Ca hai la DONG DANG KE TIEP cua chat DA CAM, dung lop lo thung ma
    #   một bài học trước đó canh bao:
    #     TBHQ = hydroquinon gan tert-butyl            (hydroquinon da cam, H317)
    #     BHA  = mequinol 4-metoxyphenol gan tert-butyl (mequinol da cam, H317)
    #   Ca hai la chat CHONG OXY HOA phenol, cung ho voi nhom Skin Sens. 1/1B tác giả
    #   da chot 18/09. Khong nhanh nao dang co dong mang hai chat nay.
    "CC(C)(C)c1cc(O)ccc1O": ("tert-butylhydroquinone (TBHQ)",
                             "H317 - da chot 22/09/2026"),
    # BHA thuong mai la HON HOP hai dong phan vi tri. Cam mot dong phan thi dong
    #   phan kia lot - một bài học trước đó. Khai CA HAI.
    "COc1ccc(O)c(C(C)(C)C)c1": ("3-tert-butyl-4-hydroxyanisole (BHA)",
                                "H317 - da chot 22/09/2026"),
    "COc1c(C(C)(C)C)cc(O)cc1": ("2-tert-butyl-4-hydroxyanisole (BHA)",
                                "H317 - da chot 22/09/2026"),
    # 23/09/2026 - DA CHOT "DDU, IDU, resorcinol: cam luon".
    #   RESORCINOL la dong phan 1,3 cua benzenediol. Hai dong phan kia DA CAM tu
    #   truoc vi H317: catechol (1,2) va hydroquinone (1,4). Khoa InChIKey14 phan
    #   biet duoc ba dong phan nay (GHMLBKRAJCXXBS / YCIMNLLNPGFGHC / QIGBRXMKCJKVMJ),
    #   nen cam mot cai KHONG tu keo theo hai cai kia - phai khai rieng.
    "Oc1cccc(O)c1": ("resorcinol (benzene-1,3-diol)",
                     "ho benzenediol, da chot 23/09/2026"),
    #   DDU va IDU la chat bao quan GIAI PHONG FORMALDEHYD, gap trong SI cua
    #   `10.1016/j.cej.2025.165030` (DES EmimCl + DDU/IDU, ~64 dong eta). Cong thuc
    #   va khoi luong mol da doi chieu: C11H16N8O8 388,29 va C8H14N4O7 278,22.
    # 23/09/2026 - SMILES IDU BAN DAU CUA TOI SAI CAU TRUC du DUNG cong thuc va
    #   DUNG khoi luong mol: toi dat nhom hydroxymethyl len nitơ IMIDE, trong khi ten
    #   IUPAC `3-(hydroxymethyl)-2,5-dioxoimidazolidin-4-yl` dat no len nitơ AMIDE.
    #   Ca hai deu la C11H16N8O8, M = 388,30 - nen phep cham cong thuc + M MU voi loi
    #   nay. Cung lop một bài học trước đó.
    #   OPSIN doc tu HAI cach goi ten IUPAC khac nhau deu ra ZCTXEAQXZGPWFG, trung
    #   voi cau truc nhanh dang luu. Lo ra nho `soi_hang_xom_cau_truc_chat_cam.py`:
    #   64 dong `imidurea` van con trong nhanh sau khi da "cam" IDU.
    "OCN1C(=O)NC(=O)C1NC(=O)NCNC(=O)NC1C(=O)NC(=O)N1CO":
        ("imidazolidinyl urea (IDU, imidurea)", "da chot 23/09/2026"),
    "OCN1C(=O)N(CO)C(N(CO)C(=O)NCO)C1=O":
        ("diazolidinyl urea (DDU)", "da chot 23/09/2026"),
    # 23/09/2026 - DA CHOT cam them BON chat, ca bon deu do bo soi NGUOC HANG XOM
    #   CAU TRUC tim ra (`soi_hang_xom_cau_truc_chat_cam.py`), khong phai tinh co.
    #   MOI SMILES da doi chieu OPSIN tu ten IUPAC - bai hoc IDU 23/09: cong thuc
    #   va khoi luong mol KHONG chung minh duoc cau truc.
    "Oc1cccc(O)c1O": ("pyrogallol (benzene-1,2,3-triol)",
                      "chua tron catechol, da chot 23/09/2026"),
    "COc1ccc(C(C)=O)c(O)c1": ("paeonol",
                              "chua tron resorcinol, da chot 23/09/2026"),
    # Hai chat duoi la DONG PHAN cua 3-amino-1-propanol ma cam 13/09/2026.
    "CNCCO": ("2-(methylamino)ethanol",
              "dong phan cua 3-amino-1-propanol, da chot 23/09/2026"),
    "CC(O)CN": ("1-amino-2-propanol",
                "dong phan cua 3-amino-1-propanol, da chot 23/09/2026"),
    # 23/09/2026 - DOT BA. da chot LUAT moi thay cho viec xet tung chat:
    #   hang xom cau truc CHI la chi bao; cam khi nhom GAY MAN CAM con TU DO,
    #   giu khi nhom ay da bi KHOA (N acyl hoa, catechol da dong acetal/ether,
    #   amin bac ba hay da quaternin). Bon chat duoi la nhung chat CON TU DO.
    "OCC[NH2+]c1ccccc1": ("N-(2-hydroxyethyl)benzenaminium",
                          "amin THOM bac hai con TU DO, da chot 23/09/2026"),
    "Nc1ccc(S(=O)(=O)Nc2nccs2)cc1":
        ("sulfathiazol (4-amino-N-(1,3-thiazol-2-yl)benzenesulfonamide)",
         "amin THOM bac mot con TU DO, da chot 23/09/2026"),
    "O=C(O)c1cc(O)c(O)c(O)c1": ("acid gallic",
                                "chua tron PYROGALLOL, da chot 23/09/2026"),
    "O=C(O)/C=C/c1ccc(O)c(O)c1": ("acid caffeic",
                                  "catechol con TU DO, da chot 23/09/2026"),
    # 25/09/2026 - cung luat tren. Lo ra khi soat CO2 truoc luoi: 18 dong CO2 + 1 dong η
    #   (Xin 2022 `acssuschemeng.2c05090`, he 4-oxoisophorone : BITC) chua ai xet.
    #   Nhom isothiocyanat -N=C=S la electrophin bat protein — lop gay man cam da dien hinh.
    "S=C=NCc1ccccc1": ("benzyl isothiocyanate (BITC)",
                       "nhom isothiocyanat -N=C=S con TU DO, da chot 25/09/2026"),
    # 23/09/2026 - tai bai `2-n-octyl-4-isothiazolin-3-one + 1-decanol`. OIT chinh
    #   la OCTHILINONE (CAS 26530-20-1), co muc Annex VI CLP HAI HOA voi **H317**
    #   (Skin Sens. 1A) kem H330/H311/H301/H318/H400/H410. Dung nguong
    #   một bài học trước đó. SMILES da doi chieu OPSIN tu ten IUPAC
    #   `2-octyl-1,2-thiazol-3-one` -> JPMIIZHYYWMHDT, KHOP.
    "CCCCCCCCN1SC=CC1=O": ("2-n-octyl-4-isothiazolin-3-one (octhilinone, OIT)",
                           "H317 hai hoa Annex VI, tai bai 23/09/2026"),
    # 23/09/2026 - da chot: *"8-hydroxyquinolin la chat doc"*. Muc Annex VI CLP cua
    #   oxin (CAS 148-24-3) theo ECHA CHEM 09/11/2026 (ATP10) la Repr. 1B H360D, Acute Tox. 3 H301,
    #   Eye Dam. 1 H318, Skin Sens. 1 H317, Aquatic H400/H410 (truoc ghi nham Muta. 2 + Carc. 2) —
    #   co H317 hai hoa nen vao ca luat thu hai, giu cam. SMILES da doi chieu OPSIN tu ten
    #   IUPAC `quinolin-8-ol` -> MCJGNVYPOGVAJF, KHOP.
    "Oc1cccc2cccnc12": ("8-hydroxyquinolin (oxin)",
                        "da chot 23/09/2026, H301 H317 H318 H360D hai hoa"),
    # 25/09/2026 - da chot: axit/amide/ruou HALOGEN HOA MACH NO "la chat doc, dua vo bang cam" (soat η/σ theo khuon
    #   CO2). SMILES doi chieu OPSIN tu ten IUPAC, InChIKey KHOP. Hai cation cholin halogen hoa cua Te (chlormequat,
    #   fluorocholin) cung lop halogen gan C no -> cam luon cho nhat quan. KHONG dung toi anion IL chua CF3 (NTf2, OTf,
    #   TFA-) — chung chi nam trong du lieu hoc phu IL.
    "O=C(O)C(Cl)(Cl)Cl": ("acid trichloroacetic (TCA)", "halogen hoa mach no, da chot 25/09/2026"),
    "O=C(O)CCl": ("acid chloroacetic (MCA)", "halogen hoa mach no, da chot 25/09/2026"),
    "NC(=O)C(F)(F)F": ("2,2,2-trifluoroacetamide", "halogen hoa mach no, da chot 25/09/2026"),
    "OC(C(F)(F)F)C(F)(F)F": ("1,1,1,3,3,3-hexafluoropropan-2-ol (HFIP)", "halogen hoa mach no, da chot 25/09/2026"),
    "C[N+](C)(C)CCCl": ("chlormequat (2-chloroethyltrimethylammonium)", "halogen hoa mach no, cung lop, 25/09/2026"),
    "C[N+](C)(C)CCF": ("fluorocholine (2-fluoroethyltrimethylammonium)", "halogen hoa mach no, cung lop, 25/09/2026"),
    # 27/09/2026 - da chot (soat CO2 khuon 8 truc): AMIN THOM BAC MOT CON TU DO, cung ly do da cam sulfathiazol 23/09.
    "Nc1ccncc1": ("4-aminopyridine (dalfampridine)", "amin thom bac mot tu do, da chot 27/09/2026"),
    "Nc1cc[nH]n1": ("3-aminopyrazole", "amin thom bac mot tu do, da chot 27/09/2026"),
    # 27/09/2026 - quet GHS PubChem (nguon "Regulation (EC) No 1272/2008" = CLP Annex VI HAI HOA): H317 hai hoa, dung nguong
    #   da chot. Soat 732/732 chat huan luyen, chi 2 chat nay bang cam chua bat.
    "COC(=O)c1ccccc1O": ("methyl salicylate", "H317 hai hoa CLP Annex VI (PubChem CID 4133), 27/09/2026"),
    "OCc1ccccc1": ("benzyl alcohol", "H317 hai hoa CLP Annex VI (PubChem CID 244), 27/09/2026"),
    # 27/09/2026 - quet GHS kho VietHerb v3: 7 chat H317 hai hoa (CLP Annex VI qua PubChem), KHONG co trong du lieu huan luyen.
    "CN=C=S": ("methyl isothiocyanate", "H317 hai hoa CLP Annex VI (PubChem CID 11167), 27/09/2026"),
    "O=CC(=O)O": ("glyoxylic acid", "H317 hai hoa CLP Annex VI (PubChem CID 760), 27/09/2026"),
    "CSSC": ("dimethyl disulfide", "H317 hai hoa CLP Annex VI (PubChem CID 12232), 27/09/2026"),
    "O=C/C=C/c1ccccc1": ("cinnamaldehyde", "H317 hai hoa CLP Annex VI (PubChem CID 637511), 27/09/2026"),
    "CC1=CC=C(C(C)C)CC1": ("alpha-terpinene", "H317 hai hoa CLP Annex VI (PubChem CID 7462), 27/09/2026"),
    "CC(C)=CCC/C(C)=C/C=O": ("citral (geranial)", "H317 hai hoa CLP Annex VI (PubChem CID 638011), 27/09/2026"),
    "C/C=C/c1ccc(O)c(OC)c1": ("isoeugenol", "H317 hai hoa CLP Annex VI (PubChem CID 853433), 27/09/2026"),
}
# Ten cu, giu de khong gay cho cho nao con goi
AMIN_MAN_CAM_SMILES = CHAT_BI_LOAI_SMILES
_KHOA_MAN_CAM = None


def _khoa14(smiles: str):
    """InChIKey 14 ky tu, hoac None neu doc khong ra phan tu."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    t = str(smiles).strip()
    if not t or t in ("nan", "None"):
        return None
    m = Chem.MolFromSmiles(t)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def amin_man_cam(smiles: str):
    """Ten amin gay man cam neu CAU TRUC khop dung chat, hoac None.

    Soi TUNG MANH cua SMILES da thanh phan, vi nguon thuong ghi ca muoi va ca he:
    `NCCN.Cl` hay `OCC[N+](C)(C)C.[Cl-] . NCCN`.
    """
    global _KHOA_MAN_CAM
    if _KHOA_MAN_CAM is None:
        _KHOA_MAN_CAM = {}
        for smi, (ten, ghs) in CHAT_BI_LOAI_SMILES.items():
            k = _khoa14(smi)
            if k:
                _KHOA_MAN_CAM[k] = (ten, ghs)
    t = str(smiles).strip()
    if not t or t in ("nan", "None"):
        return None
    for manh in t.replace(" . ", ".").split("."):
        manh = manh.strip()
        if not manh:
            continue
        k = _khoa14(manh)
        if k in _KHOA_MAN_CAM:
            return _KHOA_MAN_CAM[k][0]
    return None


# Ten goi chinh thuc tu 13/09/2026. `amin_man_cam` la ten cu, van chay.
chat_bi_loai = amin_man_cam


# Vong thom giau halogen (chat cho lien ket halogen). Khong doc bang bang doc hai,
# nhung TUYET DOI khong phai san pham tu nhien.
RE_HALO = re.compile(
    r"(?:di|tri|tetra|penta|hexa)(?:fluoro|chloro|bromo|iodo)[a-z,0-9\-]*benzene"
    r"|(?:fluoro|iodo|bromo)[a-z,0-9\-]*(?:fluoro|iodo|bromo)[a-z,0-9\-]*benzene")


def _tu_kiem() -> bool:
    """Cho ăn ví dụ XẤU và ví dụ TỐT cho TỪNG luật, in cả hai. Án lệ bắt buộc."""
    ca = [
        ("kim loại", "[Zn+2].[Cl-].[Cl-]", True),
        ("kim loại", "OCC[N+](C)(C)C.[Cl-]", False),      # choline chloride
        ("kim loại", "[NH4+].[Cl-]", False),              # amoni KHÔNG phải kim loại
        ("kim loại", "[Fe+3]", True),
        ("độc hại", "potassium cyanide", True),
        ("độc hại", "citric acid", False),
        ("độc hại", "benzene-1,2-diol", False),          # catechol, TU NHIEN
        ("độc hại", "benzene-1, 2, 3-triol", False),     # pyrogallol, TU NHIEN
        ("độc hại", "nicotinohydrazide", False),         # khong phai azua
        ("độc hại", "benzene", True),                    # benzen nguyen chat
        ("độc hại", "1-butyl-2,3-dimethylimidazolium azide", True),
        # Amin thom gay ung thu: phai BAT, ma khong duoc bat oan amin tu nhien
        ("độc hại", "1-naphthylamine", True),
        ("độc hại", "2-naphthalenamine", True),
        ("độc hại", "benzidine", True),
        ("độc hại", "4-aminobiphenyl", True),
        ("độc hại", "o-toluidine", True),
        ("độc hại", "ethanolamine", False),        # HBD cua rat nhieu DES
        ("độc hại", "diethanolamine", False),
        ("độc hại", "monoethanolamine", False),
        ("độc hại", "phenylalanine", False),       # amino axit tu nhien
        # ⚠ MPA nay ĐÃ BỊ LOẠI (13/09), nhưng loại bằng luật 2b soi CẤU TRÚC.
        # Luật tên ở đây vẫn KHÔNG bắt nó — giữ ca này để nhớ đúng chỗ nào bắt.
        ("độc hại", "3-amino-1-propanol", False),
        ("độc hại", "betaine", False),
        ("độc hại", "thymol", False),
        ("độc hại", "1-decanol", False),
        ("độc hại", "isoquinoline", False),        # khong doc, chi la di vong
        ("halogen", "1,2,3,4-tetrafluoro-5,6-diiodobenzene", True),
        ("halogen", "benzene-1,2-diol", False),
        ("tổng hợp", "1-butyl-3-methylimidazolium", True),
        ("tổng hợp", "3-butyl-1h-imidazol-3-ium", True),
        # Ba ca DUOI DAY la chieu con thieu cua phep tu kiem cu: no chi
        # hoi "co bat duoc cation khong", chua bao gio hoi "co bo qua
        # vong trung tinh khong". Do la vi sao loi song sot.
        ("tổng hợp", "imidazole", False),
        ("tổng hợp", "1h-imidazole", False),
        ("tổng hợp", "benzimidazole", False),
        ("tổng hợp", "choline chloride", False),
        ("tổng hợp", "tetrabutylammonium chloride", False),   # amoni bậc 4 là DES
    ]
    # Soi CAU TRUC: (SMILES, co phai cation tong hop khong, ghi chu)
    ca_ct = [
        ("CCn1cc[n+](C)c1.[Cl-]", True, "[C2Mim]Cl — viết tắt, soi TÊN thì MÙ"),
        ("CCCCn1cc[n+](C)c1.[Br-]", True, "[C4Mim]Br"),
        ("c1ccc(C[P+](c2ccccc2)(c2ccccc2)c2ccccc2)cc1.[Cl-]", True,
         "benzyl(triphenyl)phosphanium — IUPAC viết `phosphanium`"),
        ("CCCC[n+]1ccccc1.[Cl-]", True, "[C4Py]Cl — pyridinium"),
        ("C[N+](C)(C)CCO.[Cl-]", False, "cholin clorua — amoni bậc 4, PHẢI GIỮ"),
        ("C[N+](C)(C)CC(=O)[O-]", False, "betain — amoni bậc 4, PHẢI GIỮ"),
        ("CC[N+](CC)(CC)CC.[Cl-]", False, "tetraetylamoni — PHẢI GIỮ"),
        ("c1c[nH]cn1", False, "imidazole TRUNG TÍNH — PHẢI GIỮ"),
        ("c1ccncc1", False, "pyridin trung tính — PHẢI GIỮ"),
        ("Cc1ccc(C(C)C)c(O)c1", False, "thymol — PHẢI GIỮ"),
        ("OCCO", False, "etylen glycol — PHẢI GIỮ"),
    ]
    # Soi AMIN GAY MAN CAM: (SMILES, co phai amin man cam khong, ghi chu)
    ca_amin = [
        ("NCCN", True, "ethylenediamine — H334, PHẢI LOẠI"),
        ("NCCN.Cl", True, "EDA dạng muối — vẫn phải bắt"),
        ("NCCNCCN", True, "diethylenetriamine — H334, PHẢI LOẠI"),
        ("NCCNCCNCCN", True, "triethylenetetramine — H334, PHẢI LOẠI"),
        ("OCCN", False, "monoetanolamin — chỉ ăn mòn, PHẢI GIỮ"),
        ("OCCNCCO", False, "dietanolamin — PHẢI GIỮ"),
        ("NCCCCN", False, "putrescin — polyamin TỰ NHIÊN, PHẢI GIỮ"),
        ("NCCCCCN", False, "cadaverin — polyamin TỰ NHIÊN, PHẢI GIỮ"),
        ("NCCCNCCCCNCCCN", False, "spermin — polyamin TỰ NHIÊN, PHẢI GIỮ"),
        # ⚠⚠ ĐẢO CHIỀU 20/09/2026. Khẳng định cũ ở đây là "KHÔNG phải EDA, PHẢI GIỮ",
        #   dựng ra để canh chừng việc nới thước thành SMARTS `NCCN`. đã chốt
        #   1,3-propanediamin LÀ chất cấm, nên khẳng định đổi thành PHẢI LOẠI.
        #   ⓘ Việc canh chừng vẫn còn nguyên: chất này bị chặn bằng KHOÁ ĐÚNG CHẤT chứ
        #   không bằng mẫu chuỗi, nên putrescin · cadaverin · spermin · 1,3-propanediol
        #   ngay dưới đây vẫn phải GIỮ, và chúng vẫn giữ. Đó mới là cái tự kiểm canh.
        ("NCCCN", True, "1,3-propanediamin — đã chốt LOẠI 20/09"),
        ("C[N+](C)(C)CCO.[Cl-]", False, "cholin clorua — PHẢI GIỮ"),
        ("C1CNCCN1", True, "piperazin — PHẢI LOẠI"),
        ("CC(N)CN", True, "1,2-propanediamin — PHẢI LOẠI"),
        ("CNCCCN", True, "MAPA — PHẢI LOẠI"),
        ("O=S1(=O)CCCC1", True, "sulfolan — PHẢI LOẠI"),
        ("NCCCO", True, "MPA 3-amino-1-propanol — PHẢI LOẠI từ 13/09"),
        ("NCCNCCO", True, "AEEA — PHẢI LOẠI"),
        ("OCCNCCO", False, "dietanolamin — KHÔNG phải AEEA, PHẢI GIỮ"),
        ("NCCOCCN", False, "2,2-oxybis(ethylamine) — KHÔNG phải AEEA, PHẢI GIỮ"),
        ("NCCNCCNCCNCCN", True, "TEPA — PHẢI LOẠI"),
        ("NCCNCCNCCNCCNCCN", True, "PEHA — PHẢI LOẠI từ 17/09"),
        # ⚠ Hai ca dưới canh chừng việc nới thước thành SMARTS `NCCN`: chúng là
        # polyamin TỰ NHIÊN thật sự, khoảng cách mạch khác hẳn họ etylen.
        ("NCCCCN", False, "putrescin — polyamin TỰ NHIÊN, PHẢI GIỮ"),
        ("NCCCNCCCCNCCCN", False, "spermin — polyamin TỰ NHIÊN, PHẢI GIỮ"),
        ("OCCCO", False, "1,3-propanediol — KHÔNG phải MPA, PHẢI GIỮ"),
        ("NCCO", False, "MEA — PHẢI GIỮ"),
        ("C1CCNCC1", False, "piperidin — KHÔNG phải piperazin, PHẢI GIỮ"),
        ("OCC(O)CO", False, "glycerol — PHẢI GIỮ"),
    ]
    print("TỰ KIỂM THƯỚC ĐO")
    ok = True
    for luat, mau, mong in ca:
        if luat == "kim loại":
            duoc = bool(RE_KIM.search(mau))
        elif luat == "độc hại":
            duoc = any(r.search(mau.lower()) for r in RE_DOC)
        elif luat == "halogen":
            duoc = bool(RE_HALO.search(mau.lower()))
        else:
            duoc = any(k in mau.lower() for k in TONG_HOP)
        ok = ok and duoc == mong
        print("   %-10s %-36s -> %-5s mong %-5s %s"
              % (luat, mau[:36], duoc, mong, "ĐÚNG" if duoc == mong else "✖ SAI"))
    for smi, mong, ghi in ca_ct:
        duoc = cation_tong_hop(smi) is not None
        ok = ok and duoc == mong
        print("   cấu trúc  %-40s -> %-5s mong %-5s %s  %s"
              % (smi[:40], duoc, mong, "ĐÚNG" if duoc == mong else "✖ SAI", ghi))
    for smi, mong, ghi in ca_amin:
        duoc = amin_man_cam(smi) is not None
        ok = ok and duoc == mong
        print("   amin      %-40s -> %-5s mong %-5s %s  %s"
              % (smi[:40], duoc, mong, "ĐÚNG" if duoc == mong else "✖ SAI", ghi))
    print("   %s\n" % ("✅ thước đo dùng được" if ok else "✖ THƯỚC ĐO HỎNG, dừng"))
    return ok


def soi(nhanh: str):
    from src.training_v2 import dac_trung as DT
    from src.training_v2 import cau_hinh as CH
    c = CH.NHANH[nhanh]
    df = DT.nap_du_lieu(nhanh)
    smi = [x for x in c["cot_smiles"] if x and x in df.columns]
    ten = [x for x in ("component1_canonical", "component2_canonical",
                       "component3_canonical", "system_name",
                       "HBA_name", "HBD_name") if x in df.columns]
    gop_smi = df[smi].astype(str).apply(lambda r: " . ".join(r), axis=1) if smi else None
    gop_ten = (df[ten].astype(str).apply(lambda r: " | ".join(r), axis=1).str.lower()
               if ten else None)

    print("=" * 74)
    print("%s — %s, %d dòng" % (nhanh.upper(), c["ten_hien"], len(df)))
    print("=" * 74)
    print("   cột SMILES soi: %s" % (", ".join(smi) or "— KHÔNG CÓ"))
    print("   cột tên soi   : %s" % (", ".join(ten) or "— KHÔNG CÓ"))

    kq = {}
    # 1. kim loại
    if gop_smi is not None:
        m = gop_smi.apply(lambda s: bool(RE_KIM.search(s)))
        kq["kim_loai"] = int(m.sum())
        print("\n   1. KIM LOẠI : %d dòng  (%.2f %%)" % (m.sum(), 100 * m.mean()))
        if m.any():
            d = Counter()
            for s in gop_smi[m]:
                for x in RE_KIM.findall(s):
                    d[x] += 1
            for k, v in d.most_common(8):
                print("        %-4s %4d dòng" % (k, v))
            for s in gop_smi[m].head(3):
                print("        ví dụ: %s" % s[:80])
    else:
        print("\n   1. KIM LOẠI : không soi được, thiếu cột SMILES")

    # 2. độc hại
    if gop_ten is not None:
        hit = Counter()
        m2 = gop_ten.apply(lambda s: any(r.search(s) for r in RE_DOC))
        for s in gop_ten[m2]:
            for r, v in RE_DOC.items():
                if r.search(s):
                    hit[v] += 1
        kq["doc_hai"] = int(m2.sum())
        print("\n   2. ĐỘC HẠI  : %d dòng  (%.2f %%)" % (m2.sum(), 100 * m2.mean()))
        for k, v in hit.most_common(8):
            print("        %-34s %4d dòng" % (k, v))
    else:
        print("\n   2. ĐỘC HẠI  : không soi được, thiếu cột tên")

    # 2b. amin gay man cam, soi CAU TRUC
    if gop_smi is not None:
        hit2b = Counter()
        m2b = gop_smi.apply(amin_man_cam)
        kq["amin_man_cam"] = int(m2b.notna().sum())
        for v in m2b.dropna():
            hit2b[v] += 1
        print("\n   2b. BẢNG CẤM (H334/H317, nhóm gây mẫn cảm, chất độc đã chốt): %d dòng  (%.2f %%)"
              % (m2b.notna().sum(), 100 * m2b.notna().mean()))
        for k, v in hit2b.most_common(8):
            print("        %-34s %4d dòng" % (k, v))
    else:
        print("\n   2b. AMIN GÂY MẪN CẢM: không soi được, thiếu cột SMILES")

    # 3. không giống tự nhiên
    if gop_ten is not None:
        hit = Counter()
        m3 = gop_ten.apply(lambda s: any(k in s for k in TONG_HOP))
        for s in gop_ten[m3]:
            for k in TONG_HOP:
                if k in s:
                    hit[k] += 1
        kq["tong_hop"] = int(m3.sum())
        print("\n   3. KHÔNG GIỐNG TỰ NHIÊN: %d dòng  (%.2f %%)"
              % (m3.sum(), 100 * m3.mean()))
        for k, v in hit.most_common(8):
            print("        %-26s %4d dòng  (%s)" % (k, v, TONG_HOP[k]))

    # 3b. vòng thơm giàu halogen
    if gop_ten is not None:
        m4 = gop_ten.apply(lambda s: bool(RE_HALO.search(s)))
        kq["halogen"] = int(m4.sum())
        print("\n   3b. VÒNG THƠM GIÀU HALOGEN: %d dòng  (%.2f %%)"
              % (m4.sum(), 100 * m4.mean()))
        c4 = Counter()
        for s in gop_ten[m4]:
            for x in RE_HALO.findall(s):
                c4[x] += 1
        for k, v in c4.most_common(6):
            print("        %-46s %4d dòng" % (k[:46], v))

    # cột cờ của chính dữ liệu
    for cot in ("np_like_filter_pass", "component1_np_like_pass"):
        if cot in df.columns:
            v = df[cot].astype(str).value_counts()
            print("\n   cột `%s`: %s" % (cot, dict(v)))
    return kq


def main() -> int:
    from src.training_v2 import cau_hinh as CH
    if not _tu_kiem():
        return 2
    ds = sys.argv[1:] or ["co2", "te", "visc", "cond"]
    tong = {}
    for n in ds:
        if n not in CH.NHANH:
            print("bỏ qua nhánh lạ: %s" % n)
            continue
        tong[n] = soi(n)
        print()
    print("=" * 74)
    print("TỔNG HỢP")
    print("=" * 74)
    print("%-6s %10s %10s %16s %10s"
          % ("nhánh", "kim loại", "độc hại", "không tự nhiên", "halogen"))
    for n, k in tong.items():
        print("%-6s %10s %10s %16s %10s"
              % (n, k.get("kim_loai", "—"), k.get("doc_hai", "—"),
                 k.get("tong_hop", "—"), k.get("halogen", "—")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
