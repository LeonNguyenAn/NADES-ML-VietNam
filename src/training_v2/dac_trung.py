# -*- coding: utf-8 -*-
"""Nạp dữ liệu và dựng ma trận đặc trưng, một bản dùng chung cho bốn nhánh.

Phần dựng vector vẫn gọi thẳng `build_feature_matrix` của mô đun lõi, KHÔNG sửa
gì, để chênh lệch kết quả so với lưới cũ chỉ đến từ các bản vá đã chủ ý làm.

HAI HẠN CHẾ ĐÃ BIẾT của bộ đặc trưng, ghi ở đây để không ai quên khi đọc số:

  1. Với SMILES nhiều mảnh, mô đun lõi chỉ giữ mảnh nhiều carbon nhất, nên ĐỐI
     ANION biến mất. Choline chloride, bromide, acetate và nitrate cho vector
     trùng khít. Muối kim loại cho vector toàn số không.
  2. Vector KHÔNG đối xứng khi hoán vị chất nhận và chất cho, và thứ tự vai trò
     do quy ước của từng nguồn văn liệu quyết định.

Hai điều này phải được khai trong luận văn, chúng không sửa được ở tầng này.

HAI LỖI ĐÃ VÁ Ở TẦNG NÀY ngày 08/09/2026:

  a. Nhánh CO₂ đặt tên cột là T(K), XHBA, XHBD, P(bar). Bản đầu của hàm nạp chỉ
     biết temperature_k, x1, x2 nên điền mặc định 298,15 và 0,5 cho cả ba, và
     toàn bộ khối đặc trưng thành phần thành hằng số. KHÔNG nổ, số vẫn ra. Nay
     đổi tên theo khai báo `doi_ten_cot`, và CHỐT CHẶN: cột phải biến thiên mà
     chỉ có một giá trị thì dừng hẳn.
  b. Bản đầu ghi đè component*_canonical bằng SMILES chuẩn hoá để làm định
     danh chia. Nhưng mô đun lõi đọc chính cột đó làm TÊN để nhận diện nước
     (`name == "water"`), nên 1.051 dòng độ dẫn có nước bị xếp vai trò
     neutral và ba đặc trưng has_water, water_fraction, temp_water_interaction
     bằng 0 cho mọi dòng. Nay định danh chia nằm ở cột riêng id_vai_tro_*,
     component*_canonical giữ nguyên tên gốc.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from src.modeling_core.des_mpl_modeling import (  # noqa: E402
    build_feature_matrix, compute_peoe_features,
)
from src.training_v2.cau_hinh import BAN_KINH, COT_DINH_DANH, NHANH, N_BIT  # noqa: E402


def _dinh_danh_chat(cot: pd.Series) -> pd.Series:
    """Định danh chất để CHIA và KHỬ LẶP: 14 ký tự đầu của InChIKey.

    Vì sao không dùng SMILES chuẩn hoá: quét sâu ngày 09/09/2026 thấy cùng một
    chất có hai SMILES chuẩn hoá khác nhau ở cả bốn nhánh, do nguồn ghi hay
    không ghi lập thể (menthol, alanine), hay ghi muối ở dạng trung hoà và dạng
    ion (guanidine·HCl, acetic acid và acetate). Giữ chất mới ra theo SMILES thì
    dạng kia vẫn nằm trong huấn luyện, tức rò rỉ qua định danh. Khối 14 ký tự
    đầu của InChIKey mã hoá khung phân tử, bỏ lập thể, điện tích và đồng vị,
    nên gộp đúng các trường hợp trên. Không đọc được thì giữ chuỗi gốc.

    ⚠⚠ NGOẠI LỆ HỌ ĐƯỜNG, lệnh Leon 15/09/2026. Rà lại thấy khoá 14 gộp **hai chất
    THẬT SỰ khác nhau** ở bốn ca, tất cả đều là đường hoặc rượu đường — chúng là
    đồng phân lập thể CỦA NHAU chứ không phải hai cách ghi của một chất:

        FBPFZTCFMRRESA  mannitol ≠ sorbitol   (Tₑ với ChCl: 385,15 với 284,15 K)
        HEBKCHPVOIAQTA  xylitol  ≠ adonitol
        SRBFZHDQGSBBOR  arabinose ≠ ribose ≠ xylose
        WQZGKKKJIJFFOK  glucose  ≠ mannose

    Thiệt hại trước khi vá: η 77 điểm · Tₑ 5 · σ 0 · CO₂ 0 bị gom sai.
    Với riêng họ ấy, `ho_duong.khoa_chat` dùng **InChIKey ĐẦY ĐỦ**; mọi chất khác
    giữ nguyên khoá 14, nên lý do giữ khoá 14 cho họ axit/bazơ liên hợp vẫn nguyên.
    SMILES của họ đường đã được `thong_nhat_smiles_duong.py` gộp về một cách ghi
    cho mỗi tên TRƯỚC, nếu không đổi khoá sẽ tách một chất làm hai.
    """
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from src.training_v2.ho_duong import khoa_chat
    bang = {}
    for s in cot.dropna().unique():
        if not isinstance(s, str) or not s.strip():
            continue
        bang[s] = khoa_chat(s)
    return cot.map(bang)


def nap_du_lieu(nhanh: str) -> pd.DataFrame:
    """Nạp CSV của nhánh và chuẩn bị các cột mà phần dựng đặc trưng cần."""
    c = NHANH[nhanh]
    df = pd.read_csv(c["csv"], low_memory=False)

    # a. Đổi tên cột về tên chuẩn. Cột khai mà không có trong CSV là lỗi khai.
    thieu = [k for k in c["doi_ten_cot"] if k not in df.columns]
    if thieu:
        raise SystemExit(f"[{nhanh}] doi_ten_cot khai cột không có trong CSV: {thieu}")
    trung = [v for v in c["doi_ten_cot"].values() if v in df.columns]
    if trung:
        raise SystemExit(f"[{nhanh}] CSV đã có sẵn cột {trung}, đổi tên sẽ tạo cột trùng")
    df = df.rename(columns=c["doi_ten_cot"])

    s1, s2, s3 = c["cot_smiles"]
    df["smiles1"] = df[s1] if s1 in df.columns else None
    df["smiles2"] = df[s2] if s2 in df.columns else None
    df["smiles3"] = df[s3] if (s3 and s3 in df.columns) else None

    # b. Cột định danh để CHIA và KHỬ LẶP: InChIKey 14 ký tự, ở cột riêng.
    for i, cot in enumerate(COT_DINH_DANH):
        df[cot] = _dinh_danh_chat(df[["smiles1", "smiles2", "smiles3"][i]])

    # `build_feature_matrix` đòi đúng ba cột component*_canonical để phân loại
    # vai trò. Nhánh có sẵn thì GIỮ NGUYÊN (đó là tên, dùng để nhận diện nước).
    # Nhánh thiếu cột này thì mượn SMILES thô (hiện cả bốn nhánh đều có tên thật).
    for i in range(3):
        cot = f"component{i + 1}_canonical"
        if cot not in df.columns:
            df[cot] = df[["smiles1", "smiles2", "smiles3"][i]].fillna("")

    if "num_components" not in df.columns:
        if "n_components" in df.columns:
            df["num_components"] = df["n_components"]
        else:
            df["num_components"] = np.where(df["smiles3"].notna(), 3, 2)
    # CHỐT CHẶN, TRƯỚC mọi fillna. Cột phải biến thiên thì: phải có, phải đọc
    # được thành số ở MỌI dòng, và phải có từ hai giá trị. Vòng rà thứ hai chỉ
    # ra rằng kiểm "có hai giá trị" là chưa đủ: cột NaN ở 2.869 dòng còn 2 dòng
    # số thật vẫn qua cửa rồi bị fillna thành hằng im lặng.
    for cot in c["cot_phai_bien_thien"]:
        if cot not in df.columns:
            raise SystemExit(f"[{nhanh}] thiếu cột phải biến thiên {cot}. Dừng.")
        so = pd.to_numeric(df[cot], errors="coerce")
        n_nan = int(so.isna().sum())
        if n_nan:
            raise SystemExit(f"[{nhanh}] cột {cot} có {n_nan} ô không đọc được thành "
                             f"số. KHÔNG điền mặc định, dừng.")
        if so.nunique() < 2:
            raise SystemExit(f"[{nhanh}] cột {cot} chỉ có một giá trị {so.iloc[0]}. "
                             f"Nạp dữ liệu HỎNG, dừng.")
        df[cot] = so

    # Chỉ cột KHÔNG bắt buộc biến thiên mới được điền mặc định, và chỉ khi cột
    # không tồn tại trong CSV. Cột có mà NaN lẻ tẻ thì báo số ô đã điền.
    for cot, mac_dinh in (("x1", 0.5), ("x2", 0.5), ("x3", 0.0),
                          ("temperature_k", 298.15)):
        if cot in c["cot_phai_bien_thien"]:
            continue
        if cot not in df.columns:
            df[cot] = mac_dinh
            continue
        so = pd.to_numeric(df[cot], errors="coerce")
        n_nan = int(so.isna().sum())
        if n_nan and n_nan < len(df):
            print(f"  [{nhanh}] cột {cot} có {n_nan} ô trống, điền {mac_dinh}")
        df[cot] = so.fillna(mac_dinh)
    df, n_dao = quy_chieu_chuan(df)
    if n_dao:
        print(f"  [{nhanh}] quy chiều cặp hai chiều: đảo {n_dao} dòng về chiều đa số")
    return df


# ⭐ 24/09/2026 (lượt 14, Leon: "xử lý theo hướng tối ưu nhất") — QUY CHIỀU CẶP HAI CHIỀU.
#   Cùng một hệ có thể được các bài ghi A+B (x) hoặc B+A (1−x). Vector đặc trưng CÓ THỨ TỰ vai
#   trò nên mô hình coi hai cách ghi là hai vùng khác nhau; khi sàng lọc thì (A,B,x) và (B,A,1−x)
#   có thể cho hai dự đoán khác nhau. Đo trên dữ liệu 24/09: Tₑ 61 cặp · η 30 · CO₂ 2 · σ 0.
#   Cách chữa KHÔNG mất thông tin: với mỗi cặp {cấu tử 1, cấu tử 2} (BẤT KỂ cấu tử 3), lấy chiều
#   xuất hiện NHIỀU HƠN trong bảng tham chiếu (hoà thì thứ tự khoá tăng dần), đảo các dòng chiều
#   thiểu số: đổi chỗ MỌI cặp cột vai trò 1↔2 (smiles, id, x, tên, Tm/ΔHfus từng cấu tử…) — xem `_cap_dao_day_du`.
#   Dữ liệu gốc KHÔNG sửa; mọi nơi gọi `nap_du_lieu` (train, báo cáo, sàng lọc) dùng cùng quy tắc.
#   Sàng lọc hệ MỚI: gọi `quy_chieu_chuan(df_moi, tham_chieu=nap_du_lieu(nhanh))`.
_CAP_DAO = (("smiles1", "smiles2"), ("id_vai_tro_1", "id_vai_tro_2"), ("x1", "x2"),
            ("component1_canonical", "component2_canonical"))


def _cap_dao_day_du(cot) -> list:
    """MỌI cặp cột vai trò 1 ↔ 2 mà bảng có.

    ⚠ 27/09/2026 (soát PubChem lần cuối): bản cũ chỉ đổi 4 cặp của `_CAP_DAO`, nên dòng bị đảo mang SMILES/x của vai trò
    này nhưng TÊN (`component_1_clean`, `component_1_raw`, `HBA_name`…), `component*_smiles`, Tm/ΔHfus từng cấu tử của vai
    trò kia — soát tên ↔ SMILES trên dữ liệu đã nạp thấy 27 cặp chéo ở Tₑ ("dodecanoic acid" mang SMILES decanoic…).
    Đặc trưng không sai (dựng từ smiles*/id/x), nhưng báo cáo và mọi bước đọc tên sau khi nạp thì sai. Nay đổi đồng bộ mọi
    cột có số vai trò 1 đứng riêng mà cột đối ứng số 2 cũng có, cộng các cặp HBA ↔ HBD của CO₂.
    """
    import re
    cot = list(cot)
    co = set(cot)
    ra = []
    for c in cot:
        d = re.sub(r"(?<![0-9])1(?![0-9])", "2", c, count=1)
        if d != c and d in co and (c, d) not in ra:
            ra.append((c, d))
    for c, d in (("HBA_name", "HBD_name"), ("HBA_smiles", "HBD_smiles"), ("XHBA", "XHBD")):
        if c in co and d in co:
            ra.append((c, d))
    return ra


def quy_chieu_chuan(df: pd.DataFrame, tham_chieu: pd.DataFrame = None):
    """Trả (df đã quy chiều, số dòng bị đảo). Xem khối chú thích ở trên."""
    tc = df if tham_chieu is None else tham_chieu

    def khoa(d):
        a = d["id_vai_tro_1"].fillna("").astype(str).values
        b = d["id_vai_tro_2"].fillna("").astype(str).values
        c = (d["id_vai_tro_3"].fillna("").astype(str).values if "id_vai_tro_3" in d.columns
             else np.array([""] * len(d)))
        return a, b, c

    # chiều xét theo CẶP {1, 2} bất kể cấu tử 3: hệ khô A+B và hệ ướt A+B+nước phải cùng chiều
    a, b, _ = khoa(tc)
    dem: Dict[tuple, int] = {}
    for x, y in zip(a, b):
        dem[(x, y)] = dem.get((x, y), 0) + 1
    a, b, _ = khoa(df)
    dao = np.zeros(len(df), bool)
    for i, (x, y) in enumerate(zip(a, b)):
        if not x or not y or x == y:
            continue
        n_xuoi, n_nguoc = dem.get((x, y), 0), dem.get((y, x), 0)
        if n_nguoc > n_xuoi or (n_nguoc == n_xuoi and y < x):
            dao[i] = True
    if dao.any():
        df = df.copy()
        for u, v in _cap_dao_day_du(df.columns):
            if u in df.columns and v in df.columns:
                tam = df.loc[dao, u].copy()
                df.loc[dao, u] = df.loc[dao, v].values
                df.loc[dao, v] = tam.values
    return df, int(dao.sum())


def muc_tieu(nhanh: str, df: pd.DataFrame) -> np.ndarray:
    """Vector mục tiêu đã áp phép biến đổi của nhánh."""
    c = NHANH[nhanh]
    y = pd.to_numeric(df[c["cot_muc_tieu"]], errors="coerce").values.astype(float)
    if c["bien_doi"] == "log10":
        return np.log10(y)
    if c["bien_doi"] == "log1p":
        return np.log1p(y)
    return y


N_BIT_DOI_ION = 256


def _khoi_doi_ion_va_kich_thuoc(cot_smiles: pd.Series) -> np.ndarray:
    """Khối bổ sung cho MỌI nền, quyết định ngày 09/09/2026 (Leon duyệt).

    Mô đun lõi chỉ vân tay MẢNH nhiều carbon nhất của SMILES nhiều mảnh, nên
    choline chloride, acetate, bromide, glycinate cho vector trùng khít (đối
    anion biến mất). Vân tay Morgan nhị phân bán kính 2 lại không phân biệt
    đồng đẳng mạch thẳng: octanoic, decanoic, dodecanoic acid, hay PEG dài ngắn
    cho cùng tập bit. Hệ quả đo được: 91 nhóm CO₂, 126 Tₑ, 249 η, 44 σ "khác hệ
    mà cùng vector", nên giữ chất ra làm "chưa thấy" mà vector y hệt vẫn nằm
    trong huấn luyện.

    Khối này nối thêm cho từng cấu tử: vân tay Morgan 256 bit OR của mọi mảnh
    KHÔNG phải mảnh đặc trưng (đối ion, phân tử kết tinh), cộng số nguyên tử
    nặng và khối lượng phân tử chia 100 của mảnh đặc trưng. Đo sau khi thêm: 0
    nhóm khác hệ cùng vector ở cả bốn nhánh. Mô đun lõi KHÔNG bị sửa.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    from src.modeling_core.des_mpl_modeling import _select_feature_mol
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=BAN_KINH, fpSize=N_BIT_DOI_ION)
    bang: Dict[str, np.ndarray] = {}
    for smi in cot_smiles.dropna().unique():
        v = np.zeros(N_BIT_DOI_ION + 2, np.float32)
        if isinstance(smi, str) and smi.strip():
            mol_dt, _ = _select_feature_mol(smi)
            dt = Chem.MolToSmiles(mol_dt) if mol_dt is not None else None
            if mol_dt is not None:
                v[N_BIT_DOI_ION] = mol_dt.GetNumHeavyAtoms()
                v[N_BIT_DOI_ION + 1] = Descriptors.MolWt(mol_dt) / 100.0
            for manh in smi.split("."):
                mm = Chem.MolFromSmiles(manh)
                if mm is None or Chem.MolToSmiles(mm) == dt:
                    continue
                a = np.zeros(N_BIT_DOI_ION, np.float32)
                DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mm), a)
                v[:N_BIT_DOI_ION] = np.maximum(v[:N_BIT_DOI_ION], a)
        bang[smi] = v
    rong = np.zeros(N_BIT_DOI_ION + 2, np.float32)
    return np.vstack([bang.get(s, rong) if isinstance(s, str) else rong for s in cot_smiles])




# Khối Tm/ΔHfus (chỉ nhánh bật `them_tm_hm`) nằm ở `khoi_tm_hm.py` từ 27/09/2026, để sửa nó
# chỉ làm mất hiệu lực nhánh Tₑ (engine băm tệp đó riêng), không kéo theo CO₂, η, σ.
from src.training_v2.khoi_tm_hm import khoi_tm_hm as _khoi_tm_hm          # noqa: E402


N_BIT_LAP_THE = 32


def _khoi_lap_the(cot_smiles: pd.Series) -> np.ndarray:
    """Khối LẬP THỂ, thêm 15/09/2026 cùng ngoại lệ họ đường.

    Vân tay Morgan nhị phân của mô đun lõi **bỏ lập thể**. Chừng nào khoá định
    danh cũng bỏ lập thể (InChIKey14) thì hai thứ nhất quán với nhau. Nhưng từ
    khi `ho_duong` tách `glucose` khỏi `mannose` (và ba cặp đường khác), hai thứ
    lệch nhau: nhánh η có **108 nhóm KHÁC hệ mà CÙNG vector** trên nền
    `morgan_only`, và nghiệm thu η tụt 40/40 -> 39/40.

    Đây KHÔNG phải lỗi của ngoại lệ — nó chỉ làm lộ ra một điều vốn đúng: vân tay
    không phân biệt nổi đồng phân lập thể. Cách chữa theo đúng tiền lệ của
    `_khoi_doi_ion_va_kich_thuoc` (09/09): nối thêm một khối cho MỌI nền, KHÔNG
    sửa mô đun lõi.

    Mỗi cấu tử thêm 35 cột:
        32 bit  vân tay Morgan bán kính 2 **CÓ lập thể**
         3 số   đếm tâm lập thể R, S, và chưa gán

    Đo sau khi thêm: 0 nhóm khác hệ cùng vector ở cả bốn nhánh, cả ba nền.
    """
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=BAN_KINH, fpSize=N_BIT_LAP_THE, includeChirality=True)
    bang: Dict[str, np.ndarray] = {}
    for smi in cot_smiles.dropna().unique():
        v = np.zeros(N_BIT_LAP_THE + 3, np.float32)
        if isinstance(smi, str) and smi.strip():
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                a = np.zeros(N_BIT_LAP_THE, np.float32)
                DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a)
                v[:N_BIT_LAP_THE] = a
                tam = Chem.FindMolChiralCenters(
                    m, includeUnassigned=True, useLegacyImplementation=False)
                v[N_BIT_LAP_THE] = sum(1 for _, b in tam if b == "R")
                v[N_BIT_LAP_THE + 1] = sum(1 for _, b in tam if b == "S")
                v[N_BIT_LAP_THE + 2] = sum(1 for _, b in tam if b == "?")
        bang[smi] = v
    rong = np.zeros(N_BIT_LAP_THE + 3, np.float32)
    return np.vstack([bang.get(s, rong) if isinstance(s, str) else rong
                      for s in cot_smiles])


def dung_dac_trung(nhanh: str, df: pd.DataFrame, nen: str,
                   peoe: bool) -> Tuple[np.ndarray, Dict]:
    """Ma trận đặc trưng cho một nền và một lựa chọn PEOE.

    Bố cục: [khối của mô đun lõi theo nền] + [đối ion và kích thước, 3 × 258]
    + [lập thể, 3 × 35] + [PEOE nếu bật] + [áp suất nếu nhánh có] + [x3² và log1p x3 nếu nhánh có]
    + [Tm/ΔHfus cấu tử, 15 cột `khoi_tm_hm.TEN_COT`, nếu nhánh bật `them_tm_hm`].
    """
    c = NHANH[nhanh]

    # ⭐ NỀN MỐC ĐỐI CHỨNG: CHỈ biến điều kiện, KHÔNG một bit phân tử nào.
    #   Dùng để trả lời câu "cấu trúc phân tử đóng góp bao nhiêu" một cách
    #   TRUNG THỰC. Trước ngày 15/09 câu ấy được trả lời bằng R² TRONG MẪU của
    #   một hồi quy rời (CO₂: 0,5449) rồi đem so với R² NGOÀI MẪU của mô hình
    #   đầy đủ — **so táo với cam**, vì mốc trong mẫu luôn được ưu ái.
    #   Chạy nền này qua ĐÚNG phép chia, ĐÚNG hạt giống, ĐÚNG thuật toán thì
    #   hiệu số mới là đóng góp thật của hoá học.
    #   ⚠ KHÔNG nằm trong `NEN_DAC_TRUNG`, nên KHÔNG làm lưới 18 thành 24.
    if nen == "chi_dieu_kien":
        cot = ["x1", "x2"] + (["x3"] if c["them_x3"] else []) + ["temperature_k"]
        if c["them_ap_suat"]:
            cot.append("pressure_bar")
        thieu = [x for x in cot if x not in df.columns]
        if thieu:
            raise SystemExit("[%s] nền chi_dieu_kien thiếu cột %s" % (nhanh, thieu))
        X = df[cot].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
        if not np.isfinite(X).all():
            raise SystemExit("[%s] nền chi_dieu_kien có NaN" % nhanh)
        return X, {"nen": nen, "peoe": False, "so_chieu": int(X.shape[1]),
                   "cot_dieu_kien": cot}

    # ⭐ 29/09/2026 (Leon duyệt): nền THAM CHIẾU `khoi_ho_tro` = CHỈ các khối hỗ trợ dùng chung (đặc trưng cấp hỗn hợp C1+C2, đối ion
    #   và kích thước D, lập thể E, riêng nhánh F) — KHÔNG vân tay Morgan mảnh chính (A), KHÔNG 16 mô tả tử (B). Ngoài lưới 18 (không nằm
    #   trong NEN_DAC_TRUNG), chạy như mốc: mốc chỉ điều kiện -> khối hỗ trợ -> Morgan/RDKit tách ΔR² "do hoá học" làm hai phần.
    if nen == "khoi_ho_tro" and peoe:
        raise SystemExit("[%s] nền tham chiếu khoi_ho_tro không có biến thể PEOE" % nhanh)
    co_rdkit = nen in ("rdkit_only", "morgan_rdkit")
    chi_rdkit = nen in ("rdkit_only", "khoi_ho_tro")     # cả hai đều bỏ sáu khối vân tay mảnh chính

    X = build_feature_matrix(
        df, n_bits=N_BIT, radius=BAN_KINH,
        include_rdkit_descriptors=co_rdkit,
        include_advanced_mixture_features=c["hon_hop_nang_cao"],
        include_role_aware=True,
    ).astype(np.float32)

    if chi_rdkit:
        # Nền chỉ mô tả tử: bỏ sáu khối vân tay ở đầu ma trận. Bố cục đã kiểm
        # đúng với mô đun lõi: [fp1, fp2, fp3, fp_mix, fp_or, fp_count] rồi mới
        # tới mô tả tử và các đặc trưng vô hướng.
        X = X[:, 6 * N_BIT:]

    them = [np.hstack([_khoi_doi_ion_va_kich_thuoc(df[cot])
                       for cot in ("smiles1", "smiles2", "smiles3")]),
            np.hstack([_khoi_lap_the(df[cot])
                       for cot in ("smiles1", "smiles2", "smiles3")])]
    if peoe:
        them.append(compute_peoe_features(df).astype(np.float32))
    if c["them_ap_suat"]:
        if "pressure_bar" not in df.columns:
            raise SystemExit(f"[{nhanh}] them_ap_suat bật mà không có cột pressure_bar")
        ap = pd.to_numeric(df["pressure_bar"], errors="coerce")
        if ap.isna().any():
            raise SystemExit(f"[{nhanh}] pressure_bar có {int(ap.isna().sum())} ô không đọc được")
        them.append(ap.values.astype(np.float32).reshape(-1, 1))
    if c["them_x3"]:
        x3 = df["x3"].values.astype(np.float32)
        them.append(np.column_stack([x3 ** 2, np.log1p(x3)]).astype(np.float32))
    if c.get("them_tm_hm"):
        them.append(_khoi_tm_hm(df))
    if them:
        X = np.hstack([X] + them)

    if not np.isfinite(X).all():
        raise SystemExit(f"[{nhanh}] ma trận đặc trưng có NaN hoặc vô cực")
    return X, {"nen": nen, "peoe": peoe, "so_chieu": int(X.shape[1])}
