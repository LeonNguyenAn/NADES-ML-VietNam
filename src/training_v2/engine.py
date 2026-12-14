# -*- coding: utf-8 -*-
"""Chạy MỘT cấu hình trên MỘT nhánh, qua đủ các phép chia và hạt giống.

Bốn script nhánh chỉ gọi hàm `chay_mot_cau_hinh` của file này, nên không có chỗ
nào để logic trôi khỏi nhau như mười tám script của quy trình cũ.

CÁC ĐIỂM ĐÃ VÁ ngày 08/09/2026, qua hai vòng rà:

  1. Resume có DẤU VÂN TAY. Bản đầu nạp lại ket_qua.json chỉ theo đường dẫn,
     nên đổi CSV rồi chạy lại mà quên --ghi-de là kết quả cũ được nạp im lặng.
     Vân tay nay gồm: băm NỘI DUNG file dữ liệu, băm nội dung mã của bộ này và
     của mô đun lõi dựng đặc trưng, khai báo nhánh, siêu tham số, số dòng, số
     chiều, phiên bản thư viện. Lệch bất kỳ khoá nào thì chạy lại. Ngoài ra khi
     nạp lại còn so n_train và n_test của phép chia vừa sinh với bản cũ.
  2. Quyết ổn định phép chia TRƯỚC khi huấn luyện, và ngưỡng TỪNG hạt giống:
     r2_score trên một dòng trả NaN và kéo cả chỉ số thành NaN, nên hạt giống
     có tập kiểm tra dưới N_TEST_MOI_HAT_GIONG bị loại và ghi tên.
  3. tom_tat.json luôn dựng từ MỌI tong_hop.json trên đĩa của cấu hình, để
     chạy lẻ với --phep-chia không ghi đè tóm tắt bằng kết quả cục bộ.
  4. JSON không chứa NaN: đổi thành null trước khi ghi.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from src.training_v2 import chia_du_lieu as CD  # noqa: E402
from src.training_v2 import dac_trung as DT  # noqa: E402
from src.training_v2 import huan_luyen as HL  # noqa: E402
from src.training_v2.cau_hinh import (  # noqa: E402
    BAN_KINH, COT_DINH_DANH, DUNG_SAI_X3, HAT_GIONG, KET_QUA, MUC_X3, NEN_DAC_TRUNG,
    NHANH, N_BIT, N_HAT_GIONG_TOI_THIEU, N_HE_MOI_HAT_GIONG, N_TEST_MOI_HAT_GIONG,
    N_TEST_TOI_THIEU, PHIEN_BAN_MA, TANG_TANIMOTO, THAM_SO_CATBOOST, THAM_SO_RF,
    THAM_SO_XGB, THUAT_TOAN, TY_LE_GIU_RA, TY_LE_THEO_DOI, danh_sach_phep_chia, luoi_18,
    nhom_chi_so, ten_cau_hinh,
)

BANG_THAM_SO = {"xgb": THAM_SO_XGB, "rf": THAM_SO_RF, "catboost": THAM_SO_CATBOOST}


def tham_so(nhanh: str, thuat_toan: str, nen: str = None, peoe: bool = False) -> Dict:
    """Siêu tham số HIỆU LỰC: bảng chung, đè bằng bảng riêng nhánh, rồi (28/09/2026) bảng riêng NỀN của nhánh,
    rồi (29/09/2026, Leon: ba biến thể +PEOE là cấu hình riêng của lưới) bảng riêng `<nền>+peoe` khi cấu hình bật PEOE.

    `nen` = tên nền của cấu hình (morgan_only / rdkit_only / morgan_rdkit / chi_dieu_kien). Không truyền -> bộ cấp nhánh.
    `peoe` = cấu hình có khối PEOE: bộ hiệu lực = bộ của nền ∪ `THAM_SO_THEO_NEN[nhánh][nền + "+peoe"]` (bộ dò riêng xuất phát từ
    bộ của nền gốc; không có mục -> đúng bằng bộ của nền).

    ⚠⚠ MỌI CHỖ CẦN SIÊU THAM SỐ PHẢI GỌI HÀM NÀY, đừng đọc thẳng `BANG_THAM_SO`.
    Đọc thẳng thì huấn luyện dùng bộ đã dò mà VÂN TAY lại băm bộ chung — kết quả
    trông hợp lệ nhưng không tái lập được, và đó là lớp lỗi tệ nhất vì im lặng.
    """
    from src.training_v2.cau_hinh import THAM_SO_THEO_NEN, THAM_SO_THEO_NHANH
    ts = dict(BANG_THAM_SO[thuat_toan])
    ts.update((THAM_SO_THEO_NHANH.get(nhanh) or {}).get(thuat_toan) or {})
    if nen:
        ts.update(((THAM_SO_THEO_NEN.get(nhanh) or {}).get(nen) or {}).get(thuat_toan) or {})
        if peoe:
            ts.update(((THAM_SO_THEO_NEN.get(nhanh) or {}).get(nen + "+peoe") or {}).get(thuat_toan) or {})
    return ts

# Mã TÍNH TOÁN mà nếu đổi thì kết quả cũ không còn dùng được. Băm NGUYÊN VĂN.
#
# ⚠ `cau_hinh.py` CỐ Ý KHÔNG nằm ở đây, xem `_bam_khai_bao_chung` bên dưới. Trước ngày
#   10/09/2026 nó bị băm nguyên văn, nên đổi một chữ trong tên file dữ liệu của nhánh Tₑ
#   cũng làm mất hiệu lực toàn bộ kết quả của cả bốn nhánh, dù nội dung liên quan tới
#   nhánh kia không đổi một ly. Đó là vân tay quá THÔ, không phải bảo vệ chặt.
#
# ⚠ `engine.py` nay ĐƯỢC thêm vào. Trước đó nó đứng ngoài danh sách dù chứa bộ điều phối
#   phép chia và vòng lặp huấn luyện, tức sửa nó không làm mất hiệu lực kết quả nào.
FILE_MA_THEO_DOI = [
    GOC / "src" / "training_v2" / "chia_du_lieu.py",
    GOC / "src" / "training_v2" / "dac_trung.py",
    GOC / "src" / "training_v2" / "huan_luyen.py",
    GOC / "src" / "training_v2" / "engine.py",
    GOC / "src" / "modeling_core" / "des_mpl_modeling.py",
    # ⚠ 25/09/2026 (soát CO₂ lần 5): `ho_duong.khoa_chat` dựng id_vai_tro_* mà MỌI phép chia giữ chất và nhãn hệ
    #   của tập theo dõi dựa vào; trước đây đứng ngoài danh sách -> sửa luật họ đường đổi phép chia mà vân tay không đổi.
    GOC / "src" / "training_v2" / "ho_duong.py",
]


def _sach_nan(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _sach_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sach_nan(v) for v in x]
    return x


def _ghi_json(duong_dan: Path, du_lieu) -> None:
    """Ghi NGUYÊN TỬ: ra file tạm rồi đổi tên, để ngắt điện giữa chừng không để
    lại JSON cụt trông như đã xong (án lệ file gzip cụt của bộ sàng lọc)."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    tam = duong_dan.with_suffix(".tmp")
    tam.write_text(json.dumps(_sach_nan(du_lieu), ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tam.replace(duong_dan)


def _doc_json(duong_dan: Path):
    """Đọc JSON, file hỏng thì coi như chưa có và báo, không làm dừng cả nhánh."""
    try:
        return json.loads(duong_dan.read_text(encoding="utf-8"))
    except Exception as e:                                   # pragma: no cover
        print(f"  [CẢNH BÁO] {duong_dan} hỏng ({type(e).__name__}), coi như chưa có")
        return None


def _bam_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _phien_ban_thu_vien() -> Dict[str, str]:
    ra = {}
    for ten in ("rdkit", "xgboost", "catboost", "sklearn", "numpy", "pandas"):
        try:
            ra[ten] = str(__import__(ten).__version__)
        except Exception:                                   # pragma: no cover
            ra[ten] = "?"
    return ra


def _bam_khai_bao_chung(nhanh: str) -> str:
    """Băm phần cau_hinh.py THẬT SỰ ảnh hưởng kết quả của RIÊNG nhánh này.

    Thay cho việc băm nguyên văn cả file. Khai báo riêng của nhánh đã nằm ở
    `khai_bao_nhanh`, siêu tham số đã nằm ở `sieu_tham_so`, còn N_BIT, BAN_KINH,
    TY_LE_THEO_DOI, HAT_GIONG đều là khoá riêng trong vân tay. Phần còn lại của file mà
    có ảnh hưởng thì gom hết vào đây.

    Nhờ vậy sửa `NHANH['te']` chỉ làm mất hiệu lực kết quả của Tₑ, không đụng ba nhánh
    kia. Đây là điểm khác biệt so với cách băm nguyên văn trước ngày 10/09/2026.

    KHÔNG gồm `nhom_chi_so` vì hàm đó chỉ dùng khi gom chỉ số lúc báo cáo, không tham gia
    sinh ra một dòng kết quả nào.
    """
    noi_dung = {
        "phep_chia_cua_nhanh": danh_sach_phep_chia(nhanh),
        "luoi": luoi_18(),
        "TY_LE_GIU_RA": TY_LE_GIU_RA,
        "TANG_TANIMOTO": TANG_TANIMOTO,
        "MUC_X3": MUC_X3,
        "DUNG_SAI_X3": DUNG_SAI_X3,
        "N_TEST_TOI_THIEU": N_TEST_TOI_THIEU,
        "N_HAT_GIONG_TOI_THIEU": N_HAT_GIONG_TOI_THIEU,
        "N_TEST_MOI_HAT_GIONG": N_TEST_MOI_HAT_GIONG,
        "N_HE_MOI_HAT_GIONG": N_HE_MOI_HAT_GIONG,
        "COT_DINH_DANH": COT_DINH_DANH,
        "THUAT_TOAN": THUAT_TOAN,
        "NEN_DAC_TRUNG": NEN_DAC_TRUNG,
        # ⚠⚠ Bảng Tm/ΔHfus là DỮ LIỆU NGOÀI đi thẳng vào ma trận đặc trưng. Không
        #   băm nó thì sửa bảng sẽ lặng lẽ đổi đặc trưng mà kết quả cũ vẫn được coi
        #   là còn hiệu lực. Chỉ băm cho nhánh CÓ bật khối, để ba nhánh kia không
        #   mất hiệu lực oan khi bảng đổi.
        "bam_bang_tm_hm": (_bam_file(GOC / "data" / "training_v2" / "BANG_TM_HM.csv")
                           if NHANH[nhanh].get("them_tm_hm") else None),
        # ⚠ 27/09/2026: mã khối Tm/ΔHfus tách sang `khoi_tm_hm.py` (ngoài FILE_MA_THEO_DOI) và
        #   băm NGUYÊN VĂN ở đây cho riêng nhánh bật khối — sửa khối không làm ba nhánh kia mất hiệu lực.
        # G4 (27/09): khoá chỉ có mặt ở nhánh bật khối, không còn giá trị None ở ba nhánh kia.
        **({"ma_khoi_tm_hm": _bam_file(GOC / "src" / "training_v2" / "khoi_tm_hm.py")}
           if NHANH[nhanh].get("them_tm_hm") else {}),
        # ⚠ Định nghĩa IL nằm ở `kiem_np_like.py` (ngoài FILE_MA_THEO_DOI) nhưng quyết định
        #   dòng nào vào tập kiểm tra -> băm NGUYÊN VĂN định nghĩa cho nhánh bật cơ chế.
        "dinh_nghia_il": (_dinh_nghia_il() if NHANH[nhanh].get("il_du_lieu_phu") else None),
    }
    s = json.dumps(noi_dung, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _dinh_nghia_il() -> Dict:
    from src.training_v2 import kiem_np_like as NP
    # ⚠ 27/09/2026 (soát mã lượt 2, G12): băm cả LOGIC nhận diện (ba hàm), không chỉ bảng mẫu — sửa hàm mà không sửa bảng thì
    #   tập kiểm tra η/σ đổi mà vân tay không đổi.
    import inspect
    return {"cation": dict(NP.SMARTS_TONG_HOP), "anion": dict(NP.ANION_TONG_HOP), "nguon": list(NP.NGUON_IL),
            "logic": [inspect.getsource(f) for f in (NP.la_chat_long_ion, NP.cation_tong_hop, NP.la_nguon_il)]}


def bam_khai_bao_nhanh(nhanh: str) -> str:
    """Băm phần khai báo nhánh ảnh hưởng đặc trưng/phép chia (bỏ khoá chỉ-báo-cáo như `_van_tay`). 29/09/2026: dùng cho hồ sơ DÒ
    siêu tham số — trước đó hồ sơ dò chỉ ghi băm dữ liệu + PHIEN_BAN_MA nên bật một khối đặc trưng (vd `hon_hop_nang_cao`) không làm
    kết quả dò cũ mất hiệu lực."""
    c = NHANH[nhanh]
    kb = {k: (v.name if isinstance(v, Path) else v) for k, v in c.items()
          if k not in ("ten_hien", "n_thuc_dung_toi_thieu", "don_vi", "loai_cation_tong_hop")}
    return hashlib.sha256(json.dumps(kb, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]


def _van_tay(nhanh: str, cau_hinh: Dict, n_dong: int, so_chieu: int) -> Dict:
    c = NHANH[nhanh]
    # ⚠ 27/09/2026 (G12): bỏ khoá CHỈ-BÁO-CÁO khỏi băm — đổi tên hiển thị hay ngưỡng báo cáo không làm kết quả mất hiệu lực.
    khai_bao = {k: (v.name if isinstance(v, Path) else v) for k, v in c.items()
                if k not in ("ten_hien", "n_thuc_dung_toi_thieu", "don_vi", "loai_cation_tong_hop")}
    # 29/09 (soát mã lượt 3, N8): `don_vi` chỉ để hiển thị, `loai_cation_tong_hop` là cờ của CỔNG GỘP (không vào đặc trưng/phép chia)
    #   — băm chúng thì đổi nhãn đơn vị cũng làm kết quả mất hiệu lực oan.
    return {
        "phien_ban_ma": PHIEN_BAN_MA,
        "bam_ma": {p.name: _bam_file(p) for p in FILE_MA_THEO_DOI},
        "bam_khai_bao_chung": _bam_khai_bao_chung(nhanh),
        "file_du_lieu": c["csv"].name,
        "bam_du_lieu": _bam_file(c["csv"]),
        "khai_bao_nhanh": khai_bao,
        "cau_hinh": cau_hinh,
        "sieu_tham_so": tham_so(nhanh, cau_hinh["thuat_toan"], cau_hinh["nen"], cau_hinh.get("peoe", False)),
        "n_bit": N_BIT, "ban_kinh": BAN_KINH, "ty_le_theo_doi": TY_LE_THEO_DOI,
        "hat_giong": HAT_GIONG,
        "n_dong": int(n_dong), "so_chieu": int(so_chieu),
        "thu_vien": _phien_ban_thu_vien(),
    }


_CHOT_KHOI_DONG: Dict[str, Dict] = {}


def _chot_van_tay_khoi_dong(nhanh: str, van_tay: Dict) -> None:
    """Dừng tiến trình khi mã / dữ liệu / bảng ngoài trên ĐĨA đổi giữa lúc một lượt chạy nhiều cấu hình.

    ⚠ 29/09/2026 (soát mã lượt 5, P1): một tiến trình chạy 18 cấu hình bằng mã + bảng Tm + định nghĩa IL đã NẠP lúc khởi động, nhưng
    `_van_tay` băm lại tệp trên đĩa cho TỪNG cấu hình. Sửa `BANG_TM_HM.csv`, `kiem_np_like.py` hay một tệp trong FILE_MA_THEO_DOI mà
    không nâng PHIEN_BAN_MA thì các cấu hình sau chạy bằng thứ CŨ nhưng mang vân tay MỚI — kết quả sai mà mọi cửa đều nhận là hợp lệ.
    Nay chốt băm ở cấu hình đầu tiên của mỗi nhánh; lệch là dừng (chạy lại tiến trình thì tự nối tiếp phần còn hiệu lực).
    """
    k = {x: van_tay[x] for x in ("bam_ma", "bam_khai_bao_chung", "bam_du_lieu", "file_du_lieu")}
    cu = _CHOT_KHOI_DONG.setdefault(nhanh, k)
    if cu != k:
        doi = sorted(x for x in k if k[x] != cu[x])
        raise SystemExit(f"✖ [{nhanh}] {doi} trên đĩa ĐÃ ĐỔI kể từ cấu hình đầu của tiến trình này — dừng để không ghi kết quả "
                         f"mã/dữ liệu cũ dưới vân tay mới. Chạy lại lệnh là đủ (phần còn hiệu lực được giữ).")


def mat_na_il(nhanh: str, df) -> np.ndarray:
    """True cho dòng có ÍT NHẤT một cấu tử là chất lỏng ion (theo CẤU TRÚC).

    Định nghĩa duy nhất ở `kiem_np_like.la_chat_long_ion`. Nhánh không bật
    `il_du_lieu_phu` thì trả toàn False.
    """
    if not NHANH[nhanh].get("il_du_lieu_phu"):
        return np.zeros(len(df), bool)
    from src.training_v2.kiem_np_like import la_chat_long_ion, la_nguon_il
    m = np.zeros(len(df), bool)
    for c in NHANH[nhanh]["cot_smiles"]:
        if c and c in df.columns:
            m |= df[c].map(la_chat_long_ion).notna().values
    # 25/09/2026: + IL theo NGUỒN (CSDL ILThermo) — 254 dòng η và 254 dòng σ là IL tinh khiết cấu trúc không bắt
    if "doi_chuan" in df.columns:
        m |= df["doi_chuan"].map(la_nguon_il).values
    return m


def mat_na_nhiet_do_gia_dinh(df) -> np.ndarray:
    """True cho dòng mà bài KHÔNG khai nhiệt độ, dự án gán 298,15 K (cờ `nhiet_do_gia_dinh`).

    ⭐ 24/09/2026 (lượt 14, Leon: "xử lý theo hướng tối ưu nhất"): các dòng này CHỈ vào tập huấn
    luyện — không vào tập kiểm tra, không vào tập theo dõi dừng sớm — giống cơ chế IL. Lý do: nhiệt
    độ thật lệch được vài K, η lệch cỡ 0,05–0,1 đơn vị log; để trong tập kiểm tra thì chỉ số bị nhiễu
    bởi chính sai số GÁN của ta, không phải sai số mô hình. Quy mô (29/09): η 66 (gồm 16 dòng Ahmad 'room temperature') · σ 27
    dòng, CO₂ và Tₑ 0.
    """
    if "nhiet_do_gia_dinh" not in df.columns:
        return np.zeros(len(df), bool)
    return df["nhiet_do_gia_dinh"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"]).values


def mat_na_dung_dich_nuoc(df) -> np.ndarray:
    """True cho dòng HAI cấu tử mà một cấu tử là NƯỚC (dung dịch nước của MỘT chất, không phải DES).

    ⭐ 25/09/2026 (Leon: "xử lý tối ưu nhất"): ChCl:nước, betaine:nước, betaine·HCl:nước… (η 30 · σ 83 dòng) là dung dịch nước chứ
    không phải dung môi eutectic; giữ làm dữ liệu HỌC (chúng mang thông tin pha loãng) nhưng không vào tập kiểm tra / tập theo dõi,
    giống cơ chế IL. Hệ BA cấu tử có nước (DES + nước) KHÔNG thuộc luật này.
    """
    from src.training_v2.chia_du_lieu import KHONG_GIU_RA
    cot = [c for c in ("id_vai_tro_1", "id_vai_tro_2", "id_vai_tro_3") if c in df.columns]
    if len(cot) < 2:
        return np.zeros(len(df), bool)
    hai = df[cot[2]].isna().values if len(cot) == 3 else np.ones(len(df), bool)
    nuoc = df[cot[0]].isin(KHONG_GIU_RA).values | df[cot[1]].isin(KHONG_GIU_RA).values
    return hai & nuoc


def mat_na_phu(nhanh: str, df) -> np.ndarray:
    """Dòng CHỈ để học: chất lỏng ion (η, σ) · nhiệt độ giả định · dung dịch nước một chất (mọi nhánh)."""
    return mat_na_il(nhanh, df) | mat_na_nhiet_do_gia_dinh(df) | mat_na_dung_dich_nuoc(df)


def _tao_phep_chia(nhanh: str, df, kieu: str, ts: Dict, seed: int):
    """Phép chia của nhánh. ⭐ 24/09/2026 — IL làm dữ liệu huấn luyện PHỤ (Leon chốt).

    Nhánh bật `il_du_lieu_phu` (η, σ): phép chia chạy TRÊN PHẦN NADES, nên tập kiểm tra
    và chất bị giữ ra CHỈ là NADES — mọi chỉ số đo đúng thứ đề tài tuyên bố. Dòng IL được
    thêm vào tập HUẤN LUYỆN, TRỪ dòng IL chứa chất đang bị giữ ra (chống rò rỉ; tính vào
    dòng cầu nối). Căn cứ: `thi_nghiem_il_co_giup_nades_2409.py` — IL làm R² trên NADES
    chưa thấy tăng σ +0,042 (5/5 phần), η +0,008 (4/5).
    """
    # ⭐ 24/09 lượt 14: mặt nạ PHỤ = IL (η, σ) ∪ nhiệt độ giả định — cùng một cơ chế "chỉ học"
    il = mat_na_phu(nhanh, df)
    if not il.any():
        return _tao_phep_chia_goc(nhanh, df, kieu, ts, seed)
    idx_n = np.where(~il)[0]
    idx_il = np.where(il)[0]
    tr_n, te_n, meta = _tao_phep_chia_goc(nhanh, df.iloc[idx_n].reset_index(drop=True),
                                          kieu, ts, seed)
    giu = set(meta.get("chat_giu_ra", []))
    if meta.get("nhom_giu_ra"):
        # 28/09/2026 (phép giữ ion chính): dòng chỉ-học chạm CÙNG NHÓM ion chính với chất bị giữ ra (vd cholinium trong một IL)
        #   cũng là rò rỉ -> tính nhóm trên TOÀN khung, không chỉ phần NADES mà phép chia đã thấy.
        #   29/09 (N1): so theo MỌI mảnh hữu cơ (kể cả đối ion), cùng luật `chia_du_lieu.giu_ion_chinh_mot_vai_tro`.
        nhom = CD.bang_ion_chinh(df, NHANH[nhanh]["cot_vai_tro"], ["smiles1", "smiles2", "smiles3"])
        manh = CD.bang_manh_huu_co(df, NHANH[nhanh]["cot_vai_tro"], ["smiles1", "smiles2", "smiles3"])
        ng = set(meta["nhom_giu_ra"])
        giu |= {k for k, g in nhom.items()
                if k not in CD.KHONG_GIU_RA and (g in ng or manh.get(k, frozenset()) & ng)}
        meta = dict(meta)
        meta["chat_giu_ra"] = sorted(str(x) for x in giu)
        meta["n_chat_giu_ra_thuc"] = len(giu)          # N9: cập nhật sau khi nới nhóm cho dòng chỉ-học
    cham = np.zeros(len(idx_il), bool)
    if giu:
        for c in CD.cot_dinh_danh(df, NHANH[nhanh]["cot_vai_tro"]):
            cham |= df[c].iloc[idx_il].isin(giu).values
    train_pos = np.sort(np.concatenate([idx_n[tr_n], idx_il[~cham]]))
    test_pos = idx_n[te_n]
    meta = dict(meta)
    meta.update({
        "il_du_lieu_phu": bool(mat_na_il(nhanh, df).any()),
        "n_dong_chi_hoc_nhiet_do_gia_dinh": int(mat_na_nhiet_do_gia_dinh(df).sum()),
        "n_dong_chi_hoc_dung_dich_nuoc": int(mat_na_dung_dich_nuoc(df).sum()),
        "n_train_nades": int(len(tr_n)),
        "n_train_il": int((~cham).sum()),
        "n_il_loai_vi_cham_chat_giu_ra": int(cham.sum()),
        "n_train": int(len(train_pos)),
        "n_test": int(len(test_pos)),
        "n_dong_cau_noi": int(meta.get("n_dong_cau_noi", 0) + cham.sum()),
    })
    return train_pos, test_pos, meta


def _tao_phep_chia_goc(nhanh: str, df, kieu: str, ts: Dict, seed: int):
    c = NHANH[nhanh]
    cot_vt = c["cot_vai_tro"]
    if kieu == "ngau_nhien":
        return CD.chia_ngau_nhien(df, seed)
    if kieu == "giu_mot_vai_tro":
        return CD.giu_chat_mot_vai_tro(df, cot_vt[ts["chi_so_cot"]], cot_vt,
                                       ts["ty_le"], seed)
    if kieu == "giu_ion_chinh":
        return CD.giu_ion_chinh_mot_vai_tro(df, cot_vt[ts["chi_so_cot"]], cot_vt,
                                            ["smiles1", "smiles2", "smiles3"][:len(cot_vt)],
                                            ts["ty_le"], seed)
    if kieu == "giu_hai_vai_tro":
        return CD.giu_chat_hai_vai_tro(df, cot_vt[0], cot_vt[1], cot_vt,
                                       ts["ty_le"], seed, ts["kieu"])
    if kieu == "tanimoto":
        i = ts["chi_so_cot"]
        return CD.phan_tang_tanimoto(df, cot_vt[i],
                                     ["smiles1", "smiles2", "smiles3"][i],
                                     cot_vt, ts["tang"])
    if kieu == "x3":
        return CD.chia_theo_x3(df, ts["x3_dich"], ts["dung_sai"])
    raise ValueError("kieu phep chia la: " + kieu)


def _sinh_du_hat_giong(nhanh: str, df, kieu: str, ts: Dict):
    """Sinh phép chia cho mọi hạt giống, rồi quyết ổn định hay không."""
    ra, loai = [], []
    nhan_he = _nhan_he(nhanh, df)
    for seed in HAT_GIONG:
        train_pos, test_pos, meta = _tao_phep_chia(nhanh, df, kieu, ts, seed)
        # Ngưỡng TỪNG hạt giống (siết 09/09/2026 theo vòng rà độc lập): tập kiểm
        # tra từ N_TEST_MOI_HAT_GIONG dòng VÀ từ N_HE_MOI_HAT_GIONG hệ. R² trên
        # 14 dòng của một hệ chỉ đo nội suy áp suất, không đo chất mới.
        n_he = int(len(np.unique(nhan_he[test_pos]))) if len(test_pos) else 0
        meta["n_he_test"] = n_he
        if len(test_pos) >= N_TEST_MOI_HAT_GIONG and n_he >= N_HE_MOI_HAT_GIONG \
                and len(train_pos) >= 20:
            ra.append((seed, train_pos, test_pos, meta))
        else:
            loai.append({"seed": seed, "n_test": int(len(test_pos)), "n_he_test": n_he})
    if len(ra) < N_HAT_GIONG_TOI_THIEU:
        return ra, {"on_dinh": False, "hat_giong_bi_loai": loai,
                    "ly_do": f"chỉ {len(ra)} hạt giống có tập kiểm tra từ "
                             f"{N_TEST_MOI_HAT_GIONG} dòng"}
    n_test_tb = float(np.mean([len(t) for _, _, t, _ in ra]))
    if n_test_tb < N_TEST_TOI_THIEU:
        return ra, {"on_dinh": False, "hat_giong_bi_loai": loai,
                    "ly_do": f"tập kiểm tra trung bình {n_test_tb:.1f} dòng, "
                             f"dưới ngưỡng {N_TEST_TOI_THIEU}"}
    return ra, {"on_dinh": True, "n_test_trung_binh": n_test_tb,
                "hat_giong_bi_loai": loai}


def _nhan_he(nhanh: str, df) -> np.ndarray:
    """Nhãn hệ của từng dòng, dùng để tách tập theo dõi theo hệ.

    ⭐ 24/09 lượt 14: BẤT BIẾN VAI TRÒ — định danh SẮP XẾP, để A+B và B+A là MỘT hệ (trước đây
    ghép có thứ tự nên một hệ ghi hai chiều có thể nằm cả ở tập học lẫn tập theo dõi).
    """
    cot = CD.cot_dinh_danh(df, NHANH[nhanh]["cot_vai_tro"])
    return np.array(["|".join(sorted(v for v in hang if v)) for hang in
                     df[cot].fillna("").astype(str).values.tolist()])


def chay_mot_cau_hinh(nhanh: str, cau_hinh: Dict, chi_phep_chia: List[str] = None,
                      ghi_de: bool = False) -> Dict:
    """Chạy đủ phép chia và hạt giống cho một cấu hình, ghi kết quả ra đĩa."""
    c = NHANH[nhanh]
    ten_ch = ten_cau_hinh(cau_hinh)
    thu_muc = KET_QUA / nhanh / ten_ch
    print(f"\n=== {c['ten_hien']} | {ten_ch} ===")

    df = DT.nap_du_lieu(nhanh)
    y = DT.muc_tieu(nhanh, df)
    hop_le = np.isfinite(y)
    if not hop_le.all():
        print(f"  bỏ {int((~hop_le).sum())} dòng có mục tiêu không hợp lệ")
        df = df.loc[hop_le].reset_index(drop=True)
        y = y[hop_le]

    X, meta_dt = DT.dung_dac_trung(nhanh, df, cau_hinh["nen"], cau_hinh["peoe"])
    nhan_he = _nhan_he(nhanh, df)
    la_il = mat_na_phu(nhanh, df)       # dừng sớm chỉ theo dõi trên NADES có nhiệt độ bài khai
    van_tay = _van_tay(nhanh, cau_hinh, len(df), meta_dt["so_chieu"])
    print(f"  {len(df):,} dòng, {meta_dt['so_chieu']:,} chiều đặc trưng, "
          f"dữ liệu {van_tay['file_du_lieu']} băm {van_tay['bam_du_lieu']}")

    _chot_van_tay_khoi_dong(nhanh, van_tay)

    ds = danh_sach_phep_chia(nhanh)
    if chi_phep_chia:
        # 29/09 (soát mã lượt 5, T3): khớp ĐÚNG TÊN hoặc TIỀN TỐ HỌ ("giu_hba" -> giu_hba_5/_10/…). Bản cũ khớp chuỗi con nên
        #   "giu_hba_1" bắt cả giu_hba_10, _15 và "hba" bắt cả ion_hba_*, tanimoto_hba_*.
        ds = [x for x in ds if any(x[0] == k or x[0].startswith(k + "_") for k in chi_phep_chia)]

    for ten, kieu, ts in ds:
        cac_seed, on_dinh = _sinh_du_hat_giong(nhanh, df, kieu, ts)
        # ⭐ 25/09/2026 (Leon: "cứ đánh giá đầy đủ, cái nào không có thì vẫn cứ để, tôi muốn đồng bộ"): phép chia KHÔNG ổn định
        #   vẫn huấn luyện các hạt giống ĐỦ ngưỡng từng hạt giống và ghi kết quả CHỈ THAM KHẢO (không vào chỉ số công bố);
        #   hạt giống không đủ dữ liệu thì để trống. Nhờ vậy bốn nhánh cùng một bảng 27 phép chia.
        tham_khao = not on_dinh["on_dinh"]
        if tham_khao and not cac_seed:
            print(f"  [{ten:22s}] BỎ TRỐNG: {on_dinh['ly_do']}")
            _ghi_json(thu_muc / ten / "tong_hop.json",
                      {"phep_chia": ten, "trang_thai": "khong_on_dinh",
                       "ly_do": on_dinh["ly_do"],
                       "hat_giong_bi_loai": on_dinh["hat_giong_bi_loai"],
                       "van_tay": van_tay})
            continue
        if tham_khao:
            print(f"  [{ten:22s}] KHÔNG ỔN ĐỊNH ({on_dinh['ly_do']}) — chạy {len(cac_seed)} hạt giống đủ dữ liệu, CHỈ THAM KHẢO")

        theo_seed = []
        for seed, train_pos, test_pos, meta in cac_seed:
            f_kq = thu_muc / ten / f"seed_{seed}" / "ket_qua.json"
            cu = _doc_json(f_kq) if (f_kq.exists() and not ghi_de) else None
            if cu is not None:
                khop_chia = (cu.get("sieu_du_lieu_chia", {}).get("n_train") == meta["n_train"]
                             and cu.get("sieu_du_lieu_chia", {}).get("n_test") == meta["n_test"])
                if cu.get("van_tay") == _sach_nan(van_tay) and khop_chia:
                    theo_seed.append(cu)
                    continue
                print(f"  [{ten:22s} seed={seed}] kết quả cũ LỆCH vân tay hoặc phép chia, chạy lại")
            t0 = time.time()
            try:
                kq = HL.huan_luyen_va_cham(
                    cau_hinh["thuat_toan"], X[train_pos], y[train_pos],
                    X[test_pos], y[test_pos], seed, tham_so(nhanh, cau_hinh["thuat_toan"], cau_hinh["nen"], cau_hinh.get("peoe", False)),
                    nhom_tr=nhan_he[train_pos],
                    theo_doi_duoc=(~la_il[train_pos]) if la_il.any() else None)
            except Exception as e:
                # Một lần hỏng không được kéo cả cấu hình chết theo. Ghi vết lỗi
                # cạnh chỗ đáng lẽ có kết quả, bỏ hạt giống này, đi tiếp.
                _ghi_json(f_kq.with_name("LOI.json"),
                          {"phep_chia": ten, "seed": seed,
                           "loi": f"{type(e).__name__}: {e}", "van_tay": van_tay})
                print(f"  [{ten:22s} seed={seed}] LỖI {type(e).__name__}: {str(e)[:80]}")
                continue
            kq.pop("_mo_hinh", None)
            kq.update({"phep_chia": ten, "seed": seed, "sieu_du_lieu_chia": meta,
                       "van_tay": van_tay, "giay": round(time.time() - t0, 1)})
            _ghi_json(f_kq, kq)
            theo_seed.append(kq)
            gc = kq["ghi_chu_huan_luyen"]
            print(f"  [{ten:22s} seed={seed}] n_train={meta['n_train']:6,} "
                  f"n_test={meta['n_test']:5,} cầu_nối={meta.get('n_dong_cau_noi', 0):5,} "
                  f"R²={kq['test']['r2']:.4f}  vòng={gc.get('vong_tot_nhat', '-')}  "
                  f"{kq['giay']:.0f}s")

        if tham_khao:
            r2 = [k["test"]["r2"] for k in theo_seed]
            _ghi_json(thu_muc / ten / "tong_hop.json", {
                "phep_chia": ten,
                "trang_thai": "khong_on_dinh",
                "chi_tham_khao": True,
                "ly_do": on_dinh["ly_do"],
                "hat_giong_bi_loai": on_dinh["hat_giong_bi_loai"],
                "n_hat_giong_tham_khao": len(theo_seed),
                # KHÔNG đặt tên `r2_trung_binh`: mọi bộ đọc chỉ số dùng khoá ấy, số tham khảo không được lọt vào.
                "r2_tham_khao_tung_hat_giong": [round(v, 4) for v in r2],
                "r2_tham_khao_trung_binh": float(np.mean(r2)) if r2 else None,
                "n_test_tham_khao": [int(k["sieu_du_lieu_chia"]["n_test"]) for k in theo_seed],
                "van_tay": van_tay,
            })
            continue
        if len(theo_seed) < N_HAT_GIONG_TOI_THIEU:
            print(f"  [{ten:22s}] chỉ {len(theo_seed)} hạt giống thành công, xem LOI.json")
            _ghi_json(thu_muc / ten / "tong_hop.json",
                      {"phep_chia": ten, "trang_thai": "khong_on_dinh",
                       "ly_do": f"chỉ {len(theo_seed)} hạt giống huấn luyện thành công",
                       "hat_giong_bi_loai": on_dinh["hat_giong_bi_loai"],
                       # 27/09/2026 (soát mã F3/G5): thiếu vân tay thì bản này được nhận qua mọi phiên bản mã
                       "van_tay": van_tay})
            continue
        r2 = [k["test"]["r2"] for k in theo_seed]
        _ghi_json(thu_muc / ten / "tong_hop.json", {
            "phep_chia": ten,
            "trang_thai": "on_dinh",
            "n_hat_giong": len(theo_seed),
            "hat_giong_bi_loai": on_dinh["hat_giong_bi_loai"],
            "r2_trung_binh": float(np.mean(r2)),
            "r2_do_lech_chuan": float(np.std(r2)),
            "r2_tung_hat_giong": [round(v, 4) for v in r2],
            "n_test_trung_binh": float(np.mean([k["sieu_du_lieu_chia"]["n_test"]
                                                for k in theo_seed])),
            "n_dong_cau_noi_trung_binh": float(np.mean(
                [k["sieu_du_lieu_chia"].get("n_dong_cau_noi", 0) for k in theo_seed])),
            "van_tay": van_tay,
        })

    # Tóm tắt dựng từ MỌI tong_hop.json trên đĩa, chỉ nhận bản cùng vân tay.
    tong_hop = doc_tong_hop_tren_dia(thu_muc, van_tay)
    tom_tat = tinh_chi_so(nhanh, tong_hop)
    tom_tat.update({"nhanh": nhanh, "cau_hinh": cau_hinh, "van_tay": van_tay,
                    "n_phep_chia_tren_dia": len(tong_hop),
                    "n_phep_chia_khai_bao": len(danh_sach_phep_chia(nhanh))})
    _ghi_json(thu_muc / "tom_tat.json", {"chi_so": tom_tat, "theo_phep_chia": tong_hop})
    print(f"  --> Thực dụng R² = {tom_tat['r2_thuc_dung']:.4f} "
          f"({tom_tat['n_phep_chia_thuc_dung']} phép chia) | "
          f"nhỏ nhất nhóm tổng quát = {tom_tat['r2_nho_nhat']:.4f} | "
          f"{len(tong_hop)}/{tom_tat['n_phep_chia_khai_bao']} phép chia trên đĩa")
    return tom_tat


def doc_tong_hop_tren_dia(thu_muc: Path, van_tay: Dict) -> Dict[str, Dict]:
    """Mọi tong_hop.json của cấu hình. Bản lệch vân tay bị bỏ, không nạp."""
    ra = {}
    vt = _sach_nan(van_tay)
    for f in sorted(thu_muc.glob("*/tong_hop.json")):
        d = _doc_json(f)
        if d is None:
            continue
        # bản ổn định HOẶC tham khảo mang vân tay -> phải khớp; bản cũ không vân tay (bỏ trống trước 25/09) vẫn nhận
        if (d.get("trang_thai") == "on_dinh" or "van_tay" in d) and d.get("van_tay") != vt:
            continue
        ra[d["phep_chia"]] = d
    return ra


def tinh_chi_so(nhanh: str, tong_hop: Dict) -> Dict:
    """Hai chỉ số công bố, tính đúng như báo cáo mô tả.

    Thực dụng là trung bình KHÔNG trọng số trên nhóm giữ chất mới. Nhỏ nhất là
    cực tiểu trên nhóm tổng quát hoá, gồm cả phân tầng Tanimoto. Chỉ phép chia
    ổn định mới được tính, và danh sách phép chia bị loại được ghi kèm để báo
    cáo in cạnh con số.
    """
    nhom = nhom_chi_so(nhanh)

    def on_dinh(ten):
        v = tong_hop.get(ten)
        return (isinstance(v, dict) and v.get("trang_thai") == "on_dinh"
                and v["n_hat_giong"] >= N_HAT_GIONG_TOI_THIEU
                and v["n_test_trung_binh"] >= N_TEST_TOI_THIEU
                and v.get("r2_trung_binh") is not None
                and math.isfinite(v["r2_trung_binh"]))

    td = [tong_hop[t]["r2_trung_binh"] for t in nhom["thuc_dung"] if on_dinh(t)]
    w = [tong_hop[t]["n_test_trung_binh"] for t in nhom["thuc_dung"] if on_dinh(t)]
    tq = [tong_hop[t]["r2_trung_binh"] for t in nhom["tong_quat"] if on_dinh(t)]
    bi_loai = [t for t in nhom["tong_quat"] if not on_dinh(t)]
    return {
        "r2_thuc_dung": float(np.mean(td)) if td else float("nan"),
        # Hai chỉ số phụ, công bố CẠNH chỉ số chính (09/09/2026): trung bình
        # không trọng số nhạy với phép chia nhỏ, bỏ một phép chia có thể đổi
        # 0,1. Trung vị và trung bình trọng số theo n_test cho thấy độ bền.
        "r2_thuc_dung_trung_vi": float(np.median(td)) if td else float("nan"),
        "r2_thuc_dung_trong_so_n_test": float(np.average(td, weights=w)) if td else float("nan"),
        "n_phep_chia_thuc_dung": len(td),
        "r2_nho_nhat": float(np.min(tq)) if tq else float("nan"),
        "n_phep_chia_tong_quat": len(tq),
        "phep_chia_bi_loai_hoac_chua_chay": bi_loai,
    }
