# -*- coding: utf-8 -*-
"""Khối đặc trưng Tm / ΔHfus của cấu tử tinh khiết — CHỈ nhánh bật `them_tm_hm` (Tₑ).

Tách khỏi `dac_trung.py` ngày 27/09/2026. Vì sao tách: `dac_trung.py` nằm trong
`engine.FILE_MA_THEO_DOI`, băm nguyên văn cho CẢ BỐN nhánh, nên mỗi lần sửa khối này
thì kết quả CO₂, η, σ cũng mất hiệu lực oan dù đặc trưng của chúng không đổi. Nay
`engine._bam_khai_bao_chung` băm NGUYÊN VĂN tệp này chỉ cho nhánh bật `them_tm_hm`
(cùng cách với định nghĩa IL và bảng `BANG_TM_HM.csv`).

Ý mượn từ **Escobedo-Monge 2026** (`10.1021/acs.iecr.6c00222`): đặc trưng `Tm_HBA`,
`Tm_HBD`, `Hm_HBA`, `Hm_HBD` là tính chất của CẤU TỬ TINH KHIẾT, không phải điều kiện đo.

Bố cục, 15 cột (`TEN_COT`):

```
3 × (Tm, cờ có Tm, ΔHfus, cờ có ΔHfus)                                   = 12
Tm trung bình theo x, ΔHfus trung bình theo x, tỉ lệ phần mol có Tm      =  3
```

⚠⚠ Sửa 27/09/2026 (Leon chọn phương án C). Bản 15/09 có hai lỗi thiết kế:
  1. Khi chỉ MỘT cấu tử có Tm, "Tm trung bình" = Σxᵢ·Tmᵢ / Σxᵢ lấy trên phần ĐÃ BIẾT,
     tức bằng Tm của riêng cấu tử đó — 796 dòng Tₑ trông như có đủ số (ChCl + chất
     chưa biết Tm ra 597 K, như ChCl tinh khiết). Nay trung bình CHỈ tính khi MỌI cấu
     tử có mặt (x > 0) đều có số; thiếu một là 0, và cột `ty_le_x_co_Tm` nói phần
     thành phần đã biết.
  2. Bảng đòi CẢ Tm lẫn ΔHfus, nên chất biết Tm mà thiếu ΔHfus bị bỏ hẳn. Nay hai cờ
     tách riêng; bảng nhận dòng có Tm mà ΔHfus trống.

⚠ Tm là HẰNG SỐ THEO CHẤT. Với phép chia GIỮ CHẤT thì không rò rỉ (Tm của chất chưa
thấy chỉ là một mô tả tử); với phép chia giữ CẶP/ngẫu nhiên thì nó giúp "nhận mặt"
chất. Đọc ΔR² RIÊNG theo từng họ phép chia.

⚠ Ô thiếu điền 0 kèm cờ 0, KHÔNG điền trung bình và KHÔNG điền ước lượng đóng góp
nhóm: trung bình hay ước lượng đều giả vờ là số đo.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

F_BANG = Path(__file__).resolve().parents[2] / "data" / "training_v2" / "BANG_TM_HM.csv"

TEN_COT = ([t % i for i in (1, 2, 3)
            for t in ("Tm_cau_tu%d", "co_Tm_cau_tu%d", "dHfus_cau_tu%d", "co_dHfus_cau_tu%d")]
           + ["Tm_trung_binh_theo_x", "dHfus_trung_binh_theo_x", "ty_le_x_co_Tm"])
# thứ tự cột phải khớp đúng TEN_COT: cấu tử i chiếm 4 cột bắt đầu từ 4·(i−1)
assert len(TEN_COT) == 15

_BANG = None
_NHO_IK = {}


def _so(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def bang_tm_hm():
    """{khoá -> (Tm[K] hoặc None, ΔHfus[kJ/mol] hoặc None)}. Khoá là InChIKey14 hoặc
    InChIKey ĐẦY ĐỦ (mục như DL-menthol trùng khoá 14 với L-menthol)."""
    global _BANG
    if _BANG is None:
        if not F_BANG.exists():
            raise SystemExit("thiếu %s" % F_BANG)
        d = pd.read_csv(F_BANG)
        _BANG = {}
        for k, a, b in zip(d["inchikey14"], d["tm_k"], d["hm_kj_mol"]):
            tm, hm = _so(a), _so(b)
            if tm is None and hm is None:
                continue
            if tm is not None and not (120.0 <= tm <= 700.0):
                raise SystemExit("BANG_TM_HM: Tm %s K ngoài dải hợp lý ở %s" % (tm, k))
            # trần 300: triglyceride mạch dài có ΔHfus ~200 kJ/mol (tristearin 228, ejpb.2019.10.012)
            if hm is not None and not (1.0 <= hm <= 300.0):
                raise SystemExit("BANG_TM_HM: ΔHfus %s kJ/mol ngoài dải hợp lý ở %s" % (hm, k))
            _BANG[str(k)] = (tm, hm)
    return _BANG


def ik_day_du(s):
    """InChIKey đầy đủ của một SMILES (nhớ đệm); None nếu trống/hỏng."""
    if not isinstance(s, str) or not s:
        return None
    if s not in _NHO_IK:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        _NHO_IK[s] = Chem.MolToInchiKey(m) if m is not None else None
    return _NHO_IK[s]


def khoi_tm_hm(df: pd.DataFrame) -> np.ndarray:
    """Ma trận (n, 15) theo `TEN_COT`."""
    bang = bang_tm_hm()
    n = len(df)
    ra = np.zeros((n, len(TEN_COT)), np.float32)
    x_co_mat = np.zeros(n)            # Σ x của cấu tử có mặt
    x_co_tm = np.zeros(n)             # Σ x của cấu tử có mặt VÀ có Tm
    x_co_hm = np.zeros(n)
    tong_t = np.zeros(n)
    tong_h = np.zeros(n)
    for i, (cot_k, cot_x) in enumerate((("id_vai_tro_1", "x1"), ("id_vai_tro_2", "x2"),
                                        ("id_vai_tro_3", "x3"))):
        if cot_k not in df.columns:
            continue
        k = df[cot_k].astype(str).values
        x = (pd.to_numeric(df[cot_x], errors="coerce").fillna(0.0).values
             if cot_x in df.columns else np.zeros(n))
        cs = "smiles%d" % (i + 1)
        kd = (df[cs].map(ik_day_du).values if cs in df.columns else [None] * n)
        for j in range(n):
            if x[j] > 0:
                x_co_mat[j] += x[j]
            v = bang.get(kd[j]) if kd[j] else None       # khoá đầy đủ TRƯỚC, rồi khoá 14
            if v is None:
                v = bang.get(k[j])
            if v is None:
                continue
            tm, hm = v
            if tm is not None:
                ra[j, 4 * i], ra[j, 4 * i + 1] = tm, 1.0
                if x[j] > 0:
                    x_co_tm[j] += x[j]
                    tong_t[j] += x[j] * tm
            if hm is not None:
                ra[j, 4 * i + 2], ra[j, 4 * i + 3] = hm, 1.0
                if x[j] > 0:
                    x_co_hm[j] += x[j]
                    tong_h[j] += x[j] * hm
    co = x_co_mat > 1e-9
    du_tm = co & (np.abs(x_co_tm - x_co_mat) < 1e-9)
    du_hm = co & (np.abs(x_co_hm - x_co_mat) < 1e-9)
    ra[du_tm, 12] = tong_t[du_tm] / x_co_mat[du_tm]
    ra[du_hm, 13] = tong_h[du_hm] / x_co_mat[du_hm]
    ra[co, 14] = x_co_tm[co] / x_co_mat[co]
    return ra
