# -*- coding: utf-8 -*-
"""Dựng ma trận đặc trưng NHANH cho Sàng lọc, tương đương từng số với `des_mpl_modeling.build_feature_matrix` (17/12/2026,
web DES-Agent, results/kho_toan_cau_web_1712/SO_GHI.md). Tác giả: Nguyễn Bảo An.

Vì sao: trên kho ba tầng, dựng đặc trưng theo từng dòng chiếm khoảng 75 % thời gian một lượt dự đoán (hàm gốc dựng lại vân tay Morgan,
mô tả tử RDKit của từng SMILES ở MỖI lần gọi, rồi ghép từng dòng bằng vòng lặp Python và `np.concatenate`).
Cách làm: (1) kết quả theo TỪNG CHẤT (vân tay, mô tả tử, cờ nguyên tử) tính bằng đúng các hàm gốc rồi NHỚ giữa các lần gọi;
(2) ghép mọi dòng cùng lúc bằng phép toán mảng, theo đúng thứ tự phép tính float32 của hàm gốc.
Chỉ nhận hệ HAI cấu tử (smiles3 trống ở mọi dòng); không thì trả None để người gọi dùng hàm gốc. `bo_khoi_van_tay=True` bỏ sáu khối
vân tay đầu ma trận, đúng `X[:, 6 * n_bits:]` của nền chỉ mô tả tử (`dac_trung.dung_dac_trung`, `chi_rdkit`).
Kiểm số khớp tuyệt đối với hàm gốc: `results/kho_toan_cau_web_1712/kiem_dac_trung_nhanh.py`. Không thay đổi hàm gốc.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parents[2]
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from src.modeling_core import des_mpl_modeling as M  # noqa: E402

_NHO: Dict[tuple, tuple] = {}
_NHO_TOI_DA = 400_000
_KHONG_META = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)       # theo thứ tự META_KHOA, như dict `metas` của ô trống ở hàm gốc
META_KHOA = ("fragment_count", "has_metal", "is_multifragment", "is_zwitterion", "is_quaternary_ammonium", "is_salt_like",
             "formal_charge_abs")


def _chat(smiles: str, n_bits: int, radius: int) -> tuple:
    """(vân tay uint8 hoặc None, mô tả tử float32, meta tuple, là ion theo dấu +/-) của một SMILES, bằng đúng các hàm gốc."""
    k = (smiles, n_bits, radius)
    r = _NHO.get(k)
    if r is None:
        if len(_NHO) >= _NHO_TOI_DA:
            _NHO.clear()
        mol, meta = M._select_feature_mol(smiles)
        m = tuple(float(meta[x]) for x in META_KHOA)
        if mol is None:
            r = (None, np.zeros(len(M.DESCRIPTOR_NAMES), dtype=np.float32), m, M.is_ionic_smiles(smiles))
        else:
            fp = M.build_fingerprint(mol, fingerprint_type="morgan", n_bits=n_bits, radius=radius)
            arr = M._fingerprint_to_array(fp, n_bits).astype(np.uint8)
            r = (arr, M.compute_rdkit_descriptor_vector(smiles), m, M.is_ionic_smiles(smiles))
        _NHO[k] = r
    return r


def _sach(v) -> str:
    return "" if pd.isna(v) or not str(v).strip() else str(v).strip()


def _f32(*x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def dung(df: pd.DataFrame, n_bits: int, radius: int, co_rdkit: bool, nang_cao: bool, bo_khoi_van_tay: bool) -> Optional[np.ndarray]:
    """Ma trận đặc trưng như `build_feature_matrix(df, n_bits, radius, include_rdkit_descriptors=co_rdkit,
    include_advanced_mixture_features=nang_cao, include_role_aware=True)` (rồi bỏ 6 khối vân tay nếu bo_khoi_van_tay); None nếu không áp dụng."""
    n = len(df)
    s = [[_sach(v) for v in df[c].tolist()] for c in ("smiles1", "smiles2", "smiles3")]
    if any(s[2]) or n == 0:
        return None
    ten = [["" if pd.isna(v) else str(v).strip() for v in df[c].tolist()]
           for c in ("component1_canonical", "component2_canonical", "component3_canonical")]
    nd = len(M.DESCRIPTOR_NAMES)
    F, D, MT, ION, SV = [], [], [], [], []
    for j in range(3):
        duy = {}
        for v in s[j]:
            if v not in duy:
                duy[v] = len(duy)
        ds = list(duy)
        rec = [(_chat(v, n_bits, radius) if v else (None, np.zeros(nd, dtype=np.float32), _KHONG_META, False)) for v in ds]
        inv = np.fromiter((duy[v] for v in s[j]), dtype=np.int64, count=n)
        fu = np.stack([r[0] if r[0] is not None else np.zeros(n_bits, dtype=np.uint8) for r in rec])
        F.append(fu[inv])
        D.append(np.stack([r[1] for r in rec])[inv])
        MT.append(np.array([r[2] for r in rec], dtype=np.float64)[inv])
        ION.append(np.array([1.0 if (r[3] and v) else 0.0 for r, v in zip(rec, ds)], dtype=np.float32)[inv])
        SV.append(np.fromiter((1 if r[0] is not None else 0 for r in rec), dtype=np.int8, count=len(rec))[inv])
    x = df[["x1", "x2", "x3"]].to_numpy(dtype=np.float64).astype(np.float32)
    fr = [x[:, 0], x[:, 1], x[:, 2]]
    temp = df["temperature_k"].to_numpy(dtype=np.float64)
    ncomp = df["num_components"].to_numpy(dtype=np.int64)
    f32 = np.float32
    parts: List[np.ndarray] = []      # sáu khối vân tay ghi THẲNG vào ma trận kết quả ở cuối hàm (đỡ ~2 GB đỉnh RAM mỗi mảnh 20.000 dòng)
    d = D
    desc_mix = d[0] * fr[0][:, None] + d[1] * fr[1][:, None] + d[2] * fr[2][:, None]
    if co_rdkit:
        parts += [d[0], d[1], d[2], desc_mix]
    sc = np.column_stack([temp.astype(f32), fr[0], fr[1], fr[2], (ncomp == 2).astype(f32), (ncomp == 3).astype(f32)]).astype(f32)

    # vai trò thành phần (đúng classify_component_role, theo từng cặp (tên, SMILES) duy nhất)
    rn = M.ROLE_NAMES
    vai = []
    cache_vai: Dict[tuple, str] = {}
    for j in range(3):
        col = []
        for i in range(n):
            nm, sm = ten[j][i], s[j][i]
            if not (nm or sm):
                col.append("")
                continue
            k = (nm, sm, tuple(MT[j][i]))
            if k not in cache_vai:
                cache_vai[k] = M.classify_component_role(nm, sm, dict(zip(META_KHOA, MT[j][i].tolist())))
            col.append(cache_vai[k])
        vai.append(col)
    onehot = np.column_stack([np.fromiter((1.0 if vai[j][i] == r else 0.0 for i in range(n)), dtype=np.float64, count=n)
                              for j in range(3) for r in rn]).astype(f32)
    role_fr = []
    for r in rn:
        acc = np.zeros(n, dtype=f32)
        for j in range(3):
            m = np.fromiter((vai[j][i] == r for i in range(n)), dtype=bool, count=n)
            acc = np.where(m, acc + fr[j], acc).astype(f32)
        role_fr.append(acc.astype(np.float64).astype(f32))
    role_fr = np.column_stack(role_fr).astype(f32)
    idx_vai = {r: k for k, r in enumerate(rn)}
    pv = np.zeros((n, len(M.ROLE_PAIR_NAMES)), dtype=np.float64)
    ten_cap = {nm: k for k, nm in enumerate(M.ROLE_PAIR_NAMES)}
    for i_, j_ in ((0, 1), (0, 2), (1, 2)):
        prod = (fr[i_] * fr[j_]).astype(np.float64)
        for i in range(n):
            ri, rj = vai[i_][i], vai[j_][i]
            if not ri or not rj:
                continue
            pv[i, ten_cap["__".join(sorted([ri, rj], key=rn.index))]] += prod[i]
    pair_role = pv.astype(f32)
    sc = np.concatenate([sc, onehot, role_fr, pair_role], axis=1)
    parts.append(sc)

    if nang_cao:
        ten_nuoc = np.column_stack([np.fromiter((1.0 if ten[j][i].lower() == "water" else 0.0 for i in range(n)), dtype=np.float64, count=n)
                                    for j in range(3)]).astype(f32)
        has_water = ten_nuoc.max(axis=1).astype(np.float64)
        fr_m = np.column_stack(fr)

        def dot3(flags: np.ndarray) -> np.ndarray:          # np.dot(cờ float32, phần mol float32) từng dòng, như hàm gốc
            return (flags[:, 0] * fr_m[:, 0] + flags[:, 1] * fr_m[:, 1] + flags[:, 2] * fr_m[:, 2]).astype(f32).astype(np.float64)

        water_fraction = dot3(ten_nuoc)
        ion = np.column_stack(ION).astype(f32)
        salt = np.column_stack([MT[j][:, 5] for j in range(3)]).astype(f32)
        metal = np.column_stack([MT[j][:, 1] for j in range(3)]).astype(f32)
        multi = np.column_stack([MT[j][:, 2] for j in range(3)]).astype(f32)
        zwit = np.column_stack([MT[j][:, 3] for j in range(3)]).astype(f32)
        quat = np.column_stack([MT[j][:, 4] for j in range(3)]).astype(f32)
        ion_cnt = ion.sum(axis=1).astype(np.float64)
        ion_frac = dot3(ion)
        multi_cnt = multi.sum(axis=1).astype(np.float64)
        multi_frac = dot3(multi)
        metal_cnt = metal.sum(axis=1).astype(np.float64)
        metal_frac = dot3(metal)
        any_metal = (metal_cnt > 0).astype(np.float64)
        any_salt = (salt.sum(axis=1) > 0).astype(np.float64)
        any_multi = (multi_cnt > 0).astype(np.float64)
        tot_charge = (MT[0][:, 6] + MT[1][:, 6] + MT[2][:, 6])

        def tanimoto(a: int, b: int) -> np.ndarray:
            ca, cb = F[a].astype(np.int32), F[b].astype(np.int32)
            c = (ca & cb).sum(axis=1).astype(np.float64)
            u = ca.sum(axis=1) + cb.sum(axis=1) - c
            ok = (SV[a] == 1) & (SV[b] == 1) & (u > 0)
            return np.where(ok, c / np.where(u > 0, u, 1), 0.0)

        sim12, sim13, sim23 = tanimoto(0, 1), tanimoto(0, 2), tanimoto(1, 2)
        g = lambda a, b, k: (d[a][:, k] * d[b][:, k + 0])      # noqa: E731
        bal12 = (d[0][:, 4] * d[1][:, 3] + d[1][:, 4] * d[0][:, 3]).astype(np.float64)
        bal13 = (d[0][:, 4] * d[2][:, 3] + d[2][:, 4] * d[0][:, 3]).astype(np.float64)
        bal23 = (d[1][:, 4] * d[2][:, 3] + d[2][:, 4] * d[1][:, 3]).astype(np.float64)
        del g
        absd = lambda k: np.abs(d[0][:, k] - d[1][:, k]).astype(np.float64)        # noqa: E731
        mix = desc_mix.astype(np.float64)
        mx = lambda k: np.maximum(np.maximum(d[0][:, k], d[1][:, k]), d[2][:, k]).astype(np.float64)    # noqa: E731
        mn = lambda k: np.minimum(np.minimum(d[0][:, k], d[1][:, k]), d[2][:, k]).astype(np.float64)    # noqa: E731
        gap = lambda a, b, fa, fb: (np.abs(d[a][:, 1] - d[b][:, 1]) * (fr[fa] + fr[fb])).astype(np.float64)   # noqa: E731
        p12, p13, p23 = [(fr[a] * fr[b]).astype(np.float64) for a, b in ((0, 1), (0, 2), (1, 2))]
        n2, n3 = (ncomp == 2), (ncomp == 3)
        cols = [has_water, water_fraction, ion_cnt, ion_frac, ion[:, 0], ion[:, 1], ion[:, 2], salt[:, 0], salt[:, 1], salt[:, 2],
                metal[:, 0], metal[:, 1], metal[:, 2], multi[:, 0], multi[:, 1], multi[:, 2], zwit[:, 0], zwit[:, 1], zwit[:, 2],
                quat[:, 0], quat[:, 1], quat[:, 2], multi_cnt, multi_frac, metal_cnt, metal_frac, any_metal, any_salt, any_multi,
                tot_charge, sim12, sim13, sim23, bal12, bal13, bal23]
        for k in range(4):       # khối lượng mol, logP, TPSA, HBD, HBA: tổng theo phần mol, lớn nhất, nhỏ nhất, khoảng
            pass
        for k in (0, 1, 2, 3, 4):
            mxk, mnk = mx(k), mn(k)
            cols += [mix[:, k], mxk, mnk, mxk - mnk]
        cols += [absd(0), absd(1), absd(2), absd(3), absd(4), gap(0, 1, 0, 1), gap(0, 2, 0, 2), gap(1, 2, 1, 2),
                 mix[:, 0], mix[:, 1], mix[:, 2], mix[:, 3], mix[:, 4], p12, p13, p23,
                 temp * water_fraction, temp * ion_frac,
                 (n2 & (has_water == 0.0)).astype(np.float64), (n3 & (has_water == 1.0)).astype(np.float64),
                 (n3 & (has_water == 0.0)).astype(np.float64)]
        parts.append(np.column_stack(cols).astype(f32))
    # Ghép: cấp phát một lần, ghi từng khối vào chỗ; phép tính float32 giữ đúng thứ tự của hàm gốc (sửa 17/12 tối sau MemoryError).
    nb6 = 0 if bo_khoi_van_tay else 6 * n_bits
    out = np.empty((n, nb6 + sum(p.shape[1] for p in parts)), dtype=f32)
    if not bo_khoi_van_tay:
        b = [out[:, k * n_bits:(k + 1) * n_bits] for k in range(6)]
        for j in range(3):
            b[j][...] = F[j]                                   # uint8 0/1 → float32, như a.astype(f32)
        tam = np.empty((n, n_bits), dtype=f32)
        np.multiply(b[0], fr[0][:, None], out=b[3])            # fp_mix = (fp0·x1 + fp1·x2) + fp2·x3
        np.multiply(b[1], fr[1][:, None], out=tam)
        b[3] += tam
        np.multiply(b[2], fr[2][:, None], out=tam)
        b[3] += tam
        np.maximum(b[0], b[1], out=b[4])                       # fp_or
        np.maximum(b[4], b[2], out=b[4])
        np.greater(b[0], 0, out=tam)                           # fp_count = (fp0>0) + (fp1>0) + (fp2>0)
        b[5][...] = tam
        np.greater(b[1], 0, out=tam)
        b[5] += tam
        np.greater(b[2], 0, out=tam)
        b[5] += tam
        del tam, b
    c0 = nb6
    for p in parts:
        out[:, c0:c0 + p.shape[1]] = p
        c0 += p.shape[1]
    return out
