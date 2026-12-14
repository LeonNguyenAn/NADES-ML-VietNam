# -*- coding: utf-8 -*-
"""Huấn luyện và chấm điểm, MỘT bản dùng chung cho cả bốn nhánh.

VÌ SAO CÓ FILE NÀY
------------------
Quy trình cũ để mỗi script tự gọi thư viện, và cả mười hai cấu hình tăng cường
gradient của mỗi nhánh đều truyền CHÍNH TẬP KIỂM TRA vào làm tập theo dõi để
dừng sớm:

    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)])        # XGBoost
    model.fit(X_train, y_train, eval_set=(X_test, y_test),
              use_best_model=True)                        # CatBoost

Số vòng lặp vì thế được chọn bằng chính tập đem đi báo cáo, nên bốn chỉ số đầu
bảng đều là ước lượng chệch LÊN. Bản này tách một tập theo dõi riêng từ tập
huấn luyện. Tập kiểm tra không hề được mô hình nhìn thấy trong lúc huấn luyện:
các hàm huấn luyện KHÔNG nhận X_te làm đối số.

TÁCH THEO HỆ, KHÔNG THEO DÒNG (vá vòng rà thứ hai, 08/09/2026)
--------------------------------------------------------------
Bản đầu tách tập theo dõi bằng train_test_split theo dòng. Với CO₂ mỗi hệ có
hàng chục điểm áp suất nên 96 phần trăm dòng theo dõi trùng isotherm với phần
học, loss cứ giảm mãi và CatBoost dừng ở vòng 1.497 trên 1.500, tức không hề
dừng sớm. Số vòng khi đó được chọn trên bài toán nội suy áp suất, trong khi tập
kiểm tra là chất mới. Nay tách bằng GroupShuffleSplit theo nhóm HỆ (bộ cấu tử),
cùng hạt giống, để tập theo dõi cũng là hệ chưa thấy.

Rừng ngẫu nhiên không dừng sớm nên dùng trọn tập huấn luyện. Hệ quả: hai họ
tăng cường gradient học trên phần còn lại sau khi cắt tập theo dõi (đo 27/09: tập theo dõi 6–27 % số dòng
học, trung vị 12–15 % tuỳ nhánh) còn rừng học trên 100 phần trăm. Đây là bất đối xứng đã biết, khai trong báo cáo.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.training_v2.cau_hinh import TY_LE_THEO_DOI


def tach_tap_theo_doi(X: np.ndarray, y: np.ndarray, seed: int,
                      nhom: Optional[np.ndarray] = None,
                      ty_le: float = TY_LE_THEO_DOI,
                      theo_doi_duoc: Optional[np.ndarray] = None):
    """Tách tập theo dõi TỪ TẬP HUẤN LUYỆN, không đụng tới tập kiểm tra.

    Có nhãn nhóm thì tách theo nhóm, cả nhóm nằm trọn một bên. Trả thêm tỉ lệ
    dòng theo dõi có nhóm trùng với phần học, để ghi vào kết quả và kiểm được.

    ⭐ 24/09/2026 `theo_doi_duoc`: mặt nạ dòng ĐƯỢC PHÉP vào tập theo dõi. Nhánh η/σ dùng
    IL làm dữ liệu huấn luyện PHỤ; dừng sớm phải chọn vòng tốt nhất cho NADES, nên tập
    theo dõi chỉ cắt từ dòng NADES, còn dòng IL LUÔN nằm ở phần học.
    """
    if theo_doi_duoc is not None and not np.asarray(theo_doi_duoc).all():
        duoc = np.where(np.asarray(theo_doi_duoc, bool))[0]
        khong = np.where(~np.asarray(theo_doi_duoc, bool))[0]
        # ⚠ 27/09/2026 (soát mã 4 nhánh, G1): dòng chỉ-học (nhiệt độ giả định, dung dịch nước) có thể cùng HỆ với dòng NADES —
        #   ChCl+EG+nước có 423 dòng NADES và 3 dòng T giả định. Bản cũ cho dòng NADES của hệ ấy vào tập theo dõi trong khi dòng
        #   chỉ-học cùng hệ nằm ở phần học -> tập theo dõi KHÔNG còn là hệ chưa thấy (η 90/106, σ 48/99 lượt). Nay hệ nào có dòng
        #   chỉ-học thì toàn bộ hệ ấy ở phần học.
        if nhom is not None and len(khong):
            duoc = duoc[~np.isin(nhom[duoc], np.unique(nhom[khong]))]
        if len(duoc) < 20 or nhom is None or len(np.unique(nhom[duoc])) < 5:
            return X, y, None, None, {"tach": "khong", "ly_do": "it_dong_duoc_theo_doi"}
        gss = GroupShuffleSplit(n_splits=1, test_size=ty_le, random_state=seed)
        a, v = next(gss.split(X[duoc], y[duoc], groups=nhom[duoc]))
        i_vl = duoc[v]
        i_tr = np.setdiff1d(np.arange(len(y)), i_vl)
        trung = float(np.isin(nhom[i_vl], nhom[i_tr]).mean())
        return (X[i_tr], y[i_tr], X[i_vl], y[i_vl],
                {"tach": "theo_he_chi_nades", "n_nhom_theo_doi": int(len(np.unique(nhom[i_vl]))),
                 "n_hoc_phu_khong_theo_doi": int(len(khong)),
                 "ty_le_theo_doi_trung_he_voi_hoc": round(trung, 4)})
    if len(y) < 20:
        return X, y, None, None, {"tach": "khong", "ly_do": "duoi_20_dong"}
    if nhom is not None and len(np.unique(nhom)) >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=ty_le, random_state=seed)
        i_tr, i_vl = next(gss.split(X, y, groups=nhom))
        trung = float(np.isin(nhom[i_vl], nhom[i_tr]).mean())
        return (X[i_tr], y[i_tr], X[i_vl], y[i_vl],
                {"tach": "theo_he", "n_nhom_theo_doi": int(len(np.unique(nhom[i_vl]))),
                 "ty_le_theo_doi_trung_he_voi_hoc": round(trung, 4)})
    X_tr, X_vl, y_tr, y_vl = train_test_split(X, y, test_size=ty_le, random_state=seed)
    return X_tr, y_tr, X_vl, y_vl, {"tach": "theo_dong"}


def cham_diem(y_that: np.ndarray, y_du_doan: np.ndarray) -> Dict[str, float]:
    """Ba chỉ số hồi quy trên thang đã biến đổi của nhánh."""
    return {
        "r2": float(r2_score(y_that, y_du_doan)),
        "rmse": float(np.sqrt(mean_squared_error(y_that, y_du_doan))),
        "mae": float(mean_absolute_error(y_that, y_du_doan)),
    }


def _so_nguyen(v, mac_dinh: int = -1) -> int:
    """Ép về int, None hay giá trị lạ thì trả mặc định. Vòng 0 là hợp lệ."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return mac_dinh


# ---------------------------------------------------------------------------
def huan_luyen_xgboost(X_tr, y_tr, seed: int, tham_so: Dict,
                       nhom=None, theo_doi_duoc=None) -> Tuple[object, Dict]:
    """XGBoost, dừng sớm trên tập theo dõi tách theo hệ từ tập huấn luyện."""
    from xgboost import XGBRegressor
    ts = dict(tham_so)
    dung_som = ts.pop("early_stopping_rounds", None)
    X_a, y_a, X_vl, y_vl, cach = tach_tap_theo_doi(X_tr, y_tr, seed, nhom,
                                                   theo_doi_duoc=theo_doi_duoc)
    if dung_som and X_vl is not None:
        mo_hinh = XGBRegressor(**ts, random_state=seed,
                               early_stopping_rounds=dung_som)
        mo_hinh.fit(X_a, y_a, eval_set=[(X_vl, y_vl)], verbose=False)
        ghi_chu = {"dung_som": True, "n_hoc": int(len(y_a)), "n_theo_doi": int(len(y_vl)),
                   "vong_tot_nhat": _so_nguyen(getattr(mo_hinh, "best_iteration", None)),
                   **cach}
    else:
        mo_hinh = XGBRegressor(**ts, random_state=seed)
        mo_hinh.fit(X_tr, y_tr, verbose=False)
        ghi_chu = {"dung_som": False, "n_hoc": int(len(y_tr)), "n_theo_doi": 0, **cach}
    return mo_hinh, ghi_chu


def huan_luyen_catboost(X_tr, y_tr, seed: int, tham_so: Dict,
                        nhom=None, theo_doi_duoc=None) -> Tuple[object, Dict]:
    """CatBoost, use_best_model trên tập theo dõi tách theo hệ, KHÔNG phải tập kiểm tra."""
    from catboost import CatBoostRegressor
    ts = dict(tham_so)
    X_a, y_a, X_vl, y_vl, cach = tach_tap_theo_doi(X_tr, y_tr, seed, nhom,
                                                   theo_doi_duoc=theo_doi_duoc)
    if X_vl is not None:
        mo_hinh = CatBoostRegressor(**ts, random_seed=seed, verbose=0)
        mo_hinh.fit(X_a, y_a, eval_set=(X_vl, y_vl), use_best_model=True)
        ghi_chu = {"dung_som": True, "n_hoc": int(len(y_a)), "n_theo_doi": int(len(y_vl)),
                   "vong_tot_nhat": _so_nguyen(mo_hinh.get_best_iteration()), **cach}
    else:
        ts.pop("early_stopping_rounds", None)
        mo_hinh = CatBoostRegressor(**ts, random_seed=seed, verbose=0)
        mo_hinh.fit(X_tr, y_tr)
        ghi_chu = {"dung_som": False, "n_hoc": int(len(y_tr)), "n_theo_doi": 0, **cach}
    return mo_hinh, ghi_chu


def huan_luyen_rung_ngau_nhien(X_tr, y_tr, seed: int, tham_so: Dict,
                               nhom=None, theo_doi_duoc=None) -> Tuple[object, Dict]:
    """Rừng ngẫu nhiên, không dừng sớm nên học trên trọn tập huấn luyện."""
    from sklearn.ensemble import RandomForestRegressor
    mo_hinh = RandomForestRegressor(**tham_so, random_state=seed)
    mo_hinh.fit(X_tr, y_tr)
    return mo_hinh, {"dung_som": False, "n_hoc": int(len(y_tr)), "n_theo_doi": 0,
                     "tach": "khong"}


BANG_THUAT_TOAN = {
    "xgb": huan_luyen_xgboost,
    "catboost": huan_luyen_catboost,
    "rf": huan_luyen_rung_ngau_nhien,
}


def huan_luyen_va_cham(thuat_toan: str, X_tr, y_tr, X_te, y_te,
                       seed: int, tham_so: Dict, nhom_tr=None, theo_doi_duoc=None) -> Dict:
    """Huấn luyện một mô hình rồi chấm trên tập kiểm tra chưa từng nhìn thấy.

    nhom_tr là nhãn hệ của từng dòng huấn luyện, dùng để tách tập theo dõi.
    Trả về cả dự đoán trên tập kiểm tra, để bộ báo cáo tính khoảng tin cậy
    bootstrap mà không phải huấn luyện lại.
    """
    ham = BANG_THUAT_TOAN[thuat_toan]
    mo_hinh, ghi_chu = ham(X_tr, y_tr, seed, tham_so, nhom_tr, theo_doi_duoc)
    y_te_du_doan = mo_hinh.predict(X_te)
    return {
        "train": cham_diem(y_tr, mo_hinh.predict(X_tr)),
        "test": cham_diem(y_te, y_te_du_doan),
        "ghi_chu_huan_luyen": ghi_chu,
        "du_doan_test": {"y_that": [round(float(v), 6) for v in y_te],
                         "y_du_doan": [round(float(v), 6) for v in y_te_du_doan]},
        "_mo_hinh": mo_hinh,
    }
