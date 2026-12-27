# -*- coding: utf-8 -*-
"""Công cụ Tính chất - trả lời về MỘT hệ DES / NADES cụ thể. Là MÃ, không gọi LLM.

Các bước (đánh số như Hình 3 `HINH/3_luong_cong_cu_tinh_chat` và slide; thẻ [2] của CAC_TAC_TU_NADES_AGENT.md):
  ① định danh · ② phân loại NADES · ③ tra số đo · ④ gác miền · ⑤ Tₑ và đường lỏng (quét x → điểm cộng tinh)
  ⑥ hỗn hợp đã lỏng ở T hỏi? → η, σ, CO₂ chỉ khi lỏng, sát biên, chưa xác định vì thiếu Tm (kèm giả định hỗn hợp lỏng), hoặc đã có số đo của chính tính chất đó · ⑦ kiểm quy luật vật lý trên số dự đoán.
  Mọi dự đoán đổi ngược về đơn vị thường trước khi trả.
Mọi con số trả ra đều nằm trong dict kết quả → câu trả lời của LLM chỉ được chép số từ đây.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from nades_agent import bien_tm_du_doan as BT
from nades_agent import dinh_danh as DD
from nades_agent import dung_hang as DH
from nades_agent import goi_mo_hinh as GM
from nades_agent import kiem_vat_ly as VL
from nades_agent import mien_ap_dung as MA
from nades_agent import phan_loai as PL
from nades_agent import tra_so_do as TS

T_TE = 298.15            # cột nhiệt độ của nhánh Tₑ là hằng 298,15 K trong dữ liệu; phải giữ y hệt khi dự đoán
BIEN_TE_K_TAM = 10.0     # ⚠ TẠM: chỉ dùng khi MIEN_AP_DUNG.json chưa có bien_te_K (RMSE Tₑ ngoài mẫu của winner)


# 15/10/2026 (T10, lỗi N1): LLM đọc bien_K (26,9 K, RMSE ngoài mẫu của mô hình Tₑ) thành độ chênh giữa nhiệt độ hỏi và nhiệt độ
#   cộng tinh tại tỉ lệ hỏi (19 lượt của cấu hình a). Nay trang_thai_o_T_hoi ghi thẳng độ chênh và câu giải thích bien_K.
#   22/10/2026 (tác giả): câu dưới gọi Tₑ là "nhiệt độ cộng tinh tại tỉ lệ hỏi" thay tên cũ, nghĩa không đổi.
Y_NGHIA_BIEN = ("bien_K là sai số RMSE ngoài mẫu của mô hình Tₑ, chỉ dùng làm ngưỡng xếp trạng thái: nhiệt độ hỏi thấp hơn nhiệt độ "
                "cộng tinh tại tỉ lệ hỏi không quá bien_K thì gần ranh giới, thấp hơn quá bien_K thì có thể còn rắn. bien_K KHÔNG "
                "phải độ chênh giữa nhiệt độ hỏi và nhiệt độ cộng tinh tại tỉ lệ hỏi, độ chênh ghi ở T_hoa_long_tru_T_hoi_K (dương "
                "khi nhiệt độ hỏi thấp hơn)")


def bien_te_k(so_cau_tu_tm_du_doan: int = 0, co_dh: bool = False) -> float:
    """Biên lỏng (K) của cặp. 0 cấu tử mang Tₘ dự đoán: biên hiện hành (RMSE Tₑ ngoài mẫu, MIEN_AP_DUNG.json). Từ 1 (16/12/2026, tác giả
    duyệt thiết kế Tₘ dự đoán mục 5.4): biên riêng của BIEN_TE_TM_DU_DOAN.json; thiếu tệp thì báo lỗi, không tự đặt số."""
    if so_cau_tu_tm_du_doan:
        c = BT.chon(so_cau_tu_tm_du_doan, co_dh)
        if c is None:
            raise FileNotFoundError("thiếu %s: chưa có biên cho cặp dùng Tₘ dự đoán" % BT.F_BIEN)
        return float(c["bien_K"])
    hc = MA.hieu_chinh("te")
    return float(hc["bien_te_K"]) if hc and hc.get("bien_te_K") else BIEN_TE_K_TAM


def khoang_90_te_k(so_cau_tu_tm_du_doan: int, co_dh: bool, q90: Optional[float]) -> Optional[float]:
    """Nửa độ rộng khoảng dự đoán 90 % của Tₑ (K). 0 cấu tử mang Tₘ dự đoán: q90 theo độ giống như trước. Từ 1: lấy giá trị lớn hơn
    giữa q90 đó và khoảng 90 % đo trên phép thay Tₘ (16/12/2026)."""
    if not so_cau_tu_tm_du_doan:
        return q90
    c = BT.chon(so_cau_tu_tm_du_doan, co_dh)
    if c is None:
        raise FileNotFoundError("thiếu %s: chưa có khoảng 90 %% cho cặp dùng Tₘ dự đoán" % BT.F_BIEN)
    return max(q90 or 0.0, float(c["khoang_90_K"]))


def co_dh_cau_tu_tm_du_doan(ct: List[dict]) -> bool:
    """Khi đúng MỘT cấu tử mang Tₘ dự đoán: cấu tử đó có ΔHfus trong bảng Tₘ không (chọn biên mot_cau_tu_co_dh hay _khong_dh)."""
    return any(GM.nguon_tm_chat(c["inchikey"], c["inchikey14"]) == "du_doan" and _tm_hm(c)[1] is not None for c in ct)


def _khoang_90(nhanh: str, y_hoc: float, q90):
    """Khoảng dự đoán 90 % ở đơn vị thường: y ± q90 trên thang học rồi đổi ngược (η, σ, CO₂ thành khoảng lệch)."""
    if q90 is None:
        return None
    lo, hi = DH.doi_nguoc_don_vi(nhanh, np.array([y_hoc - q90, y_hoc + q90]))
    return [_ve_so(lo, 6), _ve_so(hi, 6)]
TEN_TC = {"te": "Nhiệt độ cộng tinh Tₑ",   # 07/10/2026: thuật ngữ chuẩn (data/training_v2/THUAT_NGU_VIET_LUAN_VAN.md), cùng tên với slide
          "visc": "Độ nhớt η", "cond": "Độ dẫn điện σ", "co2": "Độ tan CO₂"}


def _ve_so(v, n=4):
    return None if v is None else float(np.round(float(v), n))


def _du_doan_thuong(nhanh: str, ds_he: List[dict]):
    bang = DH.dung_bang(nhanh, ds_he)
    kq = GM.du_doan(nhanh, bang)
    return DH.doi_nguoc_don_vi(nhanh, kq["y"]), kq, bang


def _mo_ta_he(ct, x, T, P=None):
    return {"smiles": [c["smiles"] for c in ct], "ten": [c["ten"] for c in ct], "x": list(x), "T": T, "P": P}


def _tm_hm(c):
    from src.training_v2 import khoi_tm_hm as TM
    GM.bo_sung_tm_ung_vien()
    v = TM.bang_tm_hm().get(c["inchikey"]) or TM.bang_tm_hm().get(c["inchikey14"]) or (None, None)
    return v


def _nhanh_te(kho, x_kho, T_hoi):
    """Đường lỏng của CẶP khô, Tₑ tại tỉ lệ hỏi, điểm cộng tinh, kiểm vật lý, trạng thái ở T hỏi."""
    from src.modeling_core.suy_diem_eutectic import suy_eutectic
    ra = {"tinh_chat": TEN_TC["te"], "don_vi": "K"}
    he = _mo_ta_he(kho, x_kho, T_TE)
    bang = DH.dung_bang("te", [he])
    ra["so_do"] = TS.tra("te", bang)
    # Measurements are returned in model order; the liquidus curve follows the question order.
    ra["x1_ti_le_hoi"] = float(x_kho[0])
    if DH.dao_thu_tu("te", kho[0]["smiles"], kho[1]["smiles"]):
        for point in ra["so_do"].get("khop") or []:
            if point.get("x1") is not None:
                point["x1"] = round(1.0 - float(point["x1"]), 4)
    ra["mien"] = MA.kiem("te", bang, kho, PL.phan_loai_he(kho))
    if any(l.startswith(MA.LY_DO_THIEU_TM) for l in ra["mien"]["ly_do"]):
        # 08/10/2026 (đã duyệt): thiếu Tm → NGOÀI MIỀN, KHÔNG báo số Tₑ (thí nghiệm che Tm: R² âm, HAN_CHE C8). Trạng thái ở T hỏi
        # chỉ xét được khi có số đo; không có thì "khong_ro" và η, σ, CO₂ vẫn dự đoán kèm giả định hỗn hợp lỏng (tra_cuu_he ghi rõ).
        ra["khong_bao"] = ("thiếu nhiệt độ nóng chảy của cấu tử tinh khiết, mô hình Tₑ không dự đoán được (khi che Tm, mọi mô hình Tₑ "
                           "cho R² âm), nên không báo Tₑ dự đoán")
        if ra["so_do"]["co_so_do"]:
            t_long = ra["so_do"]["tom_tat"]["trung_vi"]
            tt = "long" if T_hoi >= t_long else ("gan_ranh_gioi" if T_hoi >= t_long - bien_te_k() else "co_the_ran")
            ra["nguon_T_hoa_long"] = "SO_DO"
            ra["trang_thai_o_T_hoi"] = {"T_hoi_K": T_hoi, "T_hoa_long_K": _ve_so(t_long, 2),
                                        "T_hoa_long_tru_T_hoi_K": _ve_so(t_long - T_hoi, 2), "trang_thai": tt, "bien_K": bien_te_k(),
                                        "y_nghia_bien_K": Y_NGHIA_BIEN, "ghi_chu": "theo SỐ ĐO; mô hình không dự đoán vì thiếu Tm"}
        else:
            ra["trang_thai_o_T_hoi"] = {"T_hoi_K": T_hoi, "T_hoa_long_K": None, "trang_thai": "khong_ro",
                                        "ghi_chu": "thiếu Tm và không có số đo: chưa xác định được hỗn hợp có lỏng ở nhiệt độ hỏi không"}
        return ra
    # 16/12/2026 (đã duyệt thiết kế Tₘ dự đoán mục 5.4, 5.5): cấu tử thiếu Tₘ thực nghiệm mà có Tₘ dự đoán thì dự đoán Tₑ, kèm loại
    #   Tₘ, nguồn Tₘ từng cấu tử (thứ tự câu hỏi), biên lỏng và khoảng 90 % riêng của cặp (BIEN_TE_TM_DU_DOAN.json)
    so_du = int(ra["mien"].get("so_cau_tu_tm_du_doan", 0))
    co_dh = co_dh_cau_tu_tm_du_doan(kho) if so_du == 1 else False
    ra["loai_tm"] = ra["mien"].get("loai_tm", "do")
    ra["nguon_tm"] = [GM.nguon_tm_chat(c["inchikey"], c["inchikey14"]) for c in kho]
    ra["cau_tu_tm_du_doan"] = list(ra["mien"].get("cau_tu_tm_du_doan", []))
    ra["bien_te_K"] = bien_te_k(so_du, co_dh)
    if so_du:                                   # R² của mô hình Tₑ khi thay Tₘ đo bằng Tₘ dự đoán, cho câu cảnh báo do mã dựng
        ra["r2_thuc_dung_tm"] = float(BT.chon(so_du, co_dh)["r2_thuc_dung"])
    luoi = np.round(np.arange(0.05, 0.9501, 0.01), 4)

    def ham(xs):
        y, _, _ = _du_doan_thuong("te", [_mo_ta_he(kho, [x, 1 - x], T_TE) for x in xs])
        return y
    y_hoi, kq, _ = _du_doan_thuong("te", [he])
    BIEN_TE_K = ra["bien_te_K"]
    eu = suy_eutectic(ham, 0.05, 0.95, 0.01)
    x_cong, t_cong = eu["duong_cong"]
    # Mô hình cây học thuộc các tỉ lệ nguyên hay đo (1:2 → 0,3333) nên đường cong có "hố hẹp" đúng tại đó mà
    # lưới bước 0,01 + làm trơn bỏ qua. Xét thêm các tỉ lệ nguyên (không làm trơn) và tỉ lệ hỏi; cực tiểu thật
    # lấy trên cả hai, và khai rõ khi nó rơi vào điểm tỉ lệ nguyên (đường cong không trơn).
    # KHÔNG làm tròn x: cây tách ở ngưỡng kiểu 0,33332, nên 0,3333 và 1/3 có thể cho hai dự đoán lệch nhau vài K
    x_nguyen = sorted({a / (a + b) for a in range(1, 7) for b in range(1, 7)} | {float(x_kho[0])})
    t_nguyen = ham(x_nguyen)
    j = int(np.argmin(t_nguyen))
    tai_ti_le_nguyen = bool(t_nguyen[j] < eu["te_eutectic"])
    # báo CẢ HAI cực tiểu: cực tiểu ở tỉ lệ nguyên có thể là "hố" do cây học thuộc tỉ lệ hay đo, kéo T_eu xuống
    hai_cuc_tieu = {"duong_quet_lam_tron": {"T_K": _ve_so(eu["te_eutectic"], 2), "x1": _ve_so(eu["x1_eutectic"], 3)},
                    "ti_le_nguyen": {"T_K": _ve_so(t_nguyen[j], 2), "x1": _ve_so(x_nguyen[j], 4)}}
    if tai_ti_le_nguyen:
        eu = {**eu, "te_eutectic": float(t_nguyen[j]), "x1_eutectic": float(x_nguyen[j]), "cuc_tieu_o_bien": False}
    # 12/10/2026: điểm thấp nhất ngoài 1:6 đến 6:1 không coi là điểm cộng tinh (đường lỏng giảm dần về chất tinh khiết), cùng luật
    #   `sang_loc.cuc_tieu_khong_la_cong_tinh` của công cụ Sàng lọc; báo bằng chính khoá cuc_tieu_o_bien
    from nades_agent import sang_loc as _SL
    eu = {**eu, "cuc_tieu_o_bien": _SL.cuc_tieu_khong_la_cong_tinh(eu["cuc_tieu_o_bien"], eu["x1_eutectic"], tai_ti_le_nguyen)}
    tm = [_tm_hm(c) for c in kho]
    so_ion = [DD.thong_tin_cau_truc(c["smiles"])["so_manh"] for c in kho]
    # kiểm trên đường THÔ (chưa làm trơn): làm trơn có thể che điểm vi phạm
    t_tho = ham(list(x_cong))
    ra["vat_ly"] = VL.duong_long(np.asarray(x_cong), np.asarray(t_tho), [v[0] for v in tm], [v[1] for v in tm], so_ion,
                                 noi_K=BIEN_TE_K if so_du else 0.0)          # 16/12/2026: nới theo biên, THIET_KE.md mục 5.4b
    ra["du_doan"] = {"T_hoa_long_tai_ti_le_hoi_K": _ve_so(y_hoi[0], 2),
                     "khoang_90_K": _khoang_90("te", float(y_hoi[0]),
                                               khoang_90_te_k(so_du, co_dh, ra["mien"].get("q90_thang_hoc"))),
                     "T_eutectic_K": _ve_so(eu["te_eutectic"], 2), "x1_eutectic": _ve_so(eu["x1_eutectic"], 2),
                     "cuc_tieu_o_bien": eu["cuc_tieu_o_bien"], "do_rong_day": _ve_so(eu["do_rong_day"], 2),
                     "cuc_tieu_tai_ti_le_nguyen": tai_ti_le_nguyen, "hai_cuc_tieu": hai_cuc_tieu,
                     "duong_long": {"x1": [float(v) for v in luoi[::5]], "T_K": [_ve_so(v, 1) for v in t_cong[::5]]}}
    if eu["cuc_tieu_o_bien"]:
        # 12/10/2026 (soát lượt 11): điểm thấp nhất ở đầu mút lưới quét hoặc ngoài 1:6 đến 6:1 KHÔNG phải điểm cộng tinh (cùng luật
        #   công cụ Sàng lọc v1.4) → không báo dưới khoá T_eutectic_K (lời dặn HE_THONG gọi khoá đó là điểm cộng tinh), chuyển sang khoá
        #   riêng kèm câu giải thích
        dd = ra["du_doan"]
        dd["T_hoa_long_thap_nhat_K"], dd["x1_thap_nhat"] = dd["T_eutectic_K"], dd["x1_eutectic"]
        dd["T_eutectic_K"], dd["x1_eutectic"] = None, None
        dd["ghi_chu_cong_tinh"] = ("không có điểm cộng tinh trong khoảng 1:6 đến 6:1: nhiệt độ cộng tinh dự đoán thấp nhất nằm ở đầu mút "
                                   "khoảng quét hoặc ngoài khoảng này, tức đường lỏng giảm dần về phía một chất tinh khiết")
    ra["mo_hinh"] = {k: kq[k] for k in ("tam", "loai", "hieu_nang", "cau_hinh")}
    t_long = ra["so_do"]["tom_tat"]["trung_vi"] if ra["so_do"]["co_so_do"] else float(y_hoi[0])
    ra["nguon_T_hoa_long"] = "SO_DO" if ra["so_do"]["co_so_do"] else "DU_DOAN"
    if T_hoi >= t_long:
        tt = "long"
    elif T_hoi >= t_long - BIEN_TE_K:
        tt = "gan_ranh_gioi"
    else:
        tt = "co_the_ran"
    ra["trang_thai_o_T_hoi"] = {"T_hoi_K": T_hoi, "T_hoa_long_K": _ve_so(t_long, 2),
                                "T_hoa_long_tru_T_hoi_K": _ve_so(t_long - T_hoi, 2), "trang_thai": tt,
                                "bien_K": BIEN_TE_K, "y_nghia_bien_K": Y_NGHIA_BIEN,
                                "ghi_chu": "đánh giá theo đường lỏng của cặp KHÔ; DES có thể ở trạng thái quá lạnh dưới đường lỏng"}
    return ra


def _nhanh_long(nhanh, ct, x, T, P, trang_thai, bien=None):
    ra = {"tinh_chat": TEN_TC[nhanh], "don_vi": TS.DON_VI[nhanh]}
    he = _mo_ta_he(ct, x, T, P)
    bang = DH.dung_bang(nhanh, [he])
    ra["so_do"] = TS.tra(nhanh, bang)
    ra["mien"] = MA.kiem(nhanh, bang, ct, PL.phan_loai_he(ct))
    if trang_thai == "co_the_ran" and not ra["so_do"]["co_so_do"]:
        ra["khong_bao"] = ("ở %.2f K hỗn hợp có thể còn rắn (dưới nhiệt độ cộng tinh quá %.0f K), nên không báo %s"
                           % (T, bien_te_k() if bien is None else bien, TEN_TC[nhanh]))   # 16/12/2026: biên của cặp
        return ra
    y, kq, _ = _du_doan_thuong(nhanh, [he])
    y_hoc = float(kq["y"][0])                      # thang học, để cộng trừ q90 trước khi đổi ngược
    ra["du_doan"] = {"gia_tri": _ve_so(y[0], 6), "khoang_90": _khoang_90(nhanh, y_hoc, ra["mien"].get("q90_thang_hoc"))}
    if kq["lech_thanh_vien"] is not None:
        ra["du_doan"]["lech_chuan_thanh_vien_thang_hoc"] = _ve_so(kq["lech_thanh_vien"][0], 4)
    ra["mo_hinh"] = {k: kq[k] for k in ("tam", "loai", "hieu_nang", "cau_hinh")}
    ref = DH.tham_chieu(nhanh)
    vl = {"theo_T": VL.theo_nhiet_do(
        nhanh, lambda ts: _du_doan_thuong(nhanh, [_mo_ta_he(ct, x, t, P) for t in ts])[0],
        T, ref["temperature_k"].min(), ref["temperature_k"].max())}
    if nhanh == "co2":
        vl["theo_P"] = VL.theo_ap_suat(
            lambda ps: _du_doan_thuong(nhanh, [_mo_ta_he(ct, x, T, p) for p in ps])[0],
            P, ref["pressure_bar"].min(), ref["pressure_bar"].max())
    ra["vat_ly"] = VL.tong_hop(vl)
    return ra


def _danh_dau_nuoc(kq: dict) -> None:
    """Hỗn hợp hỏi có nước nhưng Tₑ, CO₂ chỉ học hỗn hợp khan: số trả ra là của cặp khô, NGOÀI MIỀN so với hỗn hợp được hỏi."""
    m = kq.setdefault("mien", {"muc": "trong_mien", "ly_do": []})
    m["muc"] = "ngoai_mien"
    m["ly_do"] = ["hỗn hợp hỏi có nước, mô hình chỉ học hỗn hợp khan: số là của cặp không nước"] + list(m.get("ly_do", []))


def tra_cuu_he(cau_tu: List[dict], ti_le: Optional[List[float]] = None, x: Optional[List[float]] = None,
               nuoc_phan_tram_khoi_luong: Optional[float] = None, T_K: float = 298.15,
               P_bar: Optional[float] = None, tinh_chat: Optional[List[str]] = None) -> dict:
    """cau_tu: [{"ten": ..} hoặc {"smiles": ..}], thứ tự HBA rồi HBD (không kể nước, nước khai riêng)."""
    tinh_chat = tinh_chat or ["te", "visc", "cond", "co2"]
    gia_dinh = []
    # ① định danh
    ct = []
    for c in cau_tu:
        d = DD.dinh_danh_chat(c.get("ten"), c.get("smiles"))
        if not d["ok"]:
            return {"ok": False, "buoc": "dinh_danh", **d}
        ct.append(d)
    if x is None:
        if ti_le is None:
            return {"ok": False, "buoc": "dinh_danh", "loi": "thiếu tỉ lệ mol hoặc phần mol"}
        x = DD.ti_le_sang_x(ti_le)
    if len(x) != len(ct):
        return {"ok": False, "buoc": "dinh_danh", "loi": "số tỉ lệ (%d) khác số cấu tử (%d)" % (len(x), len(ct))}
    x_kho = list(x)
    ct_day_du, x_day_du = list(ct), list(x)
    if nuoc_phan_tram_khoi_luong:
        nuoc = DD.dinh_danh_chat("water")
        x_day_du = DD.them_nuoc_theo_khoi_luong(x, [c["mw"] for c in ct], nuoc_phan_tram_khoi_luong / 100.0)
        ct_day_du = ct + [nuoc]
        gia_dinh.append("nước %.3g %% khối lượng quy ra phần mol %.4f" % (nuoc_phan_tram_khoi_luong, x_day_du[-1]))
    ra = {"ok": True, "he": {"cau_tu": [{k: c[k] for k in ("ten", "smiles", "inchikey14", "nguon")} for c in ct_day_du],
                             "x": [_ve_so(v, 4) for v in x_day_du], "T_K": T_K, "P_bar": P_bar},
          "gia_dinh": gia_dinh}
    # ② phân loại NADES
    ra["phan_loai"] = PL.phan_loai_he(ct_day_du)
    # 13/10/2026 (luật CMR của Sàng lọc, HAN_CHE G14): cấu tử có phân loại hài hoà gây ung thư, đột biến hoặc độc tính sinh sản loại 1A,
    #   1B vẫn được tra, dự đoán ở đây nhưng kèm cảnh báo; đặt vào gia_dinh vì lời dặn HE_THONG (luật 7) bắt liệt kê mục này ở đầu câu
    #   trả lời (cùng kênh với ghi chú chưa soát GHS của chế độ quanh một chất), HE_THONG không đổi
    from nades_agent import sang_loc as _SL
    _cmr = _SL.bang_cmr()
    for c in ct:
        ma = _cmr.get(str(c.get("inchikey")), _cmr.get(str(c.get("inchikey14")), ""))
        if ma:
            gia_dinh.append("cảnh báo độc tính: %s có phân loại hài hoà %s theo CLP Annex VI (gây ung thư, gây đột biến hoặc độc tính "
                            "sinh sản loại 1A, 1B), công cụ Sàng lọc không xét chất này" % (c["ten"], ma))
    ket_qua, trang_thai = {}, "khong_ro"
    # ⑤ Tₑ trước: quyết định hệ có lỏng ở T hỏi không (⑥)
    if len(ct) == 2:
        try:
            ket_qua["te"] = _nhanh_te(ct, x_kho, T_K)
            trang_thai = ket_qua["te"]["trang_thai_o_T_hoi"]["trang_thai"]
        except RuntimeError as e:
            ket_qua["te"] = {"loi": str(e)}
    else:
        ket_qua["te"] = {"khong_bao": "mô hình Tₑ chỉ học hỗn hợp hai cấu tử khô"}
        if any(n in tinh_chat for n in ("visc", "cond", "co2")):     # 09/10/2026 (đã duyệt): khai giả định như ca thiếu Tm
            gia_dinh.append("hỗn hợp có %d cấu tử chính, mô hình Tₑ chỉ học hỗn hợp hai cấu tử khô nên chưa biết hỗn hợp có lỏng ở "
                            "%.2f K không; η, σ là dự đoán GIẢ ĐỊNH hỗn hợp lỏng" % (len(ct), T_K))   # CO₂ không báo cho ca này
    if (ket_qua.get("te") or {}).get("trang_thai_o_T_hoi", {}).get("trang_thai") == "khong_ro" and \
            any(n in tinh_chat for n in ("visc", "cond", "co2")):
        gia_dinh.append("thiếu Tm cấu tử tinh khiết nên chưa biết hỗn hợp có lỏng ở %.2f K không; η, σ, CO₂ là dự đoán GIẢ ĐỊNH hỗn hợp "
                        "lỏng" % T_K)       # 08/10/2026
    trang_thai_kho = trang_thai
    if nuoc_phan_tram_khoi_luong and trang_thai in ("gan_ranh_gioi", "co_the_ran"):
        # 20/10/2026 (tác giả, HAN_CHE G24): trạng thái xét theo cặp KHÔ; nước có mặt thì mô hình Tₑ (chỉ học hỗn hợp khô) không xác định
        #   được trạng thái của hỗn hợp hỏi, nên không chặn η, σ. Cặp khô đã lỏng thì giữ "lỏng". CO₂ vẫn dùng trạng thái cặp khô.
        tt = ket_qua["te"]["trang_thai_o_T_hoi"]
        tt["trang_thai_cap_kho"] = trang_thai
        tt["trang_thai"] = "khong_ro"
        tt["ghi_chu"] = "hỗn hợp có nước: trạng thái của cặp khô không áp dụng cho hỗn hợp hỏi"
        trang_thai = "khong_ro"
        if any(n in tinh_chat for n in ("visc", "cond")):
            gia_dinh.append("hỗn hợp có nước: theo cặp khô, hỗn hợp %s ở %.2f K, nhưng mô hình Tₑ chỉ học hỗn hợp khô nên chưa xác định "
                            "được trạng thái khi có nước; η, σ là dự đoán GIẢ ĐỊNH hỗn hợp lỏng"
                            % ("có thể còn rắn" if trang_thai_kho == "co_the_ran" else "gần ranh giới lỏng", T_K))
    if nuoc_phan_tram_khoi_luong and isinstance(ket_qua.get("te"), dict) and "du_doan" in ket_qua["te"]:
        gia_dinh.append("Tₑ: mô hình chỉ học hỗn hợp khô, số là của cặp KHÔNG nước")
        _danh_dau_nuoc(ket_qua["te"])
    for n in ("visc", "cond", "co2"):
        if n not in tinh_chat:
            continue
        ctn, xn, P = (ct_day_du, x_day_du, None) if n != "co2" else (ct, x_kho, P_bar)
        if n == "co2":
            if len(ct) != 2:      # 09/10 tối (soát lượt 4): xét TRƯỚC, để không khai giả định CO₂ cho tính chất không báo
                ket_qua[n] = {"khong_bao": "mô hình CO₂ chỉ học hỗn hợp hai cấu tử"}
                continue
            if nuoc_phan_tram_khoi_luong:
                gia_dinh.append("CO₂: mô hình chỉ học hỗn hợp khô, dự đoán cho hỗn hợp KHÔNG nước")
            if P is None:
                P = 1.0
                gia_dinh.append("CO₂: áp suất không nêu, dùng 1 bar (CO₂ tinh khiết)")
        try:
            ket_qua[n] = _nhanh_long(n, ctn, xn, T_K, P, trang_thai_kho if n == "co2" else trang_thai,
                                     ((ket_qua.get("te") or {}).get("trang_thai_o_T_hoi") or {}).get("bien_K"))
            if n == "co2" and nuoc_phan_tram_khoi_luong:
                _danh_dau_nuoc(ket_qua[n])
        except RuntimeError as e:
            ket_qua[n] = {"loi": str(e)}
    ra["ket_qua"] = {k: v for k, v in ket_qua.items() if k in tinh_chat or k == "te"}
    ra["mo_hinh_tam"] = any(isinstance(v, dict) and v.get("mo_hinh", {}).get("tam") for v in ra["ket_qua"].values())
    return ra
