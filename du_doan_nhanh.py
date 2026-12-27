# -*- coding: utf-8 -*-
"""Dự đoán nhanh bốn tính chất của MỘT hỗn hợp hai cấu tử (chất nhận HBA, chất cho HBD). Không gọi LLM, không cần khoá API,
không tra mạng.

Dùng đúng đường dự đoán của công cụ Tính chất (`NADES_AGENT/nades_agent/tinh_chat.py`): định danh, phân loại NADES, tra giá trị thực nghiệm
trong dữ liệu huấn luyện, miền áp dụng, đường lỏng và điểm cộng tinh, η, σ, độ tan CO₂ kèm khoảng dự đoán 90% và kiểm quy luật vật lý.

Chạy từ thư mục gốc của repo:
    python du_doan_nhanh.py --ten-hba "choline chloride" --ten-hbd glycerol --ti-le 1:2 --T 40
    python du_doan_nhanh.py --smiles-hba "C[N+](C)(C)CCO.[Cl-]" --smiles-hbd "OCC(O)CO" --ti-le 1:2 --T 40 --P 5
    python du_doan_nhanh.py --ten-hba betaine --ten-hbd glycerol --ti-le 1:2 --T 25 --tinh-chat te,visc --json

Tên chất chỉ được nhận khi từ điển của đề tài (`data/tu_dien_chat/`) hoặc tên cấu tử trong dữ liệu huấn luyện đọc ra một cấu trúc duy
nhất. Không chắc thì nhập SMILES.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

GOC = Path(__file__).resolve().parent
for _p in (str(GOC / "NADES_AGENT"), str(GOC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Tệp mô hình quá 50 MB không nằm trong repo: tải ở bản ghi Zenodo (https://doi.org/10.5281/zenodo.23885407) rồi đặt đúng đường dẫn.
MO_HINH_NGOAI = {
    "results/modeling_18model_v2/visc/rf__rdkit_only_peoe/MO_HINH_WINNER/mo_hinh.joblib": {
        "nhanh": "visc",
        "ten": "mo_hinh.joblib",
        "kich_thuoc": 224466850,
        "sha256": "c9669a49754f33c301f93070b36df4c1e9c67d0f756f32285491a7aa04b165eb",
        "thu_muc": "results/modeling_18model_v2/visc/rf__rdkit_only_peoe/MO_HINH_WINNER"
    }
}
# Bản dữ liệu η, σ trong repo đã bỏ các dòng lấy từ NIST ILThermo, bản Tₑ đã bỏ các dòng lấy từ DESignSolvents, còn mô hình học trên
# bản đầy đủ. Công cụ so băm tệp dữ liệu với
# kê khai mô hình nên sẽ từ chối. Bảng dưới ghi SHA-256 của đúng bản trong repo và băm 16 ký tự của bản đầy đủ mô hình đã học: chỉ
# khi tệp trên đĩa trùng bản trong repo thì phép so mới được đối chiếu sang bản đầy đủ.
BAN_CONG_KHAI = {
    "data/raw/DATA_SACH_FINAL/te_true_natural_product_like_dung_lai_v193.csv": {
        "sha256_cong_khai": "ff73bb072674906f9cad55544296f7b9990127f4311d2974fd490f2671714bfe",
        "bam_ban_day_du": "f03c5eec0c4d4e75",
        "so_dong_bo": 160,
        "nguon_bo": "dòng DESignSolvents"
    },
    "data/raw/DATA_SACH_FINAL/viscosity_natural_product_like_filtered_dedup_v293.csv": {
        "sha256_cong_khai": "a6027b378eb1d44f122b55ee7d6a79dd552d94f291ac80949ccfb1851cc0fba2",
        "bam_ban_day_du": "ff70e9a83d5e3d52",
        "so_dong_bo": 2734,
        "nguon_bo": "dòng NIST ILThermo"
    },
    "data/raw/DATA_SACH_FINAL/conductivity_combined_natural_product_like_filtered_dedup_v117.csv": {
        "sha256_cong_khai": "fc8fadb07237d56f709a4e7a579c7c80dc525223226615b1a33c8c7c66394ff5",
        "bam_ban_day_du": "0622d8ca0cd5357d",
        "so_dong_bo": 2676,
        "nguon_bo": "dòng NIST ILThermo"
    }
}
KHO_VIETHERB = "data/processed/screening_library/vietherb_component_pool_v3.csv"
BANG_TM_UNG_VIEN = "data/processed/screening_library/TM_UNG_VIEN_VIETHERB.csv"
TINH_CHAT = ("te", "visc", "cond", "co2")
TEN = {"te": "Nhiệt độ cộng tinh (Tₑ) và điểm cộng tinh", "visc": "Độ nhớt η", "cond": "Độ dẫn điện σ", "co2": "Độ tan CO₂"}
MUC = {"trong_mien": "trong miền", "can_than": "kèm cảnh báo", "ngoai_mien": "ngoài miền áp dụng"}
TRANG_THAI = {"long": "lỏng", "gan_ranh_gioi": "gần ranh giới lỏng rắn", "co_the_ran": "có thể còn rắn",
              "khong_ro": "chưa xác định"}
_SHA = {}


def _sha256(p) -> str:
    p = Path(p)
    st = p.stat()
    k = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if k not in _SHA:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for khoi in iter(lambda: f.read(1 << 20), b""):
                h.update(khoi)
        _SHA[k] = h.hexdigest()
    return _SHA[k]


def _tuong_doi(p):
    try:
        return Path(p).resolve().relative_to(GOC.resolve()).as_posix()
    except ValueError:
        return None


def _ti_le(s: str):
    try:
        a = [float(v.strip().replace(",", ".")) for v in s.split(":")]
    except ValueError:
        a = []
    if len(a) != 2 or min(a) <= 0:
        raise SystemExit("tỉ lệ phối trộn phải có dạng a:b, ví dụ 1:2")
    return a


def _thieu_mo_hinh(rel: str, tt: dict) -> str:
    return ("Thiếu tệp mô hình %s (%s byte, thành viên của mô hình %s), nên lượt này bỏ qua %s. Tải tệp %s ở bản ghi Zenodo của "
            "repo (https://doi.org/10.5281/zenodo.23885407), đặt vào %s, kiểm SHA-256 bằng 'certutil -hashfile <tệp> SHA256' (Windows) hoặc "
            "'sha256sum <tệp>' (Linux, macOS), chuỗi phải là %s. Hoặc chỉ tới tệp đã tải bằng --mo-hinh-eta-rf <đường dẫn>. "
            "Chi tiết: %s/TAI_MO_HINH.md."
            % (rel, format(tt["kich_thuoc"], ",").replace(",", "."), tt["nhanh"], TEN[tt["nhanh"]], tt["ten"],
               tt["thu_muc"], tt["sha256"], tt["thu_muc"]))


def _chuan_bi(tinh_chat: list, tep_eta_rf, thong_bao: list):
    """Nạp công cụ Tính chất và đặt các điều chỉnh của bản repo. Không sửa tệp mã nào của công cụ."""
    from nades_agent import dinh_danh as DD
    from nades_agent import goi_mo_hinh as GM
    from nades_agent import mien_ap_dung as MA
    from nades_agent import nguon_goc as NG
    from nades_agent import phan_loai as PL
    from nades_agent import tinh_chat as TC
    from src.training_v2 import engine as EN

    DD._pubchem = lambda ten: None                      # không tra mạng
    tam = Path(tempfile.mkdtemp(prefix="nades_du_doan_"))
    atexit.register(shutil.rmtree, str(tam), True)      # bảng rỗng tạm, xoá khi thoát
    if not (GOC / KHO_VIETHERB).exists():
        f = tam / "kho_vietherb_rong.csv"
        f.write_text("canonical_smiles,inchikey,inchikey14,vn_id,compound_name\n", encoding="utf-8")
        DD.KHO_VH = PL.KHO_VH = NG.KHO_VH = f
        thong_bao.append("chưa có kho cấu tử VietHerb (ngoài phạm vi gói công khai): căn cứ nguồn gốc tự nhiên chỉ xét danh mục chất chuyển "
                         "hoá tự nhiên của đề tài, chất chỉ có trong VietHerb bị xếp là chưa soát GHS")
    if not GM.f_tm_du_doan().exists():
        GM._NGUON_TM = "thuc_nghiem"                    # v1.12 mặc định đọc thêm Tₘ dự đoán, gói công khai không kèm bảng đó
        thong_bao.append("chưa có bảng nhiệt độ nóng chảy dự đoán của công cụ (ngoài phạm vi gói công khai): chỉ dùng nhiệt độ nóng chảy "
                         "thực nghiệm, như bản 1.0.2")
    if not (GOC / BANG_TM_UNG_VIEN).exists():
        f = tam / "tm_ung_vien_rong.csv"
        f.write_text("inchikey,inchikey14,tm_k,hm_kj_mol,can_soat\n", encoding="utf-8")
        GM.F_TM_UV = MA.F_TM_UV = f
        thong_bao.append("chưa có bảng nhiệt độ nóng chảy của chất ứng viên (ngoài phạm vi gói công khai): chất chỉ có số trong bảng này bị "
                         "coi là thiếu Tm, Tₑ của hỗn hợp chứa chất đó ngoài miền và không được báo")
    thay = {}
    for rel, tt in MO_HINH_NGOAI.items():
        if (GOC / rel).exists():
            continue
        if tep_eta_rf and Path(tep_eta_rf).is_file():
            if _sha256(tep_eta_rf) != tt["sha256"]:
                raise SystemExit("tệp %s không đúng SHA-256 của %s" % (tep_eta_rf, rel))
            thay[rel] = Path(tep_eta_rf)
            thong_bao.append("thành viên %s đọc từ %s (SHA-256 khớp)" % (rel, tep_eta_rf))
        elif tt["nhanh"] in tinh_chat:
            tinh_chat.remove(tt["nhanh"])
            thong_bao.append(_thieu_mo_hinh(rel, tt))
    doi_chieu = []

    def _doi(p):
        r = _tuong_doi(p)
        return thay.get(r, p)

    def _bam_moi(ham):
        def bam(p):
            r = _tuong_doi(p)
            if r in BAN_CONG_KHAI and Path(p).is_file() and _sha256(p) == BAN_CONG_KHAI[r]["sha256_cong_khai"]:
                if r not in doi_chieu:
                    doi_chieu.append(r)
                return BAN_CONG_KHAI[r]["bam_ban_day_du"]
            return ham(_doi(p))
        return bam

    goc_nap = GM._nap_mo_hinh
    GM._bam = _bam_moi(GM._bam)
    EN._bam_file = _bam_moi(EN._bam_file)
    GM._nap_mo_hinh = lambda tt, f: goc_nap(tt, _doi(f))
    return TC, DD, doi_chieu


def _so(v, n=4):
    if v is None:
        return "không có"
    return ("%.*g" % (n, float(v))).replace(".", ",")


def _khoang(k, n=4):
    return "không có" if not k else "%s đến %s" % (_so(k[0], n), _so(k[1], n))


def _in(kq: dict, thong_bao: list, tinh_chat: list) -> None:
    if not kq.get("ok"):
        print("Không tra được (bước %s): %s" % (kq.get("buoc"), kq.get("loi")))
        for u in kq.get("ung_vien", []) or []:
            print("  ứng viên: %s (%s)" % (u.get("ten"), u.get("smiles")))
        return
    he = kq["he"]
    print("Hỗn hợp: " + " với ".join("%s (%s)" % (c["ten"], c["smiles"]) for c in he["cau_tu"]))
    print("Phần mol: %s | T = %s K (%s°C)%s" % (", ".join(_so(x) for x in he["x"]), _so(he["T_K"], 6), _so(he["T_K"] - 273.15, 5),
                                                (" | P = %s bar" % _so(he["P_bar"])) if he.get("P_bar") is not None else ""))
    pl = kq.get("phan_loai") or {}
    print("Phân loại: %s%s" % (pl.get("nhan"), (" (" + " | ".join(pl["ly_do"]) + ")") if pl.get("ly_do") else ""))
    for g in kq.get("gia_dinh", []):
        print("Giả định: " + g)
    for n in ["te"] + [t for t in ("visc", "cond", "co2") if t in tinh_chat]:
        r = (kq.get("ket_qua") or {}).get(n)
        if r is None:
            continue
        print("\n" + TEN[n])
        if "loi" in r:
            print("  lỗi: " + str(r["loi"]))
            continue
        dv = r.get("don_vi", "")
        sd = r.get("so_do") or {}
        if sd.get("co_so_do"):
            t = sd["tom_tat"]
            print("  giá trị thực nghiệm trong dữ liệu huấn luyện: trung vị %s %s (%d điểm, %d bài)"
                  % (_so(t["trung_vi"]), dv, t["so_diem"], t["so_bai"]))
        if r.get("khong_bao"):
            print("  không báo số dự đoán: " + r["khong_bao"])
        dd = r.get("du_doan")
        if dd and n == "te":
            print("  nhiệt độ cộng tinh dự đoán tại tỉ lệ hỏi: %s K, khoảng 90%%: %s K"
                  % (_so(dd["T_hoa_long_tai_ti_le_hoi_K"], 5), _khoang(dd.get("khoang_90_K"), 5)))
            if dd.get("T_eutectic_K") is not None:
                print("  điểm cộng tinh dự đoán: %s K tại phần mol HBA %s" % (_so(dd["T_eutectic_K"], 5), _so(dd["x1_eutectic"], 3)))
            elif dd.get("ghi_chu_cong_tinh"):
                print("  %s (thấp nhất %s K tại phần mol HBA %s)" % (dd["ghi_chu_cong_tinh"], _so(dd.get("T_hoa_long_thap_nhat_K"), 5),
                                                                   _so(dd.get("x1_thap_nhat"), 3)))
        elif dd:
            print("  dự đoán: %s %s, khoảng 90%%: %s %s" % (_so(dd["gia_tri"]), dv, _khoang(dd.get("khoang_90")), dv))
        m = r.get("mien") or {}
        if m:
            print("  miền áp dụng: %s%s" % (MUC.get(m.get("muc"), m.get("muc")),
                                          (" (" + " | ".join(m.get("ly_do", [])) + ")") if m.get("ly_do") else ""))
        vl = r.get("vat_ly") or {}
        if n == "te" and vl.get("kiem") and not vl.get("dat"):
            print("  cảnh báo vật lý: " + " | ".join(vl.get("vi_pham", [])))
        if n != "te" and vl.get("trai_quy_luat_vat_ly"):
            print("  cảnh báo vật lý: " + ", ".join(vl.get("muc_vi_pham", [])))
        tt = r.get("trang_thai_o_T_hoi")
        if n == "te" and tt:
            print("  trạng thái ở nhiệt độ khảo sát: %s (nhiệt độ cộng tinh tại tỉ lệ hỏi %s K theo %s)"
                  % (TRANG_THAI.get(tt.get("trang_thai"), tt.get("trang_thai")), _so(tt.get("T_hoa_long_K"), 5),
                     "giá trị thực nghiệm" if r.get("nguon_T_hoa_long") == "SO_DO" else "dự đoán"))
    if thong_bao:
        print("\nLưu ý của bản repo:")
        for t in thong_bao:
            print("  * " + t)


def main(argv=None) -> int:
    if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
        sys.stdout = io.TextIOWrapper(os.fdopen(os.dup(1), "wb"), encoding="utf-8", errors="replace", line_buffering=True)
    if getattr(sys.stderr, "encoding", "").lower() not in ("utf-8", "utf8"):
        sys.stderr = io.TextIOWrapper(os.fdopen(os.dup(2), "wb"), encoding="utf-8", errors="replace", line_buffering=True)
    with contextlib.redirect_stdout(sys.stderr):        # dòng in của mã lõi khi nạp dữ liệu đi sang stderr, stdout chỉ còn kết quả
        a, kq, thong_bao, tinh_chat = _tinh(argv)
    if a.json:
        print(json.dumps({"luu_y": thong_bao, "ket_qua": kq}, ensure_ascii=False, indent=1, default=str))
    else:
        _in(kq, thong_bao, tinh_chat)
    return 0 if kq.get("ok") else 1


def _tinh(argv):
    ap = argparse.ArgumentParser(description="Dự đoán nhanh Tₑ, η, σ, độ tan CO₂ của một hỗn hợp hai cấu tử (không LLM, không mạng)")
    ap.add_argument("--ten-hba", help="tên chất nhận (HBA)")
    ap.add_argument("--smiles-hba", help="SMILES chất nhận")
    ap.add_argument("--ten-hbd", help="tên chất cho (HBD)")
    ap.add_argument("--smiles-hbd", help="SMILES chất cho")
    ap.add_argument("--ti-le", required=True, help="tỉ lệ phối trộn HBA:HBD, ví dụ 1:2")
    ap.add_argument("--T", type=float, default=25.0, help="nhiệt độ, °C (mặc định 25)")
    ap.add_argument("--P", type=float, default=None, help="áp suất CO₂, bar (không nêu thì công cụ dùng 1 bar)")
    ap.add_argument("--tinh-chat", default="te,visc,cond,co2", help="danh sách trong te, visc, cond, co2")
    ap.add_argument("--mo-hinh-eta-rf", default=os.environ.get("NADES_MO_HINH_ETA_RF"),
                    help="đường dẫn tệp thành viên Random Forest của η đã tải (khi chưa đặt vào đúng thư mục)")
    ap.add_argument("--json", action="store_true", help="in toàn bộ kết quả của công cụ dạng JSON")
    a = ap.parse_args(argv)
    tinh_chat = [t.strip() for t in a.tinh_chat.split(",") if t.strip()]
    sai = [t for t in tinh_chat if t not in TINH_CHAT]
    if sai:
        raise SystemExit("tính chất không có: %s (chỉ nhận te, visc, cond, co2)" % sai)
    thong_bao = []
    TC, DD, doi_chieu = _chuan_bi(tinh_chat, a.mo_hinh_eta_rf, thong_bao)
    cau_tu = []
    for vai, ten, smi in (("hba", a.ten_hba, a.smiles_hba), ("hbd", a.ten_hbd, a.smiles_hbd)):
        if smi:
            cau_tu.append({"ten": ten, "smiles": smi})
            continue
        if not ten:
            raise SystemExit("thiếu --ten-%s hoặc --smiles-%s" % (vai, vai))
        d = DD.dinh_danh_chat(ten, cho_phep_mang=False)
        if not d.get("ok"):
            goi_y = "".join("\n  %s: %s" % (u.get("ten"), u.get("smiles")) for u in d.get("ung_vien", []) or [])
            raise SystemExit("không định danh được '%s' khi không tra mạng (%s). Hãy nhập SMILES bằng --smiles-%s.%s"
                             % (ten, d.get("loi"), vai, goi_y))
        cau_tu.append({"ten": d["ten"], "smiles": d["smiles"]})
    if not tinh_chat:
        raise SystemExit("không còn tính chất nào để dự đoán:\n" + "\n".join(thong_bao))
    kq = TC.tra_cuu_he(cau_tu, ti_le=_ti_le(a.ti_le), T_K=a.T + 273.15, P_bar=a.P, tinh_chat=list(tinh_chat))
    for r in doi_chieu:
        thong_bao.append("%s là bản không có %s, mô hình học trên bản đầy đủ: tra giá trị thực nghiệm và kiểm miền áp dụng dùng "
                         "bản trong repo (data/raw/DATA_SACH_FINAL/README.md)" % (r, BAN_CONG_KHAI[r]["nguon_bo"]))
    return a, kq, thong_bao, tinh_chat


if __name__ == "__main__":
    sys.exit(main())
