# -*- coding: utf-8 -*-
"""Việc 1: thay MÔ HÌNH TẠM bằng mô hình thắng chính thức của một nhánh, một lệnh.

    python NADES_AGENT/xuat_goi_winner.py --nhanh cond                         # chỉ IN bảng xếp hạng, không làm gì
    python NADES_AGENT/xuat_goi_winner.py --nhanh cond --chon xgb__rdkit_only_peoe
    python NADES_AGENT/xuat_goi_winner.py --nhanh cond --chon E1__morgan_rdkit   # ensemble 3 thuật toán cùng biểu diễn
    python NADES_AGENT/xuat_goi_winner.py --nhanh cond --chon E2                 # ensemble 18 cấu hình
    ... thêm --thu để xem sẽ làm gì mà không xuất

Mô hình thắng do LEON CHỐT (`--chon`), script không tự chốt. Từ 06/10/2026 script IN "đề xuất theo luật chọn" (`de_xuat_theo_luat`,
đủ ba bước của GHI_CHU_CHON_WINNER mục 3) và cảnh báo khi `--chon` khác đề xuất. Khi có `--chon`:
  1. Mỗi thành viên: gọi `src/training_v2/xuat_mo_hinh_winner.py` (học trọn bộ dữ liệu, TỪ CHỐI nếu vân tay hiện hành lệch lưới).
  2. Lấy hiệu năng từ `tom_tat.json` của lưới (đơn) hoặc của bộ tính ensemble (`<nhánh>/ENSEMBLE__<tên>/tom_tat.json`,
     do bộ tính ensemble của luận văn ghi - nếu chưa có thì để trống và báo).
  3. Lưu bản cũ của CAU_HINH_WINNER.json vào `_lich_su_cau_hinh/`, ghi mục mới (`tam: false`).
  4. Nhắc chạy `hieu_chinh_mien.py` để đặt ngưỡng miền áp dụng cho mô hình mới.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nades_agent import GOC_DES, THU_MUC_AGENT     # noqa: E402
from src.training_v2 import cau_hinh as CH         # noqa: E402
from src.training_v2 import engine as EN           # noqa: E402
from hieu_chinh_mien import giai_ten               # noqa: E402

F_WINNER = THU_MUC_AGENT / "CAU_HINH_WINNER.json"
KHOA_HN = ("r2_thuc_dung", "r2_thuc_dung_trung_vi", "r2_thuc_dung_trong_so_n_test", "n_phep_chia_thuc_dung", "r2_nho_nhat")


def doc_tom_tat(goc_kq: Path, nhanh: str, ten: str):
    f = goc_kq / nhanh / ten / "tom_tat.json"
    if not f.exists():
        return None
    cs = json.loads(f.read_text(encoding="utf-8")).get("chi_so", {})
    try:
        nguon = str(f.relative_to(GOC_DES)).replace("\\", "/")
    except ValueError:                                  # thư mục kết quả ngoài repo (phép kiểm)
        nguon = str(f)
    return dict({k: cs.get(k) for k in KHOA_HN}, nguon=nguon)


def bang_xep_hang(nhanh: str, goc_kq: Path):
    hang = []
    for c in CH.luoi_18():
        ten = CH.ten_cau_hinh(c)
        hang.append((ten, "đơn", doc_tom_tat(goc_kq, nhanh, ten)))
    for nen in CH.NEN_DAC_TRUNG:
        for peoe in (False, True):
            ten = "E1__" + nen + ("_peoe" if peoe else "")
            hang.append((ten, "ensemble", doc_tom_tat(goc_kq, nhanh, "ENSEMBLE__" + ten)))
    hang.append(("E2", "ensemble", doc_tom_tat(goc_kq, nhanh, "ENSEMBLE__E2")))
    # 06/10/2026 (tác giả, SAU khi xem kết quả lưới σ, Tₑ, CO₂): tham chiếu khối hỗ trợ thành ỨNG VIÊN (28 = 18 đơn + 7 ensemble
    #   + 3 khối hỗ trợ), vì ở cả ba nhánh nó gần ngang ứng viên dẫn đầu (bậc 2 chỉ +0,0045 đến +0,044). Không vào E1/E2
    #   (thành viên ensemble chốt 29/09). Mốc chi_dieu_kien vẫn chỉ là phép so.
    for tt in CH.THUAT_TOAN:
        hang.append((tt + "__khoi_ho_tro", "khối hỗ trợ", doc_tom_tat(goc_kq, nhanh, tt + "__khoi_ho_tro")))
    for tt in CH.THUAT_TOAN:
        hang.append((tt + "__chi_dieu_kien", "tham chiếu", doc_tom_tat(goc_kq, nhanh, tt + "__chi_dieu_kien")))
    return hang


def in_bang(nhanh, hang):
    def so(v):
        return "   chờ" if v is None or (isinstance(v, float) and math.isnan(v)) else "%.4f" % v
    co = [h for h in hang if h[2] and h[1] != "tham chiếu"]
    co.sort(key=lambda h: -(h[2]["r2_thuc_dung"] if h[2]["r2_thuc_dung"] is not None else -9))
    print("=== %s: %d/%d ứng viên có kết quả ===" % (nhanh, len(co), len([h for h in hang if h[1] != "tham chiếu"])))
    print("  %-27s %-11s %8s %8s %8s %8s" % ("cấu hình", "loại", "R² TD", "trung vị", "trọng số", "R² nhỏ"))
    for ten, loai, t in co + [h for h in hang if h[2] and h[1] == "tham chiếu"]:
        print("  %-27s %-11s %8s %8s %8s %8s" % (ten, loai, so(t["r2_thuc_dung"]), so(t["r2_thuc_dung_trung_vi"]),
                                                so(t["r2_thuc_dung_trong_so_n_test"]), so(t["r2_nho_nhat"])))
    thieu = [h[0] for h in hang if not h[2] and h[1] != "tham chiếu"]
    if thieu:
        print("  chưa có: " + ", ".join(thieu))


NGUONG_BAC = 0.01


def de_xuat_theo_luat(hang):
    """Luật chọn HIỆN HÀNH (GHI_CHU_CHON_WINNER_LUAN_VAN.md mục 3, đã chốt 12/10/2026): R² Thực dụng CAO NHẤT trong 28 ứng viên
    (18 đơn + 7 ensemble + 3 khối hỗ trợ). Chỉ ĐỀ XUẤT, tác giả vẫn chốt bằng --chon.
    ⚠ 12/10/2026 HẬU KIỂM (đặt SAU khi xem kết quả đủ bốn lưới): thay luật bậc thang 0,01 "ưu tiên mô hình gọn" (07/10, giữ ở
    `de_xuat_bac_thang_0710` để đối chiếu). Ở Tₑ và η, ứng viên R² TD cao nhất (E1__morgan_only, E1__rdkit_only_peoe) cũng có R² nhỏ
    nhất cao hơn mô hình luật cũ chọn (Tₑ 0,681 so 0,668, cao nhất nhánh; η 0,696 so 0,651, nhì nhánh sau catboost__rdkit_only_peoe
    0,703), nên luật bậc thang giữ mô hình gọn kém hơn trên cả trung bình lẫn phép chia khó. σ, CO₂ hai luật cùng kết quả."""
    co = [(ten, t) for ten, loai, t in hang
          if t and loai != "tham chiếu" and t.get("r2_thuc_dung") is not None]
    if not co:
        return None, []
    co.sort(key=lambda x: x[1]["r2_thuc_dung"], reverse=True)
    ly_do = ["R² TD cao nhất: " + ", ".join("%s %.4f (nhỏ nhất %.3f)" % (n, t["r2_thuc_dung"], t["r2_nho_nhat"])
                                            for n, t in co[:3])]
    cu, _ = de_xuat_bac_thang_0710(hang)
    ly_do.append("luật bậc thang 0,01 của 07/10 (đã thay, chỉ để đối chiếu) sẽ chọn %s" % cu)
    return co[0][0], ly_do


def de_xuat_bac_thang_0710(hang):
    """LUẬT CŨ (07/10/2026, thay ngày 12/10/2026, chỉ còn để đối chiếu). GHI_CHU_CHON_WINNER mục 3 bản trước.
      1. Bậc từ gọn đến phức tạp: khối hỗ trợ → đơn → E1 → E2.
      2. Lên bậc k chỉ khi R² TD tốt nhất của bậc k cao hơn R² TD tốt nhất của MỌI bậc gọn hơn QUÁ 0,01.
      3. Trong bậc được chọn: R² TD cao nhất (luật chốt 29/09/2026). Các ứng viên cách đầu bậc dưới 0,01 chỉ IN kèm R² nhỏ nhất, trung vị,
         trọng số để đọc, KHÔNG dùng để phân định.
    ⚠ 07/10/2026 (đã duyệt): BỎ bước phân định trong bậc bằng R² nhỏ nhất → trung vị → trọng số (đặt hậu kiểm 06/10). Ở CO₂ bước ấy
    chọn rf__morgan_rdkit chỉ nhờ R² nhỏ nhất trên một phép chia mà cả hai mô hình đều hỏng (giu_hbd_5: −0,77 so −0,91), trong khi
    rf__rdkit_only cao hơn ở R² TD, trung vị, trọng số và hơn rõ khi giữ riêng cả hai chất (giu_ca_hai_15, _20: +0,08, +0,13)."""
    def bac(ten, loai):
        return 1 if loai == "khối hỗ trợ" else 2 if loai == "đơn" else 3 if ten.startswith("E1__") else 4

    co = [(ten, bac(ten, loai), t) for ten, loai, t in hang
          if t and loai != "tham chiếu" and t.get("r2_thuc_dung") is not None]
    if not co:
        return None, []
    tot = {}
    for ten, b, t in co:
        if b not in tot or t["r2_thuc_dung"] > tot[b][1]["r2_thuc_dung"]:
            tot[b] = (ten, t)
    ly_do, chon_bac = [], min(tot)
    for b in sorted(tot):
        if b == chon_bac:
            continue
        tran = max(tot[x][1]["r2_thuc_dung"] for x in tot if x < b)
        len_bac = tot[b][1]["r2_thuc_dung"] > tran + NGUONG_BAC
        ly_do.append("bậc %d tốt nhất %s %.4f %s bậc gọn hơn %.4f + 0,01" % (b, tot[b][0], tot[b][1]["r2_thuc_dung"],
                                                                      ">" if len_bac else "≤", tran))
        if len_bac:
            chon_bac = b
    dau = tot[chon_bac][1]["r2_thuc_dung"]
    nhom = [(ten, t) for ten, b, t in co if b == chon_bac and t["r2_thuc_dung"] > dau - NGUONG_BAC]

    nhom.sort(key=lambda x: x[1]["r2_thuc_dung"], reverse=True)
    ly_do.append("trong bậc %d chọn R² TD cao nhất; %d ứng viên cách đầu bậc dưới 0,01 (chỉ để đọc): %s"
                 % (chon_bac, len(nhom), ", ".join("%s (%.4f; nhỏ nhất %.3f)" % (n, t["r2_thuc_dung"], t["r2_nho_nhat"]) for n, t in nhom)))
    return nhom[0][0], ly_do


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser(description="Xuất gói mô hình thắng và khai cho NADES-Agent")
    ap.add_argument("--nhanh", required=True, choices=sorted(CH.NHANH))
    ap.add_argument("--chon", help="tên cấu hình (vd xgb__rdkit_only_peoe, xgb__khoi_ho_tro), E1__<nền>, hoặc E2 - đã chốt")
    ap.add_argument("--thu", action="store_true", help="chỉ in việc sẽ làm")
    ap.add_argument("--thu-muc-ket-qua", help="thư mục gốc kết quả lưới (mặc định results/modeling_18model_v2)")
    a = ap.parse_args()
    goc_kq = Path(a.thu_muc_ket_qua) if a.thu_muc_ket_qua else EN.KET_QUA
    hang = bang_xep_hang(a.nhanh, goc_kq)
    in_bang(a.nhanh, hang)
    de_xuat, ly_do = de_xuat_theo_luat(hang)
    if de_xuat:
        print("\n=== đề xuất theo luật chọn (GHI_CHU_CHON_WINNER mục 3): %s ===" % de_xuat)
        for x in ly_do:
            print("  · " + x)
    if a.chon and de_xuat and a.chon != de_xuat:
        print("\n⚠ --chon %s KHÁC đề xuất theo luật (%s): nếu cố ý thì phải ghi lý do vào GHI_CHU_CHON_WINNER mục 4" % (a.chon, de_xuat))
    if not a.chon:
        print("\n(chưa --chon: không xuất gì. đã chốt mô hình thắng rồi chạy lại với --chon)")
        return 0
    tv = giai_ten(a.chon)
    loai = "don" if len(tv) == 1 else "ensemble"
    hn = doc_tom_tat(goc_kq, a.nhanh, CH.ten_cau_hinh(tv[0]) if loai == "don" else "ENSEMBLE__" + a.chon)
    print("\n=== chọn %s (%s, %d thành viên) ===" % (a.chon, loai, len(tv)))
    if hn is None:
        print("  ⚠ chưa có tom_tat.json của %s - hiệu năng để trống" % a.chon)
    if a.thu:
        for c in tv:
            print("  sẽ xuất:", CH.ten_cau_hinh(c))
        return 0
    loi = []
    for c in tv:
        lenh = [sys.executable, "-u", str(GOC_DES / "src/training_v2/xuat_mo_hinh_winner.py"), "--nhanh", a.nhanh,
                "--thuat-toan", c["thuat_toan"], "--nen", c["nen"]] + (["--peoe"] if c["peoe"] else [])
        print("\n>>", " ".join(lenh[2:]))
        r = subprocess.run(lenh, cwd=str(GOC_DES))
        if r.returncode == 2:
            loi.append(CH.ten_cau_hinh(c))
        elif r.returncode == 1:
            print("  ⚠ %s chạm trần vòng lặp - xem lại trước khi dùng" % CH.ten_cau_hinh(c))
    if loi:
        print("\n✖ DỪNG: bước xuất từ chối %s - không sửa CAU_HINH_WINNER.json" % loi)
        return 2
    if F_WINNER.exists():
        ls = THU_MUC_AGENT / "_lich_su_cau_hinh"
        ls.mkdir(exist_ok=True)
        shutil.copy2(str(F_WINNER), str(ls / ("CAU_HINH_WINNER_%s.json" % datetime.now().strftime("%Y%m%d_%H%M"))))
    tat_ca = json.loads(F_WINNER.read_text(encoding="utf-8")) if F_WINNER.exists() else {}
    tat_ca[a.nhanh] = {
        "loai": loai, "ten": a.chon, "tam": False, "ngay": datetime.now().isoformat(timespec="minutes"),
        "thanh_vien": [{**c, "thu_muc": "results/modeling_18model_v2/%s/%s/MO_HINH_WINNER" % (a.nhanh, CH.ten_cau_hinh(c))} for c in tv],
        "hieu_nang": hn,
    }
    F_WINNER.write_text(json.dumps(tat_ca, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n✅ đã khai %s cho nhánh %s trong %s" % (a.chon, a.nhanh, F_WINNER.name))
    print("   bước tiếp: python NADES_AGENT/hieu_chinh_mien.py --nhanh %s" % a.nhanh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
