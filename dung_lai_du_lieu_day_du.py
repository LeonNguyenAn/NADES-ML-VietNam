# -*- coding: utf-8 -*-
"""Dựng lại tệp dữ liệu ĐẦY ĐỦ mà mô hình đã học từ bản công khai trong repo, tệp định danh và giá trị người dùng tự lấy. Không tải gì
từ mạng.

  * η, σ: các dòng lấy từ NIST ILThermo (NIST Standard Reference Database 147), tệp định danh `ILTHERMO_DINH_DANH_<tên tệp>.csv`.
    Người dùng phải có quyền dùng ILThermo, ghi tệp mẫu bằng `--mau`, điền giá trị rồi chạy `--gia-tri`.
  * Tₑ: các dòng lấy từ bộ DESignSolvents (Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a), tệp định danh
    `DESIGNSOLVENTS_DINH_DANH_<tên tệp>.csv`. Người dùng tự tải tệp `Melting_temperature.csv` của kho DESignSolvents rồi chạy
    `--designsolvents`. Dòng có cột `gia_tri_khac_designsolvents` bằng 1 đã được hiệu chỉnh theo bài gốc: cần điền giá trị đã hiệu
    chỉnh bằng `--gia-tri` (đi cùng `--designsolvents`) thì bản dựng lại mới trùng từng byte.

Tệp định danh chỉ có vị trí dòng, mã nguồn, tên và SMILES cấu tử, phần mol, điều kiện, không có giá trị đo. Script chèn từng dòng về
đúng vị trí trong tệp gốc, giữ thứ tự cột và cách ghi, rồi tính băm như phép kiểm của gói mô hình (16 ký tự đầu SHA-256 của toàn tệp,
`goi_mo_hinh._bam`, `engine._bam_file`) và so với `bam_du_lieu` trong `ke_khai.json`.

Chạy từ thư mục gốc của repo:
    python dung_lai_du_lieu_day_du.py --nhanh visc --mau gia_tri_visc.csv        # ghi tệp mẫu cần điền giá trị
    python dung_lai_du_lieu_day_du.py --nhanh visc --gia-tri gia_tri_visc.csv    # dựng, so băm, khớp thì thay bản công khai
    python dung_lai_du_lieu_day_du.py --nhanh cond --gia-tri gia_tri_cond.csv --ra ban_day_du_cond.csv   # ghi ra chỗ khác
    python dung_lai_du_lieu_day_du.py --nhanh te --designsolvents Melting_temperature.csv
    python dung_lai_du_lieu_day_du.py --nhanh te --designsolvents Melting_temperature.csv --gia-tri gia_tri_te.csv

Tệp giá trị: khoá `vi_tri_dong` (vị trí dòng tính từ 0 trong tệp đầy đủ) hoặc `source_row_id`, cùng các cột bị bỏ khỏi bản công
khai mà người dùng lấy được, tối thiểu `target_value`. Giá trị phải ghi đúng từng ký tự như tệp gốc thì băm mới khớp. Khi đi cùng
`--designsolvents`, tệp giá trị chỉ cần các dòng muốn thay, ô `target_value` để trống thì giữ giá trị DESignSolvents.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(__file__).resolve().parent
THU_MUC = GOC / "data" / "raw" / "DATA_SACH_FINAL"
TIEN_TO = {"te": "DESIGNSOLVENTS_DINH_DANH_", "visc": "ILTHERMO_DINH_DANH_", "cond": "ILTHERMO_DINH_DANH_"}
TEN_NGUON = {"ILThermo": "NIST ILThermo", "DESignSolvents": "DESignSolvents"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _tep_cua_nhanh(nhanh: str):
    """(tên tệp dữ liệu, bam_du_lieu) đọc từ kê khai các thành viên của mô hình được chọn."""
    w = json.loads((GOC / "NADES_AGENT" / "CAU_HINH_WINNER.json").read_text(encoding="utf-8"))[nhanh]
    kk = [json.loads((GOC / v["thu_muc"] / "ke_khai.json").read_text(encoding="utf-8")) for v in w["thanh_vien"]]
    ten, bam = {k["file_du_lieu"] for k in kk}, {k["bam_du_lieu"] for k in kk}
    if len(ten) != 1 or len(bam) != 1:
        raise SystemExit("kê khai các thành viên của %s không cùng tệp dữ liệu" % nhanh)
    return ten.pop(), bam.pop()


def _doc(p: Path, bom: bool = False) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False, low_memory=False, encoding="utf-8-sig" if bom else "utf-8")


def _so_chuoi(v: str) -> str:
    """Cách ghi số thực của tệp dữ liệu Tₑ: '260' thành '260.0', '261.71' giữ nguyên."""
    return repr(float(v))


def _gia_tri_designsolvents(p: str, dd: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Giá trị `target_value` của từng dòng định danh, lấy ở dòng `source_row_id` của tệp DESignSolvents người dùng tự tải."""
    tt = meta["designsolvents"]
    raw = Path(p).read_bytes()
    if hashlib.md5(raw).hexdigest() != tt["md5_ban_doi_chieu"]:
        print("⚠ %s khác bản DESignSolvents mà đề tài đã đối chiếu (md5 %s). Chỉ số dòng có thể đã dời: script vẫn lấy theo "
              "source_row_id và kiểm cặp SMILES từng dòng." % (p, tt["md5_ban_doi_chieu"]))
    ds = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    thieu = [c for c in (tt["cot_gia_tri"], "Smiles#1", "Smiles#2") if c not in ds.columns]
    if thieu:
        raise SystemExit("tệp %s thiếu cột %s, không phải tệp Melting_temperature.csv của DESignSolvents" % (p, thieu))
    idx = pd.to_numeric(dd["source_row_id"], errors="coerce")
    if idx.isna().any() or int(idx.max()) >= len(ds):
        raise SystemExit("source_row_id vượt số dòng của %s (%d dòng số liệu)" % (p, len(ds)))
    s = ds.iloc[idx.astype(int).to_numpy()]
    a = [frozenset((x, y)) for x, y in zip(s["Smiles#1"], s["Smiles#2"])]
    b = [frozenset((x, y)) for x, y in zip(dd["component1_smiles_source_raw"], dd["component2_smiles_source_raw"])]
    lech = [i for i in range(len(a)) if a[i] != b[i]]
    cho = int(tt.get("so_dong_smiles_khac_ban_doi_chieu", 0))
    print("%d dòng định danh, %d dòng có cặp SMILES khác dòng cùng chỉ số của tệp DESignSolvents (bản đề tài đã đối chiếu: %d dòng, "
          "do đề tài đã sửa định danh chất)" % (len(dd), len(lech), cho))
    if len(lech) > cho:
        print("⚠ nhiều dòng lệch hơn bản đã đối chiếu: tệp tải về có thể là phiên bản khác, kết quả sẽ không khớp")
    rong = [int(dd["vi_tri_dong"].iloc[i]) for i, v in enumerate(s[tt["cot_gia_tri"]]) if not str(v).strip()]
    if rong:
        raise SystemExit("ô %s trống ở %d dòng, ví dụ vi_tri_dong %s" % (tt["cot_gia_tri"], len(rong), rong[:5]))
    return pd.DataFrame({"target_value": [_so_chuoi(v) for v in s[tt["cot_gia_tri"]]]},
                        index=dd["vi_tri_dong"].astype(int).to_numpy())


def main(argv=None) -> int:
    if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    ap = argparse.ArgumentParser(description="Dựng lại tệp dữ liệu đầy đủ của Tₑ (cần DESignSolvents), η hoặc σ (cần quyền dùng "
                                             "NIST ILThermo)")
    ap.add_argument("--nhanh", required=True, choices=["te", "visc", "cond"],
                    help="te: nhiệt độ cộng tinh, visc: độ nhớt, cond: độ dẫn điện")
    ap.add_argument("--gia-tri", help="tệp CSV giá trị người dùng tự lấy (ILThermo, hoặc giá trị Tₑ đã hiệu chỉnh)")
    ap.add_argument("--designsolvents", help="chỉ với te: tệp Melting_temperature.csv tải từ kho DESignSolvents")
    ap.add_argument("--mau", help="ghi tệp mẫu (khoá và cột giá trị trống) vào đường dẫn này rồi thoát")
    ap.add_argument("--cong-khai", help="bản công khai (mặc định: tệp trong data/raw/DATA_SACH_FINAL/)")
    ap.add_argument("--dinh-danh", help="tệp định danh (mặc định: <tiền tố>_DINH_DANH_<tên tệp>.csv cùng thư mục)")
    ap.add_argument("--ra", help="nơi ghi bản đầy đủ (mặc định: thay bản công khai khi băm khớp, bản công khai được giữ lại)")
    a = ap.parse_args(argv)
    ten, bam_kk = _tep_cua_nhanh(a.nhanh)
    f_ck = Path(a.cong_khai) if a.cong_khai else THU_MUC / ten
    f_dd = Path(a.dinh_danh) if a.dinh_danh else THU_MUC / ("%s%s.csv" % (TIEN_TO[a.nhanh], Path(ten).stem))
    meta = json.loads(f_dd.with_suffix(".json").read_text(encoding="utf-8"))
    nhan = meta.get("nhan", "ILThermo")
    dd = _doc(f_dd)
    co_cot = "gia_tri_khac_designsolvents"
    if a.mau:
        m = dd[["vi_tri_dong"] + [c for c in ("source_row_id", co_cot) if c in dd.columns]].copy()
        for c in meta["cot_bi_bo_khong_rong"]:
            m[c] = ""
        m.to_csv(a.mau, index=False)
        print("đã ghi tệp mẫu %s: %d dòng, cần điền cột %s" % (a.mau, len(m), ", ".join(meta["cot_bi_bo_khong_rong"])))
        return 0
    if a.designsolvents and "designsolvents" not in meta:
        raise SystemExit("--designsolvents chỉ dùng cho --nhanh te")
    if not a.gia_tri and not a.designsolvents:
        raise SystemExit("cần --gia-tri%s (hoặc --mau để ghi tệp mẫu)" % (" hoặc --designsolvents" if "designsolvents" in meta else ""))
    raw = f_ck.read_bytes()
    if _sha(raw) == meta["sha256_ban_day_du"]:
        print("%s đã là bản đầy đủ: MATCH (bam_du_lieu %s)" % (f_ck, bam_kk))
        return 0
    if _sha(raw) != meta["sha256_ban_cong_khai"]:
        print("⚠ %s khác bản công khai đã phát hành (SHA-256 lệch), kết quả có thể không khớp" % f_ck)
    ck = _doc(f_ck, meta["bom"])
    vt_dd = dd["vi_tri_dong"].astype(int).to_numpy()
    gia = _gia_tri_designsolvents(a.designsolvents, dd, meta) if a.designsolvents else None
    da_thay = set()
    if a.gia_tri:
        gt = pd.read_csv(a.gia_tri, dtype=str, keep_default_na=False)
        if "vi_tri_dong" in gt.columns:
            khoa = gt["vi_tri_dong"].astype(int)
        elif "source_row_id" in gt.columns and "source_row_id" in dd.columns:
            bang = dict(zip(dd["source_row_id"], vt_dd))
            la = sorted(set(gt["source_row_id"]) - set(bang))
            if la:
                raise SystemExit("%d source_row_id không có trong tệp định danh, ví dụ %s" % (len(la), la[:5]))
            khoa = gt["source_row_id"].map(bang).astype(int)
        else:
            raise SystemExit("tệp giá trị cần cột vi_tri_dong hoặc source_row_id")
        if khoa.duplicated().any():
            raise SystemExit("tệp giá trị có khoá lặp: %s" % sorted(set(khoa[khoa.duplicated()]))[:5])
        thua = sorted(set(khoa) - set(vt_dd))
        if thua:
            raise SystemExit("%d khoá không phải dòng %s của tệp định danh, ví dụ %s" % (len(thua), nhan, thua[:5]))
        cot = [c for c in gt.columns if c in meta["cot_bi_bo"]]
        if "target_value" not in cot:
            raise SystemExit("tệp giá trị phải có cột target_value")
        bo_qua = [c for c in gt.columns if c not in cot and c not in ("vi_tri_dong", "source_row_id", co_cot)]
        if bo_qua:
            print("⚠ bỏ qua cột không thuộc các cột bị loại khỏi bản công khai: %s" % bo_qua)
        g2 = gt.assign(_vt=khoa.to_numpy()).set_index("_vt")[cot]
        if gia is None:
            thieu = sorted(set(vt_dd) - set(khoa))
            if thieu:
                raise SystemExit("thiếu giá trị cho %d dòng %s, ví dụ vi_tri_dong %s" % (len(thieu), nhan, thieu[:5]))
            chua = [c for c in meta["cot_bi_bo_khong_rong"] if c not in cot]
            if chua:
                print("⚠ chưa có cột %s, các ô này để trống nên băm sẽ không khớp" % chua)
            gia = g2
        else:
            for vt, hang in g2.iterrows():
                for c in cot:
                    if str(hang[c]).strip():
                        gia.loc[vt, c] = hang[c]
                        da_thay.add(int(vt))
            print("thay %d giá trị DESignSolvents bằng giá trị trong %s" % (len(da_thay), a.gia_tri))
    n = int(meta["so_dong_day_du"])
    if len(ck) + len(dd) != n:
        raise SystemExit("số dòng bản công khai %d cộng tệp định danh %d khác %d dòng của bản đầy đủ" % (len(ck), len(dd), n))
    cols = list(ck.columns)
    vi = {c: i for i, c in enumerate(cols)}
    day = np.full((n, len(cols)), "", dtype=object)
    la_bo = np.zeros(n, dtype=bool)
    la_bo[vt_dd] = True
    day[~la_bo] = ck.to_numpy(dtype=object)
    for c in dd.columns:
        if c in vi:
            day[vt_dd, vi[c]] = dd[c].to_numpy(dtype=object)
    gia = gia.loc[vt_dd]
    for c in gia.columns:
        day[vt_dd, vi[c]] = gia[c].to_numpy(dtype=object)
    df = pd.DataFrame(day, columns=cols)
    s = io.StringIO()
    df.to_csv(s, index=False, lineterminator=meta["xuong_dong"])
    b = (b"\xef\xbb\xbf" if meta["bom"] else b"") + s.getvalue().encode("utf-8")
    sha = _sha(b)
    khop = sha == meta["sha256_ban_day_du"] and sha[:16] == bam_kk
    if khop:
        dich = Path(a.ra) if a.ra else f_ck
        if dich.resolve() == f_ck.resolve():
            luu = f_ck.with_name(f_ck.name + ".ban_cong_khai")
            if not luu.exists():
                luu.write_bytes(raw)
                print("đã giữ bản công khai ở %s" % luu)
        dich.write_bytes(b)
        print("MATCH: băm %s trùng bam_du_lieu của kê khai mô hình %s, đã ghi %s" % (sha[:16], a.nhanh, dich))
        print("Lưu ý: tệp này chứa dữ liệu %s, không đưa lên kho mã công khai." % TEN_NGUON.get(nhan, nhan))
        return 0
    vt_sx = sorted(vt_dd)
    dau = None
    for g in meta["nhom"]:
        s = io.StringIO()
        df.iloc[vt_sx[g["tu"]:g["den"]]].to_csv(s, header=False, index=False, lineterminator=meta["xuong_dong"])
        if _sha(s.getvalue().encode("utf-8")) != g["sha256"]:
            dau = g
            break
    dich = Path(a.ra) if a.ra and Path(a.ra).resolve() != f_ck.resolve() else \
        f_ck.with_name(Path(ten).stem + "_dung_lai_KHONG_KHOP.csv")
    dich.write_bytes(b)
    print("KHÔNG KHỚP: băm %s, kê khai mô hình cần %s. Đã ghi bản dựng thử ở %s, bản công khai giữ nguyên." % (sha[:16], bam_kk, dich))
    if co_cot in dd.columns:
        co = [int(v) for v, c in zip(vt_dd, dd[co_cot]) if c == "1" and int(v) not in da_thay]
        if co:
            print("%d dòng mang cờ %s chưa có giá trị đã hiệu chỉnh theo bài gốc: bản dựng thử là bản gần đúng, lấy số của "
                  "DESignSolvents ở các dòng này (ví dụ vi_tri_dong %s). Điền giá trị đã hiệu chỉnh bằng --gia-tri thì mới khớp."
                  % (len(co), co_cot, co[:5]))
    if dau:
        ids = df.iloc[vt_sx[dau["tu"]:dau["den"]]]
        mo_ta = ("source_row_id %s đến %s" % (ids["source_row_id"].iloc[0], ids["source_row_id"].iloc[-1])
                 if "source_row_id" in ids.columns else "")
        print("Nhóm đầu tiên lệch: dòng %s thứ %d đến %d (vi_tri_dong %d đến %d%s). Các dòng công khai không đổi, nên chỗ lệch "
              "nằm ở giá trị đã điền: kiểm cách ghi số (số chữ số, dạng số thực) so với nguồn."
              % (nhan, dau["tu"], dau["den"] - 1, dau["vi_tri_dau"], dau["vi_tri_cuoi"], (", " + mo_ta) if mo_ta else ""))
    return 1


if __name__ == "__main__":
    sys.exit(main())
