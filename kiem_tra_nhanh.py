# -*- coding: utf-8 -*-
"""Kiểm nhanh repo, chạy trên máy hoặc trên GitHub Actions (`.github/workflows/kiem_tra.yml`). Thoát mã khác 0 khi có lỗi.

  1. biên dịch mọi tệp .py (trong bộ nhớ, không ghi .pyc);
  2. nạp mọi mô-đun mã của repo (src/, NADES_AGENT/ và các script ở gốc, không chạy hàm main);
  3. dự đoán một hỗn hợp bằng `du_doan_nhanh.py` (choline chloride với glycerol 1:2, 40°C) cho Tₑ, σ, độ tan CO₂; bỏ η vì thành
     viên Random Forest của η là tệp đính kèm riêng ở Zenodo;
  4. tính lại hiệu năng từ bảng dự đoán ngoài mẫu (`tinh_lai_hieu_nang.py`), không được có số KHÁC;
  5. đối chiếu SHA256SUMS.txt như `sha256sum -c`.

    python kiem_tra_nhanh.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
GOC = Path(__file__).resolve().parent
BO_QUA = {".git", ".venv", "venv", "__pycache__", ".github"}
MAU = {"te": 249.63, "cond": 2.59141, "co2": 0.00593}        # số in ra trên máy của tác giả, so với sai số tương đối 1e-3


def _tep_py():
    return sorted(p for p in GOC.rglob("*.py") if not (set(p.relative_to(GOC).parts) & BO_QUA))


def _moi_truong():
    e = dict(os.environ)
    e.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
    return e


def main() -> int:
    if getattr(sys.stdout, "encoding", "").lower() not in ("utf-8", "utf8"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    loi = []

    def ky(dat, mo_ta):
        print(("  ĐẠT  " if dat else "  HỎNG ") + mo_ta, flush=True)
        if not dat:
            loi.append(mo_ta)

    print("1. biên dịch")
    tep = _tep_py()
    hong = []
    for p in tep:
        try:
            compile(p.read_bytes().decode("utf-8"), str(p), "exec")
        except Exception as e:                      # noqa: BLE001
            hong.append("%s: %s" % (p.relative_to(GOC).as_posix(), e))
    ky(not hong, "%d tệp .py biên dịch được%s" % (len(tep), (": " + "; ".join(hong)) if hong else ""))

    print("2. nạp mô-đun")
    for p in (str(GOC / "NADES_AGENT"), str(GOC)):
        if p not in sys.path:
            sys.path.insert(0, p)
    giu_stdout, n, hong, giu_boc = sys.stdout, 0, [], []
    for p in tep:
        r = p.relative_to(GOC)
        if r.parts[0] == "src" or (r.parts[0] == "NADES_AGENT" and r.parts[1] == "nades_agent"):
            ten = ".".join(r.with_suffix("").parts[(1 if r.parts[0] == "NADES_AGENT" else 0):]).replace(".__init__", "")
        elif r.parts[0] == "NADES_AGENT":
            ten = "_tep_" + r.stem                         # script dòng lệnh của NADES_AGENT, nạp không chạy main
        else:
            ten = "_goc_" + r.stem
        try:
            if ten.startswith("_"):
                s = importlib.util.spec_from_file_location(ten, str(p))
                m = importlib.util.module_from_spec(s)
                s.loader.exec_module(m)
            else:
                importlib.import_module(ten)
            n += 1
        except Exception as e:                      # noqa: BLE001
            hong.append("%s: %s: %s" % (r.as_posix(), type(e).__name__, e))
        finally:
            if sys.stdout is not giu_stdout:        # vài script tự bọc lại stdout khi nạp: giữ tham chiếu bộ bọc mới, vì bộ bọc bị
                giu_boc.append(sys.stdout)          # thu gom sẽ đóng luôn bộ đệm dùng chung, rồi trả stdout cũ
                sys.stdout = giu_stdout
    ky(not hong, "nạp được %d mô-đun%s" % (n, (": " + "; ".join(hong)) if hong else ""))

    print("3. dự đoán nhanh choline chloride với glycerol 1:2, 40°C (Tₑ, σ, CO₂)")
    p = subprocess.run([sys.executable, "du_doan_nhanh.py", "--ten-hba", "choline chloride", "--ten-hbd", "glycerol", "--ti-le", "1:2",
                        "--T", "40", "--tinh-chat", "te,cond,co2", "--json"], cwd=str(GOC), env=_moi_truong(), capture_output=True)
    try:
        kq = json.loads(p.stdout.decode("utf-8"))["ket_qua"]
        so = {"te": kq["ket_qua"]["te"]["du_doan"]["T_hoa_long_tai_ti_le_hoi_K"],
              "cond": kq["ket_qua"]["cond"]["du_doan"]["gia_tri"], "co2": kq["ket_qua"]["co2"]["du_doan"]["gia_tri"]}
        for k, v in so.items():
            ky(abs(v - MAU[k]) <= 1e-3 * abs(MAU[k]), "%s dự đoán %s (máy tác giả %s)" % (k, v, MAU[k]))
    except Exception as e:                          # noqa: BLE001
        ky(False, "du_doan_nhanh.py không chạy được (%s): %s" % (e, p.stderr.decode("utf-8", errors="replace")[-1500:]))

    print("4. tính lại hiệu năng từ bảng dự đoán ngoài mẫu")
    p = subprocess.run([sys.executable, "tinh_lai_hieu_nang.py"], cwd=str(GOC), env=_moi_truong(), capture_output=True)
    dong = p.stdout.decode("utf-8", errors="replace").strip().splitlines()
    ky(p.returncode == 0, dong[-1] if dong else "tinh_lai_hieu_nang.py không in kết quả: %s" % p.stderr.decode("utf-8", "replace")[-800:])

    print("5. SHA256SUMS.txt")
    sai, thieu, n = [], [], 0
    for d in (GOC / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not d.strip():
            continue
        h, ten = d.split("  ", 1)
        f = GOC / ten
        if not f.is_file():
            thieu.append(ten)
            continue
        n += 1
        if hashlib.sha256(f.read_bytes()).hexdigest() != h:
            sai.append(ten)
    ky(not sai and not thieu, "%d tệp khớp SHA-256%s%s" % (n, ("; lệch: %s" % sai) if sai else "", ("; thiếu: %s" % thieu) if thieu else ""))
    print("KẾT QUẢ: %s" % ("ĐẠT" if not loi else "HỎNG (%d)" % len(loi)), flush=True)
    return 1 if loi else 0


if __name__ == "__main__":
    sys.exit(main())
