# -*- coding: utf-8 -*-
"""Lớp chuẩn thuật ngữ cho 16 báo cáo nhánh (tác giả 01/11/2026 tối, "Làm hết theo hướng tối ưu nhất").

Báo cáo là văn bản người đọc (hội đồng, thầy), nên chữ theo THUAT_NGU_VIET_LUAN_VAN.md (dòng "Từ dùng chung"), VAN_PHONG_LEON.md cột
TRÁNH và quy ước °C, % liền số như luận văn, slide, poster, web. Bốn bộ dựng (`dung_bao_cao_nhanh.py`, `dung_bao_cao_du_lieu.py`,
`dung_bao_cao_quy_trinh.py`, `dung_bao_cao_shap.py`) gọi `chuan_html` hoặc `chuan_tep` ngay khi ghi HTML, cùng cách lớp hiển thị
`ngon_ngu_web.do_c` của web: câu nguồn trong mã giữ nguyên, chỉ đổi phần CHỮ của trang (ngoài thẻ, `<script>`, `<style>`, `<code>`,
`<pre>`), nên mã định dạng, thuộc tính, ảnh base64 và đoạn mã không bị đụng. Tên thuật toán trên HÌNH đổi ở `TEN_THUAT_TOAN` của
từng bộ dựng ("Random Forest", như đề cương V15).
Giữ: "giá trị đo" (đề cương V15 dùng), tên kiểu phép chia ("giữ chất nhận", "giữ chất cho"), chính tả "hoá" của báo cáo, "học" làm
động từ ("mô hình học trên…", "học trọn").
Quy tắc ghi ở `data/training_v2/QUY_TAC_VIET_BAO_CAO_NHANH.md` mục "Lớp chuẩn thuật ngữ".
01/11/2026 khuya: khoảng trắng giữa hai chữ của cụm khớp cả xuống dòng (`\\s+`; câu nguồn nhiều dòng có "tập\\nhọc" lọt lượt đầu), thêm
"điểm học", "phần học", "miền học", "ô học" (danh từ chỉ phần huấn luyện)."""
from __future__ import annotations

import re
from pathlib import Path

# 01/11/2026 khuya (soát thêm lượt 5): ba lớp đổi chữ (lớp này, `ngon_ngu_web.do_c` của web, `_chuan_md` của bộ dựng kho công khai)
# cùng một danh sách; khác có chủ ý: web đổi "lượt sàng lọc" thành "kết quả sàng lọc" (câu "chưa có … nào"), kho công khai viết
# "hòa". Bộ so: `results/soat_6_luot_0111/them5_ba_lop.py`. "điểm học" thành "điểm dữ liệu huấn luyện" như web đã chạy trên Cloud
# ("điểm huấn luyện" dễ đọc thành điểm số).
_HOC = r"\s+học(?!\w)(?!\s+(?:máy|lại))"
_CUM = [(re.compile(a.replace(" ", r"\s+"), re.I), b) for a, b in (
    (r"(?<!\w)rừng ngẫu nhiên(?!\w)", "Random Forest"),
    (r"(?<!\w)dữ liệu" + _HOC + r"\s+phụ(?!\w)", "dữ liệu huấn luyện bổ trợ"),
    (r"(?<!\w)(?:dòng|điểm)" + _HOC + r"\s+phụ(?!\w)", "điểm dữ liệu huấn luyện bổ trợ"),
    (r"(?<!\w)dữ liệu" + _HOC, "dữ liệu huấn luyện"),
    (r"(?<!\w)(?:dòng|điểm)" + _HOC, "điểm dữ liệu huấn luyện"),
    (r"(?<!\w)dải" + _HOC, "dải dữ liệu huấn luyện"),
    (r"(?<!\w)tập" + _HOC, "tập huấn luyện"),
    (r"(?<!\w)phần" + _HOC, "phần huấn luyện"),
    (r"(?<!\w)miền" + _HOC, "miền huấn luyện"),
    (r"(?<!\w)thang" + _HOC, "thang huấn luyện"),
    (r"(?<!\w)ô" + _HOC, "ô huấn luyện"),
    (r"(?<!\w)điểm đo(?!\w)", "điểm dữ liệu"),
    (r"(?<!\w)(?<!chỉ\s)(?<!hệ\s)số đo(?!\w)", "giá trị thực nghiệm"),
    (r"(?<!\w)lượt sàng lọc(?!\w)", "lần sàng lọc"),
    (r"(?<!\w)tỉ lệ mol(?!\w)", "tỉ lệ phối trộn"),
    (r"(?<!\w)nhiệt độ hỏi(?!\w)", "nhiệt độ khảo sát"),
    (r"(?<!\w)điều kiện hỏi(?!\w)", "điều kiện khảo sát"),
    (r"(?<!\w)nhiệt độ h[oó][aáà] lỏng(?!\w)", "nhiệt độ cộng tinh"),
    (r"(?<!\w)đường h[oó][aáà] lỏng(?!\w)", "đường lỏng"),
    (r"(?<!\w)chất trung tính(?!\w)", "chất trung hoà"))]
_DON_VI = re.compile(r"(\d)[   ]+(°C|%(?![\w(%]))")
_KHONG_DUNG = re.compile(r"(?is)(<script\b.*?</script>|<style\b.*?</style>|<code\b.*?</code>|<pre\b.*?</pre>|<[^>]*>)")


def _cum(chu: str) -> str:
    for mau, moi in _CUM:
        chu = mau.sub(lambda m: (moi[:1].upper() + moi[1:]) if m.group(0)[:1].isupper() and not moi[:1].isupper() else moi, chu)
    return _DON_VI.sub(r"\1\2", chu)


def chuan_html(html: str) -> str:
    """Đổi thuật ngữ và viết °C, % liền số trên phần CHỮ của trang; thẻ, script, style, code, pre giữ nguyên byte."""
    phan = _KHONG_DUNG.split(html)
    return "".join(p if i % 2 else _cum(p) for i, p in enumerate(phan))


def chuan_tep(f: Path) -> None:
    """Đọc lại tệp HTML vừa ghi, chuẩn thuật ngữ, ghi đè (dùng ở bộ dựng ghi bằng `write_text(HTML % {...})` nhiều dòng)."""
    s = Path(f).read_text(encoding="utf-8")
    Path(f).write_text(chuan_html(s), encoding="utf-8")
