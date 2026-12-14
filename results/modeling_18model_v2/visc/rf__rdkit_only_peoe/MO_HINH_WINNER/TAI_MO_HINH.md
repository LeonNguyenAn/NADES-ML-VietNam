# Tải tệp mô hình `mo_hinh.joblib`

Tệp `mo_hinh.joblib` là thành viên Random Forest của mô hình độ nhớt được chọn (`E1__rdkit_only_peoe`). Tệp nặng 224.466.850 byte, vượt giới hạn 50 MB của repo và giới hạn 100 MB một tệp của GitHub, nên không nằm trong kho mã mà được đính kèm riêng ở bản ghi Zenodo của kho, từ phiên bản 1.0.1.

| Thông tin | Giá trị |
|---|---|
| Tên tệp | `mo_hinh.joblib` |
| Đặt vào | `results/modeling_18model_v2/visc/rf__rdkit_only_peoe/MO_HINH_WINNER/mo_hinh.joblib` |
| Kích thước | 224.466.850 byte |
| SHA-256 | `c9669a49754f33c301f93070b36df4c1e9c67d0f756f32285491a7aa04b165eb` |
| 16 ký tự đầu (khóa `bam_mo_hinh` của `ke_khai.json` cùng thư mục) | `c9669a49754f33c3` |
| Nơi tải | tệp đính kèm của bản ghi Zenodo, https://doi.org/10.5281/zenodo.23885407 (DOI chung mọi phiên bản, mở phiên bản mới nhất) |

Kiểm tệp sau khi tải:

```
certutil -hashfile mo_hinh.joblib SHA256      # Windows
sha256sum mo_hinh.joblib                      # Linux, macOS
```

Chuỗi in ra phải trùng SHA-256 ở bảng trên. Công cụ Tính chất và công cụ Sàng lọc tự so băm này với kê khai trước khi nạp và từ chối tệp lệch. Khi chưa có tệp, `du_doan_nhanh.py` bỏ qua độ nhớt và in hướng dẫn tải.
