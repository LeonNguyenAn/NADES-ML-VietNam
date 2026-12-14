# Kiểm quy luật vật lý trên chất chưa gặp

Thư mục này đi kèm phép kiểm ở Mục 3.5 và 4.3 của bài báo: dự đoán ngoài mẫu của mô hình được chọn có biến đổi theo nhiệt độ, áp suất và tỉ lệ phối trộn như giá trị thực nghiệm hay không, so với mô hình mốc chỉ dùng phần mol và điều kiện đo. Phép kiểm chỉ đọc dự đoán ngoài mẫu đã lưu, không huấn luyện lại mô hình.

| Tệp | Nội dung |
|---|---|
| `SO_CONG_BO.json` | các số công bố, theo tính chất, mô hình được chọn (`duoc_chon`) và mô hình mốc (`moc`) |
| `co2__rf__chi_dieu_kien.csv.gz` (thư mục `du_doan_mo_hinh_moc/`) | dự đoán ngoài mẫu của mô hình mốc, 94.243 dòng, 25 phép chia, 118 lượt |
| `cond__catboost__chi_dieu_kien.csv.gz` (thư mục `du_doan_mo_hinh_moc/`) | dự đoán ngoài mẫu của mô hình mốc, 84.984 dòng, 26 phép chia, 117 lượt |
| `te__xgb__chi_dieu_kien.csv.gz` (thư mục `du_doan_mo_hinh_moc/`) | dự đoán ngoài mẫu của mô hình mốc, 102.812 dòng, 27 phép chia, 127 lượt |
| `visc__catboost__chi_dieu_kien.csv.gz` (thư mục `du_doan_mo_hinh_moc/`) | dự đoán ngoài mẫu của mô hình mốc, 354.711 dòng, 27 phép chia, 129 lượt |

Các bảng mô hình mốc có cùng cột với `results/du_doan_ngoai_mau/` (cách đọc ở `results/du_doan_ngoai_mau/README.md`).

## Tính lại

```
python kiem_quy_luat_vat_ly.py
python kiem_quy_luat_vat_ly.py --du-lieu-te <tệp Tₑ đầy đủ>
```

Script ghép bảng dự đoán ngoài mẫu với dữ liệu của repo, dựng các dãy dữ liệu và tính chỉ số bằng `src/training_v2/phan_tich_quy_luat_bai_bao.py` và `src/training_v2/phan_tich_quy_luat_moc.py`, rồi so với `SO_CONG_BO.json`. Một dãy gồm các điểm cùng nguồn, cùng cấu tử và cùng phần mol, chỉ khác nhiệt độ hoặc chỉ khác áp suất, hoặc với Tₑ gồm các điểm cùng nguồn, cùng cặp chất, khác phần mol. Chỉ số gồm tỉ lệ dãy đổi đúng chiều, năng lượng hoạt hóa biểu kiến Eₐ của độ nhớt và độ dẫn điện, độ dốc của ln phần mol CO₂ theo ln áp suất, hệ số Spearman giữa dự đoán và thực nghiệm, khoảng tin cậy 95% lấy mẫu lại theo nguồn (1.000 lần) và tương quan hạng riêng phần khi khử mức độ nhớt.

Dòng Tₑ lấy từ DESignSolvents không có giá trị thật và thông tin hỗn hợp trong repo, nên số của Tₑ chỉ tính lại được với tệp Tₑ đầy đủ. Trên repo, bộ dựng chạy lệnh trên được 100 số so, 74 MATCH, 6 khớp trong sai số làm tròn, 20 chưa tính lại được (đều thuộc Tₑ), 0 KHÁC. Với tệp Tₑ đầy đủ được 100 số so, 93 MATCH, 7 khớp trong sai số làm tròn, 0 KHÁC.

Khớp trong sai số làm tròn: mô hình ghép E1 của Tₑ và độ nhớt lưu dự đoán đã làm tròn 6 chữ số sau khi lấy trung bình, còn script lấy trung bình lại từ dự đoán đã làm tròn của ba thành viên, nên vài số lệch cỡ phần triệu.
