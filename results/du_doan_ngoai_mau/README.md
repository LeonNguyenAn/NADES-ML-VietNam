# Dự đoán ngoài mẫu của bốn mô hình được chọn

Mỗi tệp `<tính chất>__<cấu hình>.csv.gz` là dự đoán ngoài mẫu của một mô hình đơn trên mọi phép chia và mọi hạt giống mà lưới đã chạy, đọc từ kết quả lưu của lưới. Mô hình ghép E1 của Tₑ và η không có tệp riêng: dự đoán của nó là trung bình cộng dự đoán của ba thành viên trên cùng dòng, cùng phép chia, cùng hạt giống. Từ các bảng này tính lại được mọi số hiệu năng công bố: R² từng hạt giống, từng phép chia, R² trung bình trên chất chưa gặp (khóa `r2_thuc_dung`), R² nhỏ nhất và sai số gộp trên chất chưa gặp.

| Tệp | Số dòng | Số phép chia | Số lượt (phép chia × hạt giống) | Kích thước |
|---|---|---|---|---|
| `co2__rf__rdkit_only.csv.gz` | 94.243 | 25 | 118 | 1.025.337 byte |
| `cond__catboost__rdkit_only.csv.gz` | 84.984 | 26 | 117 | 865.822 byte |
| `te__catboost__morgan_only.csv.gz` | 102.812 | 27 | 127 | 1.104.178 byte |
| `te__rf__morgan_only.csv.gz` | 102.812 | 27 | 127 | 1.111.355 byte |
| `te__xgb__morgan_only.csv.gz` | 102.812 | 27 | 127 | 1.095.430 byte |
| `visc__catboost__rdkit_only_peoe.csv.gz` | 354.711 | 27 | 129 | 3.789.284 byte |
| `visc__rf__rdkit_only_peoe.csv.gz` | 354.711 | 27 | 129 | 3.798.765 byte |
| `visc__xgb__rdkit_only_peoe.csv.gz` | 354.711 | 27 | 129 | 3.778.789 byte |

## Cột

| Cột | Nghĩa |
|---|---|
| `phep_chia` | tên phép chia (`src/training_v2/cau_hinh.py`, hàm `danh_sach_phep_chia`) |
| `seed` | hạt giống của lượt |
| `on_dinh` | 1 khi phép chia ổn định theo kết quả lưu của lưới (`tong_hop.json`), 0 khi chỉ để tham khảo |
| `vi_tri_dong` | vị trí dòng kiểm tra trong tệp dữ liệu của repo `data/raw/DATA_SACH_FINAL/` (tính từ 0, không kể dòng tiêu đề) |
| `y_that` | giá trị thực nghiệm trên thang huấn luyện |
| `y_du_doan` | dự đoán ngoài mẫu trên thang huấn luyện |
| `dong_dinh_danh` | chỉ có ở bảng Tₑ: với dòng kiểm tra lấy từ DESignSolvents, thứ tự dòng (tính từ 0) trong tệp định danh `data/raw/DATA_SACH_FINAL/DESIGNSOLVENTS_DINH_DANH_te_true_natural_product_like_dung_lai_v193.csv`, các dòng khác để trống |

Thang huấn luyện: Tₑ theo K, độ nhớt là log₁₀ η với η theo mPa·s (cP), độ dẫn điện là ln(1 + σ) với σ theo mS/cm, độ tan CO₂ là ln của phần mol CO₂. Hai cột giá trị lấy nguyên từ kết quả lưu của lưới, đã làm tròn 6 chữ số thập phân.

Bộ dựng repo gắn `vi_tri_dong` bằng cách dựng lại đúng từng phép chia từ dữ liệu và mã của đề tài, rồi kiểm giá trị thực nghiệm trùng từng dòng. Không dòng kiểm tra nào là dòng NIST ILThermo: các dòng đó chỉ nằm trong phần huấn luyện, và bộ dựng dừng nếu gặp một dòng như vậy trong tập kiểm tra.

## Dòng kiểm tra Tₑ lấy từ DESignSolvents

Dữ liệu Tₑ mà mô hình đã học có 160 dòng lấy từ bộ DESignSolvents (Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a). Kho DESignSolvents không có giấy phép nên repo không phân phối lại các dòng này (`data/raw/DATA_SACH_FINAL/README.md`). Khác dòng ILThermo, các dòng này có vào tập kiểm tra. Mỗi bảng Tₑ có 3.609 dòng kiểm tra thuộc 160 trong 160 dòng DESignSolvents, rải trên 118 trong 127 lượt (phép chia nhân hạt giống). Ở các dòng đó repo giữ dự đoán `y_du_doan`, để trống `vi_tri_dong` và `y_that`, và ghi `dong_dinh_danh`.

Các số của Tₑ cần giá trị thật của những dòng này (R² từng phép chia, R² trung bình, trung vị, trọng số theo cỡ tập kiểm tra, R² nhỏ nhất, MAE, RMSE và lượng tử 0,9 của sai số gộp) nên không tính lại được chỉ từ repo. `tinh_lai_hieu_nang.py` ghi chúng là chưa tính lại được, không tính là KHÁC, và vẫn so các số còn lại: số dòng kiểm tra trung bình, số phép chia, số dự đoán của Tₑ và mọi số của η, σ, CO₂. Trên repo: 620 số so, 489 MATCH, 0 khớp trong sai số làm tròn, 131 chưa tính lại được, 0 KHÁC.

Người có bản dữ liệu Tₑ đầy đủ (băm khớp `bam_du_lieu` trong `ke_khai.json`) chạy lệnh dưới, hoặc thay bản công khai bằng bản đầy đủ rồi chạy `python tinh_lai_hieu_nang.py`. Script lấy giá trị thật của dòng DESignSolvents từ tệp đó qua `dong_dinh_danh` và tệp định danh rồi tính lại đủ mọi số.

```
python tinh_lai_hieu_nang.py --du-lieu-te <tệp Tₑ đầy đủ>
```

Bộ dựng repo đã chạy lệnh này với tệp đầy đủ của đề tài: 620 số so, 620 MATCH, 0 khớp trong sai số làm tròn, 0 chưa tính lại được, 0 KHÁC. Bản dựng lại từ tệp DESignSolvents chỉ là bản gần đúng vì 56 dòng đã được hiệu chỉnh theo bài gốc (README ở gốc repo, mục Dựng lại đủ dữ liệu), nên số tính lại trên bản đó lệch số công bố.

## Tính lại hiệu năng

```
python tinh_lai_hieu_nang.py
```

Script đọc các bảng này, tính R² từng lượt bằng cùng hàm chấm điểm của lưới (`src/training_v2/huan_luyen.py`), gộp theo phép chia và chỉ số theo đúng luật của đề tài (`src/training_v2/engine.py`, hàm `tinh_chi_so`, nhóm phép chia ở `src/training_v2/cau_hinh.py`, hàm `nhom_chi_so`), với mô hình ghép theo cách của `src/training_v2/tinh_ensemble.py`, rồi so với `tom_tat.json`, `NADES_AGENT/CAU_HINH_WINNER.json` và sai số gộp ở `NADES_AGENT/MIEN_AP_DUNG.json`. Kết quả in MATCH khi lệch không quá 1e-6. R² của từng mô hình đơn trong `tom_tat.json` được lưới tính trên dự đoán chưa làm tròn, nên tính lại từ giá trị đã làm tròn 6 chữ số có thể lệch tới vài phần triệu: script ghi các trường hợp này là khớp trong sai số làm tròn và in độ lệch. Chỉ số của mô hình ghép và sai số gộp vốn được tính từ chính các giá trị đã làm tròn nên phải trùng.
