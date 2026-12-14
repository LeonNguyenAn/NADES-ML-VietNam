# Dữ liệu huấn luyện bốn tính chất

Mỗi tệp là bản dữ liệu mà mô hình được chọn đã học (riêng η, σ đã bỏ dòng NIST ILThermo và Tₑ đã bỏ dòng DESignSolvents, hai mục dưới), giữ đúng tên tệp mã đọc (`src/training_v2/cau_hinh.py`, khóa `NHANH[...]["csv"]`). Mỗi dòng giữ cột `doi_chuan`: DOI của bài báo gốc, riêng luận án ghi ISBN hoặc mã luận án (nhiệt độ cộng tinh Tₑ có 121 dòng ghi ISBN và 6 dòng ghi mã luận án). Dùng lại dữ liệu thì trích dẫn các nguồn gốc.

| Tính chất | Tệp | Cột mục tiêu | Số dòng bản đầy đủ (mô hình đã học) | Số dòng trong repo | Dòng NIST ILThermo đã bỏ | Dòng DESignSolvents đã bỏ | Số nguồn | Dòng có DOI | Số chất |
|---|---|---|---|---|---|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | `te_true_natural_product_like_dung_lai_v193.csv` | `target_value` | 4.300 | 4.140 | 0 | 160 | 161 | 4.013 | 212 |
| Độ nhớt η | `viscosity_natural_product_like_filtered_dedup_v293.csv` | `target_value` | 18.638 | 15.904 | 2.734 | 0 | 291 | 15.904 | 323 |
| Độ dẫn điện σ | `conductivity_combined_natural_product_like_filtered_dedup_v117.csv` | `target_value` | 6.665 | 3.989 | 2.676 | 0 | 82 | 3.989 | 114 |
| Độ tan CO₂ | `CO2_database_clean_v168_dedup.csv` | `ln_x` | 3.923 | 3.923 | 0 | 0 | 64 | 3.923 | 91 |

Cột mục tiêu của CO₂ là `ln_x` (logarit tự nhiên của phần mol CO₂). Tₑ ghi nhiệt độ theo K, độ nhớt theo mPa·s (mô hình học log₁₀), độ dẫn điện theo mS/cm (mô hình học ln(1 + σ)).

## Dòng NIST ILThermo không được phân phối lại

Mô hình độ nhớt và độ dẫn điện công bố đã học thêm dữ liệu chất lỏng ion lấy từ NIST ILThermo (NIST Standard Reference Database 147, https://ilthermo.boulder.nist.gov), dùng làm dữ liệu huấn luyện bổ trợ, chỉ vào phần huấn luyện, không vào tập kiểm tra. Dữ liệu này có bản quyền của NIST và không được phân phối lại, nên hai tệp η, σ trong repo đã bỏ mọi dòng có `doi_chuan` bắt đầu bằng `CSDL:ILThermo`. Muốn học lại η, σ đúng như bản công bố, người dùng tự lấy dữ liệu từ ILThermo (trích dẫn Q. Dong và cộng sự, J. Chem. Eng. Data 2007, 52, 1151 đến 1159, doi 10.1021/je700171f).

Vì thiếu các dòng này, băm của hai tệp khác băm mà kê khai mô hình ghi lại. Mã học lại (`xuat_mo_hinh_winner.py`) và công cụ Sàng lọc so băm này nên dừng với η, σ, còn `du_doan_nhanh.py` đối chiếu đúng cặp băm ở bảng dưới để vẫn nạp được mô hình và ghi rõ điều này khi chạy. Người có quyền dùng ILThermo dựng lại được đúng bản đầy đủ bằng tệp định danh và script `dung_lai_du_lieu_day_du.py` (README ở gốc repo, mục Dựng lại đủ dữ liệu):

| Tệp định danh | Số dòng ILThermo | Số cột định danh | Cột giá trị đã bỏ |
|---|---|---|---|
| `ILTHERMO_DINH_DANH_viscosity_natural_product_like_filtered_dedup_v293.csv` | 2.734 | 77 | `target_value`, `error_raw`, `master_property_value_x` |
| `ILTHERMO_DINH_DANH_conductivity_combined_natural_product_like_filtered_dedup_v117.csv` | 2.676 | 63 | `uncertainty_raw`, `conductivity_us_cm_1_original`, `target_value` |

Mỗi tệp định danh đi kèm một tệp `.json` cùng tên ghi SHA-256 của bản đầy đủ và của bản công khai, cùng băm của từng nhóm 50 dòng ILThermo để script chỉ ra nhóm lệch mà không lộ giá trị của dòng nào.

## Dòng DESignSolvents không được phân phối lại

Mô hình Tₑ công bố đã học cả 160 dòng lấy từ bộ DESignSolvents (Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a, kho https://github.com/acid-design-lab/DESignSolvents, tệp `Melting_temperature.csv`). Các dòng này có `source_dataset` là `melting_temp_literature`, cột `doi_chuan` vẫn ghi DOI bài gốc của từng điểm (29 bài). Kho DESignSolvents không kèm giấy phép, nên repo không phân phối lại các dòng này: tệp Tₑ trong repo có 4.140 dòng, bản đầy đủ mà mô hình đã học có 4.300 dòng. Các dòng này vào cả phần huấn luyện lẫn tập kiểm tra, nên giá trị thật của chúng cũng được bỏ khỏi bảng dự đoán ngoài mẫu (`results/du_doan_ngoai_mau/README.md`).

Muốn học lại Tₑ đúng như bản công bố, người dùng tự tải tệp `Melting_temperature.csv` từ kho DESignSolvents (trích dẫn bài trên) rồi dựng lại bằng `dung_lai_du_lieu_day_du.py` (README ở gốc repo, mục Dựng lại đủ dữ liệu). Tệp định danh:

| Tệp định danh | Số dòng DESignSolvents | Số cột định danh | Cột giá trị đã bỏ | Dòng có giá trị trùng DESignSolvents | Dòng đề tài đã hiệu chỉnh theo bài gốc |
|---|---|---|---|---|---|
| `DESIGNSOLVENTS_DINH_DANH_te_true_natural_product_like_dung_lai_v193.csv` | 160 | 50 | `target_value` | 104 | 56 |

`source_row_id` là chỉ số dòng (tính từ 0, không kể dòng tiêu đề) của điểm tương ứng trong bản `Melting_temperature.csv` mà đề tài đã đối chiếu (md5 `9680036d0934b46831e968ed350819ae`, 2.259 dòng số liệu). Cột `gia_tri_khac_designsolvents` bằng 1 ở những dòng mà đề tài đã đọc lại giá trị từ bài gốc nên khác số của DESignSolvents ở cùng chỉ số. Cờ chỉ cho biết hai số khác nhau, không cho biết số của đề tài. Tệp `.json` cùng tên ghi SHA-256 của bản đầy đủ, của bản công khai và băm từng nhóm 50 dòng như tệp định danh ILThermo.

## Băm của bản trong repo và bản đầy đủ

| Tệp | SHA-256 bản trong repo | Băm 16 ký tự của bản đầy đủ mô hình đã học |
|---|---|---|
| `te_true_natural_product_like_dung_lai_v193.csv` | `ff73bb072674906f9cad55544296f7b9990127f4311d2974fd490f2671714bfe` | `f03c5eec0c4d4e75` |
| `viscosity_natural_product_like_filtered_dedup_v293.csv` | `a6027b378eb1d44f122b55ee7d6a79dd552d94f291ac80949ccfb1851cc0fba2` | `ff70e9a83d5e3d52` |
| `conductivity_combined_natural_product_like_filtered_dedup_v117.csv` | `fc8fadb07237d56f709a4e7a579c7c80dc525223226615b1a33c8c7c66394ff5` | `0622d8ca0cd5357d` |
| `CO2_database_clean_v168_dedup.csv` | `713e9669b3c25797efeb9166031b17b7b325c8b3979b37a29b1491dc284d6669` | `713e9669b3c25797` (trùng bản trong repo) |

Thiếu các dòng không phân phối lại cũng làm hẹp phần dữ liệu mà công cụ dùng để tra giá trị thực nghiệm và kiểm miền áp dụng của Tₑ, η, σ:

| Tính chất | Dải nhiệt độ bản đầy đủ | Dải nhiệt độ bản trong repo | Số chất bản đầy đủ | Số chất bản trong repo | Số nguồn bản đầy đủ | Số nguồn bản trong repo |
|---|---|---|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | 298,15 đến 298,15 K | 298,15 đến 298,15 K | 233 | 212 | 178 | 161 |
| Độ nhớt η | 263,15 đến 373,15 K | 273,00 đến 373,15 K | 545 | 323 | 292 | 291 |
| Độ dẫn điện σ | 263,15 đến 403,15 K | 278,15 đến 403,15 K | 338 | 114 | 83 | 82 |

## Bảng khác

* `data/training_v2/BANG_TM_HM.csv` (269 dòng): nhiệt độ nóng chảy và nhiệt nóng chảy của chất tinh khiết, đầu vào của mô hình Tₑ, cột `nguon` ghi nguồn từng số.
* `data/tu_dien_chat/`: từ điển tên chất sang SMILES của đề tài (1.608 tên chuẩn, 104 bí danh, 36 viết tắt theo bài), dùng để định danh chất khi không tra mạng. Cột ghi chú nội bộ đã để trống.
