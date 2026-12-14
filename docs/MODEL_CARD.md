# Thẻ mô hình (model card): bốn mô hình được chọn

Bốn mô hình dưới đây là mô hình mà công cụ Tính chất, công cụ Sàng lọc và `du_doan_nhanh.py` dùng. Mọi số liệu đọc từ `NADES_AGENT/CAU_HINH_WINNER.json`, các tệp `tom_tat.json` và `NADES_AGENT/MIEN_AP_DUNG.json`, bộ dựng repo chép vào đây bằng mã. Luật chọn ở mục 5 lấy từ ghi chú chọn mô hình của luận văn.

## 1. Mô hình

| Tính chất | Thang huấn luyện | Mô hình | Thành viên | Số điểm dữ liệu huấn luyện | Số chiều đặc trưng | Ngày xuất gói |
|---|---|---|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | K | `E1__morgan_only` | CatBoost, XGBoost, Random Forest trên vân tay Morgan, lấy trung bình | 4.300 | 13.300 | 2026-10-12 |
| Độ nhớt η | log₁₀ η (η theo mPa·s) | `E1__rdkit_only_peoe` | CatBoost, XGBoost, Random Forest trên mô tả phân tử RDKit kèm PEOE_VSA, lấy trung bình | 18.638 | 1.069 | 2026-10-12 |
| Độ dẫn điện σ | ln(1 + σ) (σ theo mS/cm) | `catboost__rdkit_only` | CatBoost trên mô tả phân tử RDKit | 6.665 | 1.063 | 2026-10-06 |
| Độ tan CO₂ | ln x_CO₂ (phần mol) | `rf__rdkit_only` | Random Forest trên mô tả phân tử RDKit | 3.923 | 1.062 | 2026-10-07 |

Mọi mô hình dùng cùng khối hỗ trợ (phần mol, điều kiện đo, đặc trưng cấp hỗn hợp, vân tay đối ion, lập thể, và riêng Tₑ là nhiệt độ nóng chảy, nhiệt nóng chảy của chất tinh khiết) cộng mô tả phân tử của biểu diễn ghi ở bảng. Vân tay Morgan bán kính 2, 2.048 bit. Mô hình xuất học trên toàn bộ dữ liệu, R² trong mẫu ghi ở `ke_khai.json` không phải số hiệu năng. XGBoost và CatBoost tách khoảng 15% số hỗn hợp làm tập theo dõi dừng sớm, Random Forest học trọn bộ.

Số điểm dữ liệu huấn luyện bổ trợ (chất lỏng ion, nhiệt độ giả định, dung dịch nước một chất, chỉ vào phần huấn luyện): nhiệt độ cộng tinh Tₑ 0, độ nhớt η 4.405, độ dẫn điện σ 3.006, độ tan CO₂ 0.

## 2. R² trên chất chưa gặp

Đánh giá dùng 27 phép chia, mỗi phép 5 hạt giống (42, 123, 999, 7, 2024). Chỉ số chọn mô hình là R² (trong mã và `tom_tat.json` là khóa `r2_thuc_dung`): trung bình R² của các phép giữ riêng chất theo vai ổn định (giữ chất nhận, chất cho hoặc cả hai), mỗi kiểu bốn mức 5, 10, 15, 20% số chất, tức tình huống mô hình dự đoán cho hỗn hợp có chất chưa gặp khi huấn luyện. Phép chia thiếu dữ liệu (dưới 30 điểm, 3 hỗn hợp hoặc 2 hạt giống hợp lệ) không tính. R² nhỏ nhất lấy trên các phép giữ riêng chất theo vai ổn định đó cùng sáu phép phân tầng theo độ giống Tanimoto.

| Tính chất | Mô hình | R² (`r2_thuc_dung`) | Trung vị | Trọng số theo cỡ tập kiểm tra | Số phép giữ riêng chất theo vai | R² nhỏ nhất | Số phép xét R² nhỏ nhất |
|---|---|---|---|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | `E1__morgan_only` | 0,834 | 0,857 | 0,854 | 11 | 0,681 | 17 |
| Độ nhớt η | `E1__rdkit_only_peoe` | 0,827 | 0,848 | 0,839 | 11 | 0,696 | 17 |
| Độ dẫn điện σ | `catboost__rdkit_only` | 0,250 | 0,416 | 0,390 | 10 | -0,860 | 16 |
| Độ tan CO₂ | `rf__rdkit_only` | 0,538 | 0,729 | 0,675 | 10 | -0,905 | 16 |

R² từng phép giữ riêng chất theo vai (trung bình ± độ lệch chuẩn qua các hạt giống):

| Phép chia | Nhiệt độ cộng tinh Tₑ | Độ nhớt η | Độ dẫn điện σ | Độ tan CO₂ |
|---|---|---|---|---|
| `giu_hba_5` | 0,867 ± 0,077 | 0,809 ± 0,058 | -0,059 ± 0,808 | 0,849 ± 0,092 |
| `giu_hba_10` | 0,884 ± 0,026 | 0,861 ± 0,032 | 0,401 ± 0,329 | 0,817 ± 0,125 |
| `giu_hba_15` | 0,918 ± 0,021 | 0,848 ± 0,046 | 0,135 ± 0,586 | 0,804 ± 0,044 |
| `giu_hba_20` | 0,866 ± 0,036 | 0,818 ± 0,048 | 0,591 ± 0,259 | 0,682 ± 0,078 |
| `giu_hbd_5` | 0,851 ± 0,105 | 0,871 ± 0,080 | 0,585 ± 0,150 | -0,905 ± 2,191 |
| `giu_hbd_10` | 0,813 ± 0,066 | 0,856 ± 0,048 | 0,431 ± 0,381 | 0,736 ± 0,146 |
| `giu_hbd_15` | 0,868 ± 0,062 | 0,901 ± 0,005 | 0,626 ± 0,196 | 0,779 ± 0,084 |
| `giu_hbd_20` | 0,857 ± 0,028 | 0,853 ± 0,029 | 0,502 ± 0,100 | 0,723 ± 0,081 |
| `giu_ca_hai_5` | không đủ dữ liệu | không đủ dữ liệu | không đủ dữ liệu | không đủ dữ liệu |
| `giu_ca_hai_10` | 0,828 ± 0,085 | 0,788 ± 0,014 | không đủ dữ liệu | không đủ dữ liệu |
| `giu_ca_hai_15` | 0,681 ± 0,057 | 0,791 ± 0,085 | 0,104 ± 0,289 | 0,431 ± 0,477 |
| `giu_ca_hai_20` | 0,736 ± 0,097 | 0,696 ± 0,138 | -0,816 ± 1,546 | 0,461 ± 0,207 |

Dự đoán ngoài mẫu của mọi phép chia và lệnh tính lại các số ở mục 2, 3: `results/du_doan_ngoai_mau/README.md`.

## 3. Sai số trên chất chưa gặp

Gộp mọi dự đoán ngoài mẫu của các phép giữ riêng chất theo vai ổn định qua các hạt giống, trên thang huấn luyện của mô hình (`MIEN_AP_DUNG.json`, khóa `tong`). Lượng tử 0,9 của sai số tuyệt đối là nửa độ rộng khoảng dự đoán 90% khi không chia theo độ giống.

| Tính chất | Thang huấn luyện | Số lượt (phép chia × hạt giống) | Số dự đoán | MAE | RMSE | Lượng tử 0,9 của sai số tuyệt đối |
|---|---|---|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | K | 51 | 22.712 | 16,884 | 26,905 | 42,142 |
| Độ nhớt η | log₁₀ η (η theo mPa·s) | 53 | 81.752 | 0,207 | 0,305 | 0,466 |
| Độ dẫn điện σ | ln(1 + σ) (σ theo mS/cm) | 43 | 13.565 | 0,469 | 0,607 | 0,991 |
| Độ tan CO₂ | ln x_CO₂ (phần mol) | 47 | 23.340 | 0,522 | 0,702 | 1,164 |

Đổi sang tỉ số trên thang thường: MAE 0,21 của log₁₀ η ứng với hệ số lệch trung bình khoảng 1,6 lần, MAE 0,52 của ln x_CO₂ ứng với khoảng 1,7 lần.

## 4. Miền áp dụng

Mỗi dự đoán được gắn một mức: trong miền, kèm cảnh báo (`can_than`, vẫn báo số, kèm lý do) hoặc ngoài miền áp dụng (`ngoai_mien`). Mã kiểm ở `NADES_AGENT/nades_agent/mien_ap_dung.py`, ngưỡng đọc từ `NADES_AGENT/MIEN_AP_DUNG.json`.

1. Độ giống cấu trúc. Với mỗi cấu tử trừ nước, lấy Tanimoto lớn nhất (vân tay Morgan bán kính 2, 2048 bit) tới các chất của dữ liệu huấn luyện. Cấu tử chưa gặp có độ giống dưới ngưỡng thì kèm cảnh báo. Ngưỡng của từng mô hình đặt bằng luật "cận trên lớn nhất của nhóm (≥ 30 dòng) có RMSE ≥ 1,5 × RMSE nhóm giống nhất (≥ 50 dòng)" trên phần dư ngoài mẫu: nhiệt độ cộng tinh Tₑ 0,4, độ nhớt η 0,0, độ dẫn điện σ 0,4, độ tan CO₂ 0,5. Ngưỡng 0 của độ nhớt nghĩa là không nhóm độ giống nào đủ lệch để gắn cảnh báo vì chất lạ.
2. Khoảng dự đoán 90%: lượng tử 0,9 của sai số tuyệt đối ngoài mẫu theo từng nhóm độ giống, cộng trừ trên thang huấn luyện rồi đổi về đơn vị thường.
3. Nhiệt độ: với η, σ, CO₂, nhiệt độ ngoài dải của dữ liệu huấn luyện thì ngoài miền áp dụng. Tₑ không xét vì cột nhiệt độ của dữ liệu Tₑ là hằng 298,15 K.
4. Áp suất CO₂: ngoài dải dữ liệu huấn luyện thì ngoài miền áp dụng, thuộc vùng có dưới 10% điểm dữ liệu huấn luyện không quá 1,2 lần áp suất hỏi thì kèm cảnh báo.
5. Thành phần: với η, σ, CO₂, phần mol chất nhận ngoài dải dữ liệu huấn luyện thì ngoài miền áp dụng, thuộc vùng thưa dữ liệu thì kèm cảnh báo.
6. Thiếu nhiệt độ nóng chảy tinh khiết của một cấu tử thì Tₑ ngoài miền áp dụng và không báo số, vì khi che số này mọi mô hình Tₑ cho R² âm.
7. Tₑ và CO₂ chỉ học hỗn hợp hai cấu tử khô: hỗn hợp có nước, có ion kiểu chất lỏng ion, hoặc nhiều hơn hai cấu tử thì ngoài miền áp dụng. Với η, σ, chất lỏng ion chỉ có trong dữ liệu huấn luyện bổ trợ nên gắn cảnh báo.
8. Độ dẫn điện của hỗn hợp khô không có chất mang điện và không có cặp acid với base thì ngoài miền áp dụng.
9. Cấu tử không đạt tiêu chí NP-like (có kim loại, thuộc nhóm gây mẫn cảm H334, H317 hoặc danh sách chất độc) thì ngoài miền áp dụng.

Vùng biên trạng thái lỏng của Tₑ dùng RMSE ngoài mẫu 26,9 K.

## 5. Luật chọn mô hình

Mỗi tính chất có 28 ứng viên chạy trên cùng các phép chia và hạt giống: 18 mô hình đơn (ba thuật toán XGBoost, CatBoost, Random Forest nhân sáu biểu diễn), 7 mô hình ghép lấy trung bình dự đoán (E1 trên từng biểu diễn, E2 trên cả 18 mô hình đơn) và 3 mô hình chỉ dùng khối hỗ trợ. Mô hình được chọn là ứng viên có R² trung bình cao nhất. Ba mô hình chỉ dùng khối hỗ trợ được đưa vào danh sách ứng viên sau khi phân tích đóng góp của mô tả phân tử.

## 6. Hạn chế

* R² của σ thấp (0,250). R² nhỏ nhất âm ở độ dẫn điện σ và độ tan CO₂: có phép giữ riêng chất mà mô hình dự đoán kém hơn lấy giá trị trung bình.
* Mô hình η, σ học thêm dữ liệu chất lỏng ion từ NIST ILThermo, không có trong repo (`data/raw/DATA_SACH_FINAL/README.md`).
* Mô hình Tₑ đã học cả 160 dòng lấy từ bộ DESignSolvents (Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a). Kho đó không có giấy phép nên các dòng này không có trong repo, kể cả giá trị thật của chúng trong bảng dự đoán ngoài mẫu. Repo có 4.140 trong 4.300 dòng Tₑ, nên R² và sai số của Tₑ ở mục 2, 3 không tính lại được chỉ từ repo. Muốn học lại Tₑ đúng như bản công bố thì tự tải DESignSolvents rồi dựng lại bằng `dung_lai_du_lieu_day_du.py`, trong đó 56 dòng đề tài đã hiệu chỉnh theo bài gốc cần giá trị đã hiệu chỉnh mới khớp từng byte (`data/raw/DATA_SACH_FINAL/README.md`).
* Mô hình Tₑ phụ thuộc nhiệt độ nóng chảy tinh khiết tra bảng, thiếu số này thì không dự đoán.
* Mô hình CO₂ kém bền quanh 1 bar, công cụ Sàng lọc xếp hạng ở 5 bar và chỉ ghi 1 bar để đối chiếu.
* Dữ liệu tổng hợp từ văn liệu trộn nhiều phương pháp đo, không trọng số theo độ bất định thực nghiệm.
* Đánh giá dùng phép chia trên chính dữ liệu đã thu thập, chưa kiểm trên bộ dữ liệu độc lập bên ngoài.

## 7. Phiên bản thư viện khi huấn luyện

| Thư viện | Phiên bản |
|---|---|
| rdkit | 2024.03.5 |
| xgboost | 2.1.4 |
| catboost | 1.2.10 |
| sklearn | 1.3.2 |
| numpy | 1.24.4 |
| pandas | 2.0.3 |

Vân tay của mỗi gói (`ke_khai.json`, khóa `van_tay`) ghi các phiên bản này cùng băm mã lõi, dữ liệu, siêu tham số. Công cụ so vân tay trước khi nạp, nên cài đúng `requirements.txt`.
