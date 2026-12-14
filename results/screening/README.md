# Kết quả sàng lọc: 50 hỗn hợp ứng viên xếp đầu

Bốn bảng lấy từ hai lần sàng lọc toàn kho chính của công cụ Sàng lọc (sang_loc v1.7), sinh bằng mã từ tệp kết quả gốc: bỏ cột chỉ số nội bộ, cột trạng thái mô hình và họ thực vật của VietHerb, thêm mã hợp chất VIETHERB. Không có tên loài, tên Latin hay họ thực vật nào trong các bảng.

| Tệp | Hướng ứng dụng | Tập cặp được xếp hạng |
|---|---|---|
| `top50_chat_dien_ly_25C.csv` | chất điện ly, 25°C | mọi cặp qua lọc của kho |
| `top50_hap_thu_CO2_40C.csv` | hấp thụ, chuyển hóa và lưu trữ CO₂, 40°C, 5 bar | mọi cặp qua lọc của kho |
| `top50_NADES_chat_dien_ly_25C.csv` | chất điện ly, 25°C | chỉ cặp có cả hai cấu tử có căn cứ nguồn gốc tự nhiên |
| `top50_NADES_hap_thu_CO2_40C.csv` | hấp thụ CO₂, 40°C, 5 bar | chỉ cặp có cả hai cấu tử có căn cứ nguồn gốc tự nhiên |

## Điều kiện chạy

| Mục | Chất điện ly | Hấp thụ CO₂ |
|---|---|---|
| Nhiệt độ sàng lọc | 298,15 K (25°C) | 313,15 K (40°C) |
| Áp suất CO₂ | không áp dụng | 5 bar xếp hạng, 1 bar chỉ để đối chiếu |
| Tính chất mục tiêu | Độ dẫn điện σ (mS/cm) | Độ tan CO₂ (phần mol) |
| Ngưỡng độ nhớt | η không quá 100 mPa·s | η không quá 100 mPa·s |
| Số cặp khả dĩ (chất nhận mang điện ghép chất cho) | 110.055 | 110.055 |
| Số cặp thiếu nhiệt độ nóng chảy, không xếp hạng | 93.951 | 93.951 |
| Số cặp đủ nhiệt độ nóng chảy được chạy | 16.104 | 16.104 |
| Số cặp qua lọc thô theo nhiệt độ cộng tinh | 5.174 | 6.967 |
| Số cặp lỏng ở nhiệt độ sàng lọc | 2.909 | 4.528 |
| Số cặp đạt ngưỡng độ nhớt | 1.005 | 2.907 |
| Số cặp ngoài miền áp dụng | 0 | 0 |
| Số cặp vi phạm quy luật vật lý bị bỏ | 16 | 44 |
| Số cặp được xếp hạng | 989 | 2.863 |
| Số cặp đạt ngưỡng trong lượt chỉ NADES | 93 | 253 |
| Số cặp được xếp hạng trong lượt chỉ NADES | 76 | 231 |
| Chất có căn cứ nguồn gốc tự nhiên trong kho | 1.662 trên 1.951 | 1.662 trên 1.951 |

Kho cấu tử gồm chất của bốn bộ dữ liệu huấn luyện và chất của VietHerb đạt tiêu chí NP-like của đề tài. Bảng chính chỉ ghép chất nhận mang điện (muối, ion lưỡng tính) với chất cho trung tính có ít nhất một nhóm cho liên kết hydro. Cặp có chất thiếu nhiệt độ nóng chảy tinh khiết không được xếp hạng, vì khi thiếu số này mô hình Tₑ cho R² âm. Chất trung hòa sôi dưới 150°C và chất có phân loại hài hòa CMR loại 1A, 1B không được ghép (hai bảng rút gọn ở `data/processed/screening_library/`).

## Cách xếp hạng

Với mỗi cặp, công cụ xét các tỉ lệ 1:1, 1:2, 1:3, 1:4 và tỉ lệ cộng tinh dự đoán (khi điểm cộng tinh nằm trong 1:6 đến 6:1 và không ở đầu mút khoảng quét). Tỉ lệ chỉ đi tiếp khi hỗn hợp lỏng ở nhiệt độ sàng lọc, tức nhiệt độ cộng tinh dự đoán tại tỉ lệ đó không cao hơn nhiệt độ đó, và độ nhớt dự đoán không quá ngưỡng. Các dòng trong miền áp dụng hoặc kèm cảnh báo được xếp Pareto theo hai tiêu chí độ nhớt thấp và mục tiêu cao, mỗi cặp giữ tỉ lệ có hạng tốt nhất, trong cùng hạng xếp theo mục tiêu giảm dần rồi độ nhớt tăng dần. Ứng viên được kiểm quy luật vật lý theo thứ tự hạng. Cặp vi phạm ở tỉ lệ được chọn bị bỏ ở mọi tỉ lệ, các cặp còn lại được xếp Pareto lại, lặp tới khi mọi ứng viên trong danh sách đều đã qua kiểm. Bản chỉ NADES xếp hạng lại cùng cách trên tập cặp có cả hai cấu tử có căn cứ nguồn gốc tự nhiên (VietHerb, danh mục chất chuyển hóa sơ cấp tự nhiên của đề tài, nước), đọc lại dự đoán đã lưu của lần sàng lọc gốc.

## Mã VietHerb

Cột `ma_vietherb_hba`, `ma_vietherb_hbd` lấy từ cột `vn_id` của kho cấu tử VietHerb, khớp theo InChIKey đầy đủ tính bằng RDKit từ SMILES. Chỉ khi InChIKey đầy đủ không khớp mới khớp theo 14 ký tự đầu. Chỉ điền cho chất có nguồn VietHerb (cột `nguon_*` có chữ `vietherb`).

* `top50_chat_dien_ly_25C.csv`: 18 trên 100 chỗ cấu tử có nguồn VietHerb, cả 18 có mã, tất cả khớp theo InChIKey đầy đủ.
* `top50_hap_thu_CO2_40C.csv`: 24 trên 100 chỗ cấu tử có nguồn VietHerb, cả 24 có mã, tất cả khớp theo InChIKey đầy đủ.
* `top50_NADES_chat_dien_ly_25C.csv`: 52 trên 100 chỗ cấu tử có nguồn VietHerb, cả 52 có mã, tất cả khớp theo InChIKey đầy đủ.
* `top50_NADES_hap_thu_CO2_40C.csv`: 65 trên 100 chỗ cấu tử có nguồn VietHerb, cả 65 có mã, tất cả khớp theo InChIKey đầy đủ.

## Từ điển cột (data dictionary)

| Cột | Nghĩa | Đơn vị |
|---|---|---|
| `hba` | tên chất nhận liên kết hydro, cấu tử 1 (hydrogen bond acceptor name) |  |
| `hbd` | tên chất cho liên kết hydro, cấu tử 2 (hydrogen bond donor name) |  |
| `ti_le` | tỉ lệ phối trộn HBA:HBD được chọn cho cặp, tiền tố "cộng tinh" là tỉ lệ tại điểm cộng tinh dự đoán, làm tròn (molar ratio, "cộng tinh" marks the predicted eutectic ratio) |  |
| `x1_hba` | phần mol chất nhận (HBA mole fraction) | không thứ nguyên |
| `T_hoa_long_K` | nhiệt độ cộng tinh dự đoán của hỗn hợp khô tại tỉ lệ `ti_le`, tức điểm trên đường lỏng (predicted liquidus temperature) | K |
| `nguon_T` | cách lấy `T_hoa_long_K`: `du_doan` tại tỉ lệ cố định, `du_doan_eutectic` tại tỉ lệ cộng tinh dự đoán (source of the liquidus value) |  |
| `eta_mPas` | độ nhớt dự đoán ở nhiệt độ sàng lọc (predicted viscosity) | mPa·s |
| `muc_tieu` | tính chất mục tiêu dự đoán: độ dẫn điện ở 25°C với chất điện ly, độ tan CO₂ ở 40°C và 5 bar với hấp thụ CO₂ (predicted target property) | mS/cm hoặc phần mol CO₂ |
| `muc_tieu_doi_chieu` | chỉ ở bảng CO₂: độ tan dự đoán ở 1 bar, chỉ để đối chiếu, không dùng xếp hạng, rỗng ở bảng chất điện ly (CO₂ solubility at 1 bar, reference only) | phần mol CO₂ |
| `khoang_90_lo` | cận dưới khoảng dự đoán 90% của `muc_tieu`, cận dưới của độ dẫn điện cắt tại 0 (lower bound of the 90% prediction interval) | như `muc_tieu` |
| `khoang_90_hi` | cận trên khoảng dự đoán 90% của `muc_tieu` (upper bound of the 90% prediction interval) | như `muc_tieu` |
| `mien_te` | mức miền áp dụng của mô hình Tₑ: `trong_mien`, `can_than` (kèm cảnh báo), `ngoai_mien` (applicability domain level of the Tₑ model) |  |
| `mien_visc` | mức miền áp dụng của mô hình độ nhớt (domain level of the viscosity model) |  |
| `mien_muc_tieu` | mức miền áp dụng của mô hình mục tiêu (domain level of the target model) |  |
| `mien_chung` | mức xấu nhất trong ba mức trên (worst of the three levels) |  |
| `ly_do_mien` | lý do kèm cảnh báo hoặc ngoài miền áp dụng, nối bằng dấu gạch đứng (reasons for the domain level) |  |
| `do_giong_he` | độ giống cấu trúc của hỗn hợp với dữ liệu huấn luyện: với mỗi cấu tử lấy Tanimoto lớn nhất (vân tay Morgan bán kính 2, 2048 bit) tới các chất đã học, lấy nhỏ nhất trên các cấu tử, rồi nhỏ nhất trên ba mô hình, 1 là chất đã gặp (structural similarity to the training data) | 0 đến 1 |
| `cap_da_co_so_do` | cặp hai chất đã có giá trị thực nghiệm trong dữ liệu huấn luyện của ít nhất một tính chất (pair measured before) | đúng hoặc sai |
| `T_eu_K` | nhiệt độ cộng tinh dự đoán, rỗng khi `eu_o_bien` đúng (predicted eutectic temperature) | K |
| `x1_eu` | phần mol chất nhận tại điểm cộng tinh dự đoán (HBA mole fraction at the predicted eutectic) | không thứ nguyên |
| `eu_o_bien` | điểm thấp nhất của đường lỏng dự đoán nằm ở đầu mút khoảng quét hoặc ngoài khoảng 1:6 đến 6:1, nên không coi là điểm cộng tinh (minimum at the scan edge) | đúng hoặc sai |
| `hang_pareto_theo_dong` | hạng Pareto (độ nhớt thấp, mục tiêu cao) xét trên mọi cặp và tỉ lệ còn lại sau khi bỏ cặp vi phạm quy luật vật lý, trước khi mỗi cặp giữ một tỉ lệ (Pareto rank over all pair and ratio rows) |  |
| `hang_pareto` | hạng Pareto đánh số lại liên tiếp sau khi mỗi cặp giữ tỉ lệ có hạng tốt nhất, 1 là không bị cặp nào trội (Pareto rank, 1 = non-dominated) |  |
| `so_loai_cay_vn_hba` | số loài cây Việt Nam chứa chất nhận theo VIETHERB, 0 khi chất không có trong VietHerb (number of Vietnamese plant species reported in VIETHERB) | loài |
| `so_loai_cay_vn_hbd` | như trên, cho chất cho (same, for the HBD) | loài |
| `ma_vietherb_hba` | mã hợp chất trong cơ sở dữ liệu VIETHERB (`vn_id`) của chất nhận, nhiều mã nối bằng dấu gạch đứng, rỗng khi chất không đến từ VietHerb. Trích dẫn Nguyen-Vo và cộng sự 2019 (VIETHERB compound identifier) |  |
| `ma_vietherb_hbd` | như trên, cho chất cho (same, for the HBD) |  |
| `nguon_hba` | nguồn của chất nhận trong kho cấu tử: `du_lieu` (dữ liệu huấn luyện), `vietherb`, hoặc cả hai (origin of the component) |  |
| `nguon_hbd` | như trên, cho chất cho (same, for the HBD) |  |
| `nhanh_du_lieu_hba` | các tính chất có chất nhận trong dữ liệu huấn luyện: `te`, `visc`, `cond`, `co2` (properties whose training data contain the HBA) |  |
| `nhanh_du_lieu_hbd` | như trên, cho chất cho (same, for the HBD) |  |
| `smiles_hba` | SMILES của chất nhận |  |
| `smiles_hbd` | SMILES của chất cho |  |
| `co_tm_hba` | chất nhận có nhiệt độ nóng chảy tinh khiết mà mô hình Tₑ cần (pure-component melting point available) | đúng hoặc sai |
| `co_tm_hbd` | như trên, cho chất cho (same, for the HBD) | đúng hoặc sai |
| `ho_hoa_hoc_hba` | họ hóa học của chất nhận theo bộ phân loại của đề tài, `src/common/chem_family.py` (chemical family) |  |
| `ho_hoa_hoc_hbd` | họ hóa học của chất cho (chemical family of the HBD) |  |
| `long_o_298K` | chỉ ở bảng CO₂: hỗn hợp còn lỏng ở 25°C, tức `T_hoa_long_K` không quá 298,15 K (liquid at 25°C) | đúng hoặc sai |
| `vat_ly` | vi phạm quy luật vật lý làm loại ứng viên, rỗng ở mọi dòng vì ứng viên vi phạm đã bị loại trước khi lấy 50 dòng đầu (physics violations that remove a candidate) |  |
| `co_vat_ly` | cảnh báo vật lý chỉ đi kèm, không loại ứng viên, ví dụ nhánh giàu một cấu tử hạ điểm nóng chảy quá giới hạn tập hợp (physics warning flag only) |  |
| `shap_te` | ba đặc trưng có giá trị SHAP lớn nhất cho dự đoán Tₑ, kèm giá trị trên thang huấn luyện K. Đây là giải thích của mô hình, không phải cơ chế hóa lý (top three SHAP contributions) |  |
| `shap_eta` | như trên cho độ nhớt, thang huấn luyện log₁₀ η (same, for viscosity) |  |
| `shap_muc_tieu` | như trên cho tính chất mục tiêu, thang huấn luyện ln(1 + σ) hoặc ln x_CO₂ (same, for the target property) |  |

## Nguồn dữ liệu và trích dẫn

* Dự đoán đến từ bốn mô hình được chọn (`docs/MODEL_CARD.md`), học trên dữ liệu tổng hợp từ các bài báo gốc ghi ở cột `doi_chuan` của `data/raw/DATA_SACH_FINAL/`.
* Số loài cây và mã hợp chất lấy từ cơ sở dữ liệu VIETHERB: T.-H. Nguyen-Vo và cộng sự, J. Chem. Inf. Model. 2019, 59, 1 đến 9, doi 10.1021/acs.jcim.8b00399. Dùng hai cột này thì trích dẫn bài báo trên.
* Nhiệt độ sôi lấy từ PubChem (nguồn ký gửi ở `data/processed/screening_library/NGUON_DU_LIEU_T_SOI.md`), phân loại CMR hài hòa theo Phụ lục VI Quy định (EC) số 1272/2008, tra qua PubChem.
