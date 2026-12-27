# Bảng dùng cho công cụ Sàng lọc

| Tệp | Nội dung | Có trong repo |
|---|---|---|
| `T_SOI_UNG_VIEN.csv` | nhiệt độ sôi của 40 chất trung hòa sôi dưới 150°C bị loại khỏi ghép cặp, bản rút gọn, giấy phép CC BY-NC-SA 4.0, nguồn ở `NGUON_DU_LIEU_T_SOI.md` | có |
| `GHS_KHO.csv` | 14 chất có phân loại hài hòa gây ung thư, gây đột biến hoặc độc tính sinh sản loại 1A, 1B theo Phụ lục VI Quy định (EC) số 1272/2008 (CLP), tra qua PubChem, bản rút gọn chỉ gồm chất bị loại | có |
| `THU_VIEN_BA_TANG.csv.gz` | thư viện cấu tử ba tầng của bài báo, 82.010 chất, kèm nhiệt độ nóng chảy Tₘ dự đoán | có |
| `TM_THUC_NGHIEM_NGUON_MO.csv`, `TM_THUC_NGHIEM_PHI_THUONG_MAI.csv`, `T_SOI_THU_VIEN.csv`, `PHAN_LOAI_HAI_HOA.csv`, `SO_KHONG_DANG_LAI.csv` | giá trị thực nghiệm và phân loại nguy hại của thư viện, tách theo giấy phép của nguồn | có |

Bảng CMR rút gọn cho kết quả trùng bảng đầy đủ ở mọi chất, vì mã (`bang_cmr`) chỉ đọc các dòng `cmr_1ab` đúng. Cột: `inchikey`, `inchikey14`, `ten`, `cid` (PubChem), `cmr_hai_hoa` (mã cảnh báo nguy hại CMR hài hòa), `cmr_1ab`.

## Thư viện ba tầng

| Tầng | Nguồn | Số chất | Có Tₘ thực nghiệm | Chỉ có Tₘ dự đoán | Thiếu Tₘ |
|---|---|---|---|---|---|
| 1 | cấu tử của các DES đã công bố: dữ liệu huấn luyện, DESignSolvents, Faraji và cộng sự, Peng và cộng sự | 1.172 | 828 | 337 | 7 |
| 2 | hợp chất thiên nhiên từ COCONUT, ChEBI và LOTUS | 79.372 | 3.389 | 75.983 | 0 |
| 3 | VIETHERB, không trùng tầng 1 | 1.466 | 425 | 1.041 | 0 |

| Cột | Nghĩa |
|---|---|
| `inchikey`, `ten`, `smiles` | định danh chất |
| `tang`, `nguon` | tầng và nguồn của chất, khớp theo InChIKey đầy đủ, không có thì theo 14 ký tự đầu |
| `ma_vietherb` | mã hợp chất VIETHERB (`vn_id`), rỗng khi chất không có trong VIETHERB |
| `vai_hba` | đúng khi chất được ghép ở vai chất nhận |
| `loai_tm` | `thuc_nghiem`, `du_doan` hoặc `thieu`: loại Tₘ mà lần sàng lọc đã dùng |
| `tm_du_doan_K`, `rmse_du_kien_K` | Tₘ dự đoán và sai số dự kiến, K, chỉ ghi khi `loai_tm` là `du_doan` |
| `de_bay_hoi` | chất trung hòa sôi dưới 150°C, bị loại (496 chất) |
| `cmr_1ab` | chất có phân loại hài hòa CMR loại 1A, 1B, bị loại (84 chất) |
| `khong_np_like` | chất tầng 2 không đạt tiêu chí NP-like khi kiểm lại, bị loại trước khi xếp hạng (174 chất) |

Giá trị Tₘ và nhiệt độ sôi thực nghiệm nằm ở các tệp riêng, mô tả ở mục Giá trị thực nghiệm của thư viện.

Nguồn và giấy phép: COCONUT (CC0), ChEBI (CC BY 4.0), LOTUS (CC BY 4.0, doi 10.5281/zenodo.19360665), VIETHERB (doi 10.1021/acs.jcim.8b00399). Với DESignSolvents, Faraji và cộng sự, Peng và cộng sự, bảng chỉ ghi chất nào có mặt trong nguồn. Dùng lại bảng thì trích dẫn các nguồn trên.


## Giá trị thực nghiệm của thư viện

Trong 4.642 chất có Tₘ thực nghiệm, repo ghi giá trị của 4.548 chất. Mỗi giá trị khớp với một bản ghi của nguồn cho phép đăng lại, chênh dưới 0,06 K, hoặc lấy từ `data/training_v2/BANG_TM_HM.csv`. Điều khoản của từng nguồn đọc từ bản ghi PubChem tải tháng 12/2026.

| Tệp | Nội dung | Số chất | Giấy phép của tệp |
|---|---|---|---|
| `TM_THUC_NGHIEM_NGUON_MO.csv` | Tₘ (K) từ HSDB, PAC, OSHA, NIOSH (cơ quan của chính phủ Mỹ), ICSC (CC BY 4.0), Wikidata (CC0) và `BANG_TM_HM.csv` | 2.774 | CC BY 4.0 |
| `TM_THUC_NGHIEM_PHI_THUONG_MAI.csv` | Tₘ (K) chỉ có ở HMDB (dùng thương mại phải xin phép) và DrugBank (CC BY-NC 4.0) | 1.774 | CC BY-NC 4.0, dùng thương mại số của HMDB phải xin phép HMDB |
| `T_SOI_THU_VIEN.csv` | nhiệt độ sôi ở 1 atm (°C), trung vị các số hợp lệ trên PubChem, một số chất lấy từ Wikidata | 2.123 | CC BY-NC-SA 4.0 |
| `PHAN_LOAI_HAI_HOA.csv` | mã cảnh báo nguy hại hài hòa theo Phụ lục VI Quy định (EC) số 1272/2008 (CLP), tra qua PubChem | 503 | CC BY 4.0, nguồn EUR-Lex |
| `SO_KHONG_DANG_LAI.csv` | chất có số mà nguồn không cho phép đăng lại hoặc chưa rõ điều khoản, chỉ ghi tên nguồn | 94 giá trị Tₘ, 70 nhiệt độ sôi | MIT |

Cột chung: `inchikey`, `ten`, `tang`. Cột `nguon` ghi các nguồn có đúng giá trị đó, nối bằng dấu gạch đứng. Với nhiệt độ sôi, cột này ghi các nguồn đã góp số vào trung vị. `dai_luong` là `Tm` hoặc `t_soi`. Trong bảng phân loại, `cach_khop` là `inchikey` khi mã thuộc đúng chất, `khung` khi mã thuộc một đồng phân lập thể có cùng 14 ký tự đầu của InChIKey (chỉ ghi cho chất bị công cụ loại vì CMR).

Các giấy phép trên chỉ áp cho từng tệp dữ liệu, không đổi giấy phép MIT của mã. Khi dùng lại, trích dẫn PubChem, Wikidata và nguồn ở cột `nguon`.

Điều kiện để chạy một lần sàng lọc mới nằm ở README gốc của repo, mục Chạy sàng lọc.
