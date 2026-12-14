# Bảng dùng cho công cụ Sàng lọc

| Tệp | Nội dung | Có trong repo |
|---|---|---|
| `T_SOI_UNG_VIEN.csv` | nhiệt độ sôi của 40 chất trung hòa sôi dưới 150°C bị loại khỏi ghép cặp, bản rút gọn, giấy phép CC BY-NC-SA 4.0, nguồn ở `NGUON_DU_LIEU_T_SOI.md` | có |
| `GHS_KHO.csv` | 14 chất có phân loại hài hòa gây ung thư, gây đột biến hoặc độc tính sinh sản loại 1A, 1B theo Phụ lục VI Quy định (EC) số 1272/2008 (CLP), tra qua PubChem, bản rút gọn chỉ gồm chất bị loại | có |
| `vietherb_component_pool_v3.csv` | kho cấu tử dựng từ cơ sở dữ liệu VIETHERB và dữ liệu huấn luyện | không, nằm ngoài gói công khai |
| `TM_UNG_VIEN_VIETHERB.csv` | nhiệt độ nóng chảy của chất ứng viên, đầu vào của mô hình Tₑ khi chất không có trong `data/training_v2/BANG_TM_HM.csv` | chưa, đi cùng kho VietHerb |

Bảng CMR rút gọn cho kết quả trùng bảng đầy đủ ở mọi chất, vì mã (`bang_cmr`) chỉ đọc các dòng `cmr_1ab` đúng. Cột: `inchikey`, `inchikey14`, `ten`, `cid` (PubChem), `cmr_hai_hoa` (mã cảnh báo nguy hại CMR hài hòa), `cmr_1ab`.

Chạy lần sàng lọc mới cần thêm hai tệp chưa có ở trên (xem README ở gốc repo, mục Chạy sàng lọc).
