# Nguồn và giấy phép của bảng nhiệt độ sôi rút gọn `T_SOI_UNG_VIEN.csv`

Bảng gồm 40 chất trung hòa có nhiệt độ sôi ở 1 atm dưới 150°C. Công cụ Sàng lọc không dùng các chất này làm cấu tử ghép cặp (cột `de_bay_hoi`), vì dung môi dễ bay hơi thoát dần khỏi hỗn hợp khi sử dụng và làm đổi tỉ lệ phối trộn. Bảng đầy đủ của đề tài tra 1.853 chất, 322 chất có số, nhưng kết quả sàng lọc chỉ phụ thuộc tập chất bị loại, nên repo chỉ đưa 40 chất này. Bộ dựng repo đã kiểm: dựng kho cấu tử bằng bảng rút gọn cho cột `de_bay_hoi` trùng bảng đầy đủ ở mọi chất (40 chất dễ bay hơi trong kho 1.951 chất).

## Cột

| Cột | Nghĩa |
|---|---|
| `inchikey`, `inchikey14` | InChIKey đầy đủ và 14 ký tự đầu (khối khung) của chất |
| `ten` | tên chất |
| `t_soi_C` | nhiệt độ sôi ở 1 atm, °C |
| `cid` | mã hợp chất PubChem (CID) |
| `nguon_so` | các nguồn ký gửi trên PubChem có giá trị nhiệt độ sôi của chất, nối bằng dấu gạch đứng |
| `soat_tay` | ghi chú soát tay, rỗng ở cả 40 chất |

## Nguồn số liệu

Số nhiệt độ sôi lấy từ PubChem (National Center for Biotechnology Information, https://pubchem.ncbi.nlm.nih.gov, tra tháng 10/2026). PubChem tổng hợp số từ nhiều nguồn ký gửi, mỗi nguồn có điều kiện dùng lại riêng, đọc từ siêu dữ liệu tham chiếu của PubChem:

| Nguồn ký gửi | Điều kiện dùng lại | Số chất trong bảng có nguồn này |
|---|---|---|
| Hazardous Substances Data Bank (NLM) | tài liệu của chính phủ Mỹ, thường thuộc phạm vi công cộng | 35 |
| PAC Chemical Database (DOE) | tài liệu của chính phủ Mỹ, thường thuộc phạm vi công cộng | 30 |
| NIOSH | tài liệu của chính phủ Mỹ, thường thuộc phạm vi công cộng | 25 |
| OSHA | tài liệu của chính phủ Mỹ, thường thuộc phạm vi công cộng | 0 |
| International Chemical Safety Cards (ILO, WHO) | CC BY 4.0 | 30 |
| DrugBank | CC BY-NC 4.0 | 9 |
| Human Metabolome Database | dùng tự do, dùng thương mại phải xin phép | 21 |
| JECFA (FAO, WHO) | CC BY-NC-SA 3.0 IGO | 25 |
| CAMEO Chemicals (NOAA) | theo điều khoản riêng của NOAA | 35 |

Trong 40 chất, 37 chất có ít nhất một nguồn thuộc nhóm dùng tự do (HSDB, OSHA, PAC, NIOSH, ICSC), 3 chất chỉ có số từ HMDB.

## Giấy phép của tệp dữ liệu này

Vì có nguồn phi thương mại và chia sẻ tương tự (DrugBank, JECFA), tệp `T_SOI_UNG_VIEN.csv` phát hành theo giấy phép CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/). Giấy phép này chỉ áp cho tệp dữ liệu, không đổi giấy phép MIT của mã. Khi dùng lại, trích dẫn PubChem và nguồn ký gửi ghi ở cột `nguon_so`.
