# NADES-ML-VietNam: Data, Machine Learning Models and Screening Tool for Natural Deep Eutectic Solvents of the NADES-Agent Project

[![kiem-tra](https://github.com/LeonNguyenAn/NADES-ML-VietNam/actions/workflows/kiem_tra.yml/badge.svg)](https://github.com/LeonNguyenAn/NADES-ML-VietNam/actions/workflows/kiem_tra.yml)

Version 1.1.0. Tài liệu tiếng Việt ở [phần dưới](#tài-liệu-tiếng-việt).

## Overview

The data, models and screening cover deep eutectic solvents (DES) in general, natural deep eutectic solvents (NADES) included. This repository accompanies the article "NADES-Agent: a reliability-aware language-model assistant for deep eutectic solvent design in electrolytes and CO₂ capture" (manuscript submitted in 2026) and holds the machine learning part of the master's thesis "NADES-Agent: Retrieval, prediction and screening of natural deep eutectic solvents using a large language model integrated with property prediction tools". It contains the training data for four properties (eutectic temperature, viscosity, electrical conductivity, CO₂ solubility), the four selected models, the code that retrains exactly these models, the screening and property tools (no LLM, no API key), a quick prediction script and the top 50 candidates of the two main screening runs (electrolytes at 25°C, CO₂ absorption at 40°C and 5 bar), plus NADES-only lists.

* Install with Python 3.8 and `pip install -r requirements.txt`. Versions are pinned because each model package records the library versions and the tools refuse a mismatch.
* Quick prediction: `python du_doan_nhanh.py --ten-hba "choline chloride" --ten-hbd glycerol --ti-le 1:2 --T 40`.
* Retrain a model member: `python src/training_v2/xuat_mo_hinh_winner.py --nhanh te --thuat-toan rf --nen morgan_only`, then compare `van_tay`, `bam_du_lieu`, `bam_mo_hinh` in `ke_khai.json` with the shipped package.
* Rows taken from NIST ILThermo (viscosity 2,734 rows, conductivity 2,676 rows) are not redistributed. The published viscosity and conductivity models were trained with them. Users with ILThermo access can rebuild the exact full files from the identifier files (positions, sources, components, conditions, no measured values) with `dung_lai_du_lieu_day_du.py`, which checks the data hash recorded in the model packages.
* Rows taken from the DESignSolvents dataset (160 eutectic temperature rows, Odegova et al., Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a, repository without a licence) are not redistributed either. The public eutectic temperature file has 4,140 of the 4,300 rows the published model was trained on, and the true values of these rows are also removed from the out-of-sample tables, so the eutectic temperature R² and errors cannot be recomputed from the repository alone. To retrain exactly, download `Melting_temperature.csv` from the DESignSolvents repository and run `dung_lai_du_lieu_day_du.py --nhanh te --designsolvents Melting_temperature.csv`. 56 rows were later corrected against the original papers and differ from DESignSolvents, so the exact file also needs those corrected values (identifier file `DESIGNSOLVENTS_DINH_DANH_*.csv`, flag column `gia_tri_khac_designsolvents`).
* Version 1.1.0 updates the screening tool to v1.12, adds the three-tier component library (82,010 compounds) with predicted melting temperatures, and replaces the four top 50 lists with those of the paper. Training data and the four models are the same as in version 1.0.2, which removed the DESignSolvents rows.
* The 224.5 MB random forest member of the viscosity model is attached separately to the Zenodo record of this repository, DOI 10.5281/zenodo.23885407 (all versions), which is also the DOI to cite.
* The three-tier component library is in `data/processed/screening_library/THU_VIEN_BA_TANG.csv.gz` (COCONUT, CC0, ChEBI and LOTUS, CC BY 4.0, VIETHERB, and published DES components, with the source of each compound). Measured melting and boiling points and harmonised CLP hazard codes are in separate files of the same folder, split by source licence: open sources (CC BY 4.0), HMDB and DrugBank (CC BY-NC 4.0), and boiling points (CC BY-NC-SA 4.0). Values that cannot be redistributed are listed by compound and source only in `SO_KHONG_DANG_LAI.csv`.
* Out-of-sample predictions of every split are in `results/du_doan_ngoai_mau/`. `python tinh_lai_hieu_nang.py` recomputes the published metrics from them (the eutectic temperature R² and errors only with the full file, option `--du-lieu-te`), and `python kiem_tra_nhanh.py` (also run by GitHub Actions) checks the repo. `SHA256SUMS.txt` lists the SHA-256 of every file.
* Web app: https://nades-agent.streamlit.app. Code is MIT licensed. `data/processed/screening_library/T_SOI_UNG_VIEN.csv` is CC BY-NC-SA 4.0 (sources in `NGUON_DU_LIEU_T_SOI.md`). Data rows keep the DOI of the original paper (`doi_chuan`), please cite the original papers and VIETHERB (doi 10.1021/acs.jcim.8b00399).

## How to cite

B. A. Nguyen, T. T. Vu, M.-T. Le-Ngoc, L. N. Tran, H.-S. Le-Van, and T. H. Pham, "NADES-ML-VietNam: Data, Machine Learning Models and Screening Tool for Natural Deep Eutectic Solvents of the NADES-Agent Project," version 1.1.0, Zenodo, 2026, doi: [10.5281/zenodo.23885407](https://doi.org/10.5281/zenodo.23885407)

Please also cite the original papers of the data (column `doi_chuan`).

## Tài liệu tiếng Việt

**NADES-Agent: Tra cứu, dự đoán và sàng lọc dung môi eutectic sâu tự nhiên bằng mô hình ngôn ngữ lớn tích hợp công cụ dự đoán tính chất**

Huy hiệu trên trỏ tới kết quả kiểm tự động của GitHub Actions.

Kho mã công khai của đề tài luận văn thạc sĩ cùng tên và của bài báo "NADES-Agent: a reliability-aware language-model assistant for deep eutectic solvent design in electrolytes and CO₂ capture" (đã nộp năm 2026). Kho chứa phần học máy và công cụ sàng lọc của đề tài, đủ để dùng lại bốn mô hình dự đoán tính chất của dung môi eutectic sâu (DES) và dung môi eutectic sâu tự nhiên (NADES), học lại đúng bốn mô hình đó, và đọc danh sách ứng viên đã sàng lọc cho hai hướng ứng dụng: chất điện ly, và hấp thụ, chuyển hóa và lưu trữ CO₂.

Dữ liệu, mô hình và phần sàng lọc xét DES nói chung, gồm cả NADES. Tên NADES-Agent ứng với thư viện hợp chất thiên nhiên và các bảng xếp hạng chỉ NADES.

Bốn tính chất: nhiệt độ cộng tinh Tₑ (đo tại từng thành phần trên đường lỏng, K), độ nhớt η (mPa·s), độ dẫn điện σ (mS/cm) và độ tan CO₂ (phần mol). Trợ lý NADES-Agent, phần mô hình ngôn ngữ lớn điều phối các công cụ, chạy ở ứng dụng web và không nằm trong kho này. Mã trong kho không gọi mô hình ngôn ngữ lớn và không cần khóa API.

## Ứng dụng web

https://nades-agent.streamlit.app

## Nội dung

```
data/raw/DATA_SACH_FINAL/            dữ liệu huấn luyện bốn tính chất (η, σ bỏ dòng NIST ILThermo, Tₑ bỏ dòng DESignSolvents)
data/training_v2/BANG_TM_HM.csv      nhiệt độ nóng chảy, nhiệt nóng chảy chất tinh khiết (đầu vào mô hình Tₑ)
data/tu_dien_chat/                   từ điển tên chất sang SMILES của đề tài
data/processed/screening_library/    thư viện cấu tử ba tầng kèm Tₘ dự đoán, bảng rút gọn chất dễ bay hơi và chất CMR
results/modeling_18model_v2/         bốn mô hình được chọn, thành viên mô hình ghép, tom_tat.json
results/screening/                   50 hỗn hợp ứng viên xếp đầu của hai lần sàng lọc chính và bản chỉ NADES
src/                                 dựng đặc trưng, huấn luyện, xuất mô hình
NADES_AGENT/                         công cụ Sàng lọc và công cụ Tính chất (không có phần LLM)
du_doan_nhanh.py                     dự đoán nhanh một hỗn hợp hai cấu tử
dung_lai_du_lieu_day_du.py           dựng lại dữ liệu đầy đủ (η, σ cần NIST ILThermo, Tₑ cần DESignSolvents)
results/du_doan_ngoai_mau/           dự đoán ngoài mẫu từng phép chia của bốn mô hình
tinh_lai_hieu_nang.py                tính lại hiệu năng công bố từ dự đoán ngoài mẫu
results/kiem_quy_luat_vat_ly/        dự đoán ngoài mẫu của bốn mô hình mốc, số công bố của phép kiểm quy luật vật lý
kiem_quy_luat_vat_ly.py              tính lại phép kiểm quy luật vật lý trên chất chưa gặp
kiem_tra_nhanh.py                    kiểm nhanh repo (GitHub Actions chạy tệp này)
.github/workflows/kiem_tra.yml       quy trình kiểm tự động trên GitHub Actions
SHA256SUMS.txt                       băm SHA-256 của mọi tệp trong repo
docs/MODEL_CARD.md                   thẻ mô hình
```

Mã giữ nguyên bố cục thư mục của dự án gốc để chạy không phải sửa đường dẫn.

## Cài đặt

Đã kiểm trên Python 3.8. Phiên bản thư viện ghim đúng bản đã huấn luyện mô hình: vân tay trong `ke_khai.json` của mỗi mô hình ghi phiên bản thư viện, lệch phiên bản thì công cụ từ chối nạp mô hình.

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate          # Linux, macOS
pip install -r requirements.txt
```

Thành viên Random Forest của mô hình độ nhớt (`mo_hinh.joblib`, 224.466.850 byte) vượt giới hạn tệp của GitHub nên được đính kèm riêng ở bản ghi Zenodo của kho (https://doi.org/10.5281/zenodo.23885407). Tải về, kiểm SHA-256 và đặt đúng đường dẫn theo `results/modeling_18model_v2/visc/rf__rdkit_only_peoe/MO_HINH_WINNER/TAI_MO_HINH.md`.

## Dự đoán nhanh một hỗn hợp

```
python du_doan_nhanh.py --ten-hba "choline chloride" --ten-hbd glycerol --ti-le 1:2 --T 40
python du_doan_nhanh.py --smiles-hba "C[N+](C)(C)CCO.[Cl-]" --smiles-hbd "OCC(O)CO" --ti-le 1:2 --T 40 --P 5
python du_doan_nhanh.py --ten-hba betaine --ten-hbd glycerol --ti-le 1:2 --T 25 --tinh-chat te,visc --json
```

Script dùng đúng đường dự đoán của công cụ Tính chất (`NADES_AGENT/nades_agent/tinh_chat.py`): định danh, phân loại NADES, tra giá trị thực nghiệm trong dữ liệu huấn luyện, miền áp dụng, đường lỏng và điểm cộng tinh, η, σ, độ tan CO₂ kèm khoảng dự đoán 90% và kiểm quy luật vật lý. Tên chất chỉ được nhận khi từ điển của đề tài hoặc tên cấu tử trong dữ liệu huấn luyện đọc ra một cấu trúc duy nhất, script không tra mạng. Khi chưa có thành viên η tải từ Zenodo, script bỏ qua độ nhớt và in hướng dẫn tải. Bản repo khác bản trên máy tác giả ở ba điểm, script in ra mỗi lần chạy. Phần tra giá trị thực nghiệm và miền áp dụng của η, σ dùng bản dữ liệu không có dòng ILThermo, của Tₑ dùng bản không có dòng DESignSolvents. Khi chưa có kho VietHerb, căn cứ nguồn gốc tự nhiên chỉ xét danh mục chất chuyển hóa tự nhiên của đề tài, nên chất chỉ có trong VietHerb bị xếp là chưa soát GHS. Khi chưa có bảng nhiệt độ nóng chảy của chất ứng viên, chất chỉ có số trong bảng này bị coi là thiếu nhiệt độ nóng chảy và Tₑ của hỗn hợp chứa chất đó không được báo. Tệp thành viên η đã tải đặt ở chỗ khác thì chỉ tới bằng `--mo-hinh-eta-rf`.

## Học lại bốn mô hình

Mỗi lệnh học lại một thành viên trên toàn bộ dữ liệu với đúng siêu tham số đã tối ưu (`src/training_v2/cau_hinh.py`), rồi ghi gói mới đè lên thư mục `MO_HINH_WINNER` của chính cấu hình đó. Chép gói công bố ra chỗ khác trước khi chạy để còn so. Mô hình ghép E1 là trung bình dự đoán của ba thành viên, nên học lại ba thành viên là đủ.

```
python src/training_v2/xuat_mo_hinh_winner.py --nhanh te --thuat-toan catboost --nen morgan_only
python src/training_v2/xuat_mo_hinh_winner.py --nhanh te --thuat-toan xgb --nen morgan_only
python src/training_v2/xuat_mo_hinh_winner.py --nhanh te --thuat-toan rf --nen morgan_only
python src/training_v2/xuat_mo_hinh_winner.py --nhanh visc --thuat-toan catboost --nen rdkit_only --peoe
python src/training_v2/xuat_mo_hinh_winner.py --nhanh visc --thuat-toan xgb --nen rdkit_only --peoe
python src/training_v2/xuat_mo_hinh_winner.py --nhanh visc --thuat-toan rf --nen rdkit_only --peoe
python src/training_v2/xuat_mo_hinh_winner.py --nhanh cond --thuat-toan catboost --nen rdkit_only
python src/training_v2/xuat_mo_hinh_winner.py --nhanh co2 --thuat-toan rf --nen rdkit_only
```

Lệnh trên đối chiếu vân tay hiện hành (dữ liệu, mã lõi, khai báo, siêu tham số, phiên bản thư viện) với `tom_tat.json` của cấu hình và từ chối xuất khi lệch. Với CO₂ dữ liệu trong repo trùng từng byte bản đã học. Với η, σ dữ liệu trong repo thiếu dòng NIST ILThermo, với Tₑ dữ liệu trong repo thiếu dòng DESignSolvents, nên lệnh dừng ở bước này (vân tay lệch ở `bam_du_lieu` và `n_dong`). Học lại Tₑ, η, σ cần dựng lại bản đầy đủ trước (mục Dựng lại đủ dữ liệu ở dưới).

So gói học lại với gói công bố (thay đường dẫn cho đúng):

```
python -c "import json,sys; a,b=[json.load(open(p,encoding='utf-8')) for p in sys.argv[1:3]]; print({k: a[k]==b[k] for k in ('van_tay','bam_du_lieu','bam_mo_hinh')})" goc/ke_khai.json results/modeling_18model_v2/te/rf__morgan_only/MO_HINH_WINNER/ke_khai.json
```

`van_tay` và `bam_du_lieu` trùng nghĩa là gói mới học đúng dữ liệu, mã và siêu tham số của gói công bố. `bam_mo_hinh` là 16 ký tự đầu SHA-256 của tệp mô hình, trùng khi tệp ghi ra trùng từng byte. Việc học lại chưa được chạy trong repo này, nên chưa khẳng định được tệp mô hình trùng từng byte trên máy khác. Khi `bam_mo_hinh` khác, so dự đoán của hai tệp trên cùng ma trận đặc trưng (`src/training_v2/dac_trung.py`, hàm `dung_dac_trung`).

`src/training_v2/tinh_ensemble.py` tính chỉ số của mô hình ghép E1 từ dự đoán ngoài mẫu đã lưu của ba thành viên, đọc theo bố cục thư mục của lưới 28 ứng viên (lưới không có trong repo). Chỉ số E1 công bố nằm ở `results/modeling_18model_v2/te/ENSEMBLE__E1__morgan_only/tom_tat.json` và `results/modeling_18model_v2/visc/ENSEMBLE__E1__rdkit_only_peoe/tom_tat.json`.

### Tính lại hiệu năng công bố

Thư mục `results/du_doan_ngoai_mau/` có dự đoán ngoài mẫu của mọi thành viên bốn mô hình trên mọi phép chia và hạt giống, mỗi dòng gắn vị trí của nó trong tệp dữ liệu của repo. Lệnh dưới tính lại từ các bảng này R² từng phép chia, R² trung bình trên chất chưa gặp, R² nhỏ nhất, chỉ số của mô hình ghép E1 và sai số gộp trên chất chưa gặp, rồi so với số công bố. Cách đọc ở `results/du_doan_ngoai_mau/README.md`.

```
python tinh_lai_hieu_nang.py
```

Dòng Tₑ lấy từ DESignSolvents có vào tập kiểm tra nhưng giá trị thật của chúng không có trong repo, nên R² và sai số của Tₑ không tính lại được chỉ từ repo. Trên repo lệnh trên cho 620 số so, 489 MATCH, 0 khớp trong sai số làm tròn, 131 chưa tính lại được (đều thuộc Tₑ), 0 KHÁC. Với tệp Tₑ đầy đủ (`--du-lieu-te`) bộ dựng repo tính lại được 620 số, 620 MATCH, 0 KHÁC.

| Tính chất | Mô hình | R² (`r2_thuc_dung`) | R² nhỏ nhất |
|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | `E1__morgan_only` | 0,834 | 0,681 |
| Độ nhớt η | `E1__rdkit_only_peoe` | 0,827 | 0,696 |
| Độ dẫn điện σ | `catboost__rdkit_only` | 0,250 | -0,860 |
| Độ tan CO₂ | `rf__rdkit_only` | 0,538 | -0,905 |

Chỉ số chọn mô hình là R², tính trung bình trên các phép chia đủ dữ liệu giữ riêng chất ở vai chất nhận, chất cho hoặc cả hai (trong mã và `tom_tat.json` là khóa `r2_thuc_dung`). Định nghĩa, sai số, miền áp dụng và luật chọn ở `docs/MODEL_CARD.md`.

### Kiểm quy luật vật lý trên chất chưa gặp

Lệnh dưới tính lại phép kiểm ở Mục 3.5 và 4.3 của bài báo từ dữ liệu và dự đoán ngoài mẫu của repo: tỉ lệ dãy dữ liệu có dự đoán đổi đúng chiều theo nhiệt độ, áp suất, năng lượng hoạt hóa biểu kiến, độ dốc theo áp suất, hình dạng đường lỏng, so với mô hình mốc chỉ dùng phần mol và điều kiện đo. Cách đọc ở `results/kiem_quy_luat_vat_ly/README.md`.

```
python kiem_quy_luat_vat_ly.py
```

## Chạy sàng lọc

```
python NADES_AGENT/sang_loc.py --huong dien_ly                 # chất điện ly, 25 °C, η ≤ 100 mPa·s
python NADES_AGENT/sang_loc.py --huong co2                     # hấp thụ CO₂, 40 °C, xếp hạng ở 5 bar
python NADES_AGENT/sang_loc.py --huong dien_ly --gioi-han-cap 500   # chạy thử trên 500 cặp
```

Kết quả của bài báo chạy bằng công cụ Sàng lọc v1.12 với hai biến môi trường `NADES_KHO=ba_tang` và `NADES_NGUON_TM=co_du_doan`. Repo có danh sách 82.010 chất của thư viện ba tầng và Tₘ dự đoán (`data/processed/screening_library/THU_VIEN_BA_TANG.csv.gz`). Cùng thư mục có Tₘ thực nghiệm của 4.548 trên 4.642 chất, nhiệt độ sôi và phân loại nguy hại, tách tệp theo giấy phép của nguồn. 94 giá trị Tₘ còn lại chỉ ghi tên nguồn (`data/processed/screening_library/SO_KHONG_DANG_LAI.csv`). Các bảng này để người đọc kiểm đầu vào của lần sàng lọc, chưa ở định dạng mà công cụ đọc trực tiếp. Công cụ còn so băm dữ liệu Tₑ, η, σ với kê khai mô hình như mã học lại, nên với bản công khai công cụ dừng ở mô hình Tₑ, η, σ cho tới khi dựng lại bản đầy đủ (mục dưới). Vì vậy repo công bố kết quả của hai lần sàng lọc chính đã chạy, gói công khai chưa chạy lại được lần sàng lọc mới.

## Kết quả sàng lọc

Thư mục `results/screening/` có 50 hỗn hợp ứng viên xếp đầu của lần sàng lọc chất điện ly ở 25°C và lần sàng lọc hấp thụ CO₂ ở 40°C, 5 bar, cả hai lấy ngưỡng độ nhớt 100 mPa·s, cùng bản xếp hạng lại chỉ trên cặp NADES. Danh sách chính gồm phần lớn muối amoni (42 trên 50 chất nhận ở lần sàng lọc chất điện ly, 21 trên 50 ở lần sàng lọc CO₂ thuộc nhóm amoni). Trong 50 cặp của mỗi lần sàng lọc, không cặp nào có cả hai cấu tử có căn cứ nguồn gốc tự nhiên, các cặp còn lại mang nhãn "DES đạt NP-like". Hai bảng chỉ NADES giữ riêng cặp mà cả hai cấu tử có căn cứ nguồn gốc tự nhiên (VietHerb, danh mục chất chuyển hóa sơ cấp tự nhiên của đề tài, nước). Từ điển cột, điều kiện chạy và cách xếp hạng ở `results/screening/README.md`.

## Dữ liệu

| Tính chất | Số dòng bản đầy đủ (mô hình đã học) | Số dòng trong repo | Dòng NIST ILThermo đã bỏ | Dòng DESignSolvents đã bỏ | Số nguồn trong repo | Dòng có DOI trong repo |
|---|---|---|---|---|---|---|
| Nhiệt độ cộng tinh Tₑ | 4.300 | 4.140 | 0 | 160 | 161 | 4.013 |
| Độ nhớt η | 18.638 | 15.904 | 2.734 | 0 | 291 | 15.904 |
| Độ dẫn điện σ | 6.665 | 3.989 | 2.676 | 0 | 82 | 3.989 |
| Độ tan CO₂ | 3.923 | 3.923 | 0 | 0 | 64 | 3.923 |

Dữ liệu tổng hợp từ văn liệu. Mỗi dòng giữ cột `doi_chuan` của nguồn gốc: DOI của bài báo, riêng luận án ghi ISBN hoặc mã luận án (nhiệt độ cộng tinh Tₑ có 121 dòng ghi ISBN và 6 dòng ghi mã luận án). Dùng lại dữ liệu thì trích dẫn các nguồn gốc. Mô hình η và σ công bố đã học thêm dữ liệu chất lỏng ion từ NIST ILThermo (NIST Standard Reference Database 147). Dữ liệu này không được phân phối lại nên không có trong repo, người cần thì tự lấy từ ILThermo. Chi tiết ở `data/raw/DATA_SACH_FINAL/README.md`.

### Dòng DESignSolvents không được phân phối lại

Mô hình Tₑ công bố đã học cả 160 dòng lấy từ bộ DESignSolvents (Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a, kho https://github.com/acid-design-lab/DESignSolvents). Kho này không kèm giấy phép nên repo không phân phối lại các dòng đó: tệp Tₑ trong repo có 4.140 dòng, bản đầy đủ mô hình đã học có 4.300 dòng. Giá trị thật của các dòng này cũng được bỏ khỏi bảng dự đoán ngoài mẫu. Muốn học lại Tₑ đúng như bản công bố, người dùng tự tải DESignSolvents (trích dẫn bài trên) rồi dựng lại bằng `dung_lai_du_lieu_day_du.py` (mục Dựng lại đủ dữ liệu ở dưới). Tệp định danh, cột cờ và băm ở `data/raw/DATA_SACH_FINAL/README.md`.

## Dựng lại đủ dữ liệu

Repo bỏ hai nhóm dòng không được phân phối lại: dòng NIST ILThermo của η, σ và dòng DESignSolvents của Tₑ. Hai mục dưới chỉ cách dựng lại bản đầy đủ mà mô hình đã học bằng cùng một script, `dung_lai_du_lieu_day_du.py`.

### η, σ (cần quyền dùng NIST ILThermo)

Mô hình độ nhớt và độ dẫn điện công bố học trên bản dữ liệu có thêm 2.734 (độ nhớt η) và 2.676 (độ dẫn điện σ) dòng chất lỏng ion lấy từ NIST ILThermo (NIST Standard Reference Database 147). Điều khoản của NIST không cho phân phối lại các giá trị này, nên repo bỏ chúng khỏi hai tệp dữ liệu. Cũng vì thế băm của hai tệp công khai khác `bam_du_lieu` mà kê khai mô hình ghi, và các công cụ so băm này sẽ dừng ở η, σ.

Mỗi dòng bị bỏ có một dòng trong tệp định danh `data/raw/DATA_SACH_FINAL/ILTHERMO_DINH_DANH_<tên tệp dữ liệu>.csv`: `vi_tri_dong` (vị trí tính từ 0 trong tệp đầy đủ) cùng các cột định danh và điều kiện của tệp gốc, như mã dòng nguồn (`source_row_id`, `record_id`, `des_id`), tên và SMILES cấu tử, phần mol `x1` đến `x3`, `temperature_k`, `target_unit`, `doi_chuan`. Tệp định danh không có giá trị đo hay độ bất định. Các cột đã bỏ: độ nhớt η `target_value`, `error_raw`, `master_property_value_x` · độ dẫn điện σ `uncertainty_raw`, `conductivity_us_cm_1_original`, `target_value`.

Theo chính các tệp, các dòng này ghi `doi_chuan` là `CSDL:ILThermo-NIST`, `source_dataset` là `YueGroup-IL-ILThermo-2025`, `source_file` là `YueGroup-IL-Ionicity-Paper`. Nghĩa là số liệu đi từ ILThermo qua một bộ tổng hợp mang các nhãn trên, repo không có thêm thông tin trích dẫn nào về bộ tổng hợp đó.

Các bước:

```
python dung_lai_du_lieu_day_du.py --nhanh visc --mau gia_tri_visc.csv
python dung_lai_du_lieu_day_du.py --nhanh visc --gia-tri gia_tri_visc.csv
python dung_lai_du_lieu_day_du.py --nhanh cond --mau gia_tri_cond.csv
python dung_lai_du_lieu_day_du.py --nhanh cond --gia-tri gia_tri_cond.csv
```

Lệnh `--mau` ghi tệp mẫu có khóa `vi_tri_dong`, `source_row_id` và các cột cần điền: độ nhớt η: `target_value` (cP) · độ dẫn điện σ: `target_value` (mS/cm), `conductivity_us_cm_1_original` (µS/cm, giá trị gốc của bộ tổng hợp) và `uncertainty_raw` (độ bất định như bộ tổng hợp ghi). Điền giá trị lấy từ ILThermo rồi chạy lệnh `--gia-tri`. Script chèn từng dòng về đúng vị trí, giữ thứ tự cột và cách ghi của tệp gốc, tính 16 ký tự đầu SHA-256 của toàn tệp như phép kiểm của gói mô hình, rồi so với `bam_du_lieu` trong `ke_khai.json`. Script không tải gì từ mạng.

Phép so đòi khớp từng byte, nên giá trị phải ghi đúng như tệp gốc: số thực theo dạng Python in ra, kể cả sau khi đổi đơn vị bằng số thực 64 bit (ví dụ 0,0801 nhân 1000 in ra `80.10000000000001`). Giá trị chép thẳng từ ILThermo có thể khác cách ghi của bộ tổng hợp. Khi không khớp, script giữ nguyên bản công khai, ghi bản dựng thử ra tệp đuôi `_dung_lai_KHONG_KHOP.csv` và chỉ ra nhóm 50 dòng ILThermo đầu tiên bị lệch (băm theo nhóm, không lộ giá trị từng dòng). Khi khớp, script in MATCH, thay bản công khai bằng bản đầy đủ và giữ bản công khai ở tệp đuôi `.ban_cong_khai`. Từ lúc đó `xuat_mo_hinh_winner.py` học lại được η, σ và công cụ Sàng lọc nạp được mô hình η, σ (lần sàng lọc mới vẫn cần kho VietHerb). Tệp đầy đủ chứa dữ liệu ILThermo, không đưa lên kho mã công khai.

Bộ dựng repo kiểm script này mỗi lần dựng: điền giá trị lấy từ chính tệp đầy đủ của đề tài thì bản dựng lại trùng từng byte tệp gốc và băm khớp kê khai ở cả η và σ, đổi một giá trị thì script báo đúng nhóm lệch.

### Tₑ (cần tự tải DESignSolvents)

Mô hình Tₑ công bố học trên bản dữ liệu có thêm 160 dòng lấy từ bộ DESignSolvents (Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a). Kho DESignSolvents không có giấy phép nên repo bỏ các dòng này khỏi tệp Tₑ (còn 4.140 trong 4.300 dòng), và băm của tệp Tₑ công khai khác `bam_du_lieu` của kê khai mô hình.

Tệp định danh `data/raw/DATA_SACH_FINAL/DESIGNSOLVENTS_DINH_DANH_<tên tệp dữ liệu>.csv` có một dòng cho mỗi dòng bị bỏ: `vi_tri_dong`, mọi cột của tệp gốc trừ `target_value` (tên và SMILES cấu tử, phần mol, nhiệt độ nóng chảy tinh khiết của cấu tử, `doi_chuan`, `source_row_id`) và cột cờ `gia_tri_khac_designsolvents`. Tệp định danh không có giá trị Tₑ nào.

Tải tệp `Melting_temperature.csv` ở thư mục MELTING_TEMPERATURE của kho https://github.com/acid-design-lab/DESignSolvents, rồi chạy:

```
python dung_lai_du_lieu_day_du.py --nhanh te --designsolvents Melting_temperature.csv
python dung_lai_du_lieu_day_du.py --nhanh te --mau gia_tri_te.csv
python dung_lai_du_lieu_day_du.py --nhanh te --designsolvents Melting_temperature.csv --gia-tri gia_tri_te.csv
```

Lệnh `--designsolvents` lấy giá trị ở cột `Tmelt, K` của dòng có chỉ số `source_row_id` (tính từ 0, không kể dòng tiêu đề), ghi theo cách ghi số của tệp gốc (`260` thành `260.0`), kiểm md5 của tệp tải về với bản đề tài đã đối chiếu và kiểm cặp SMILES của từng dòng. Với bản đề tài đã đối chiếu (md5 `9680036d0934b46831e968ed350819ae`), 104 dòng cho đúng giá trị của đề tài. 56 dòng còn lại (cờ bằng 1) đã được đề tài hiệu chỉnh theo bài gốc nên số của DESignSolvents không trùng. Khi đó script không dựng được đúng từng byte: nó giữ nguyên bản công khai, ghi bản gần đúng ra tệp đuôi `_dung_lai_KHONG_KHOP.csv` và in số dòng mang cờ. Bản gần đúng không qua phép kiểm vân tay khi học lại.

Muốn bản trùng từng byte thì cần giá trị đã hiệu chỉnh của các dòng mang cờ, đọc lại từ bài gốc ở cột `doi_chuan`. Lệnh `--mau` ghi tệp mẫu có `vi_tri_dong`, `source_row_id`, cột cờ và cột `target_value` để trống. Điền các dòng mang cờ rồi chạy `--designsolvents` cùng `--gia-tri`: giá trị trong tệp `--gia-tri` thay giá trị DESignSolvents ở đúng các dòng có trong tệp đó, script so băm như với η, σ và báo nhóm 50 dòng đầu tiên bị lệch. Khi khớp, script in MATCH và thay bản công khai bằng bản đầy đủ. Tệp đầy đủ chứa dữ liệu DESignSolvents, không đưa lên kho mã công khai.

Bộ dựng repo kiểm phần này mỗi lần dựng: điền giá trị lấy từ tệp đầy đủ của đề tài thì bản dựng lại trùng từng byte và băm khớp kê khai, đổi một giá trị thì script báo đúng nhóm lệch, còn lệnh `--designsolvents` với bản đề tài đã đối chiếu cho bản gần đúng chỉ khác tệp đầy đủ ở 56 dòng mang cờ.

## Chưa có trong kho

* Dòng NIST ILThermo của dữ liệu η, σ: không được phân phối lại.
* Dòng DESignSolvents của dữ liệu Tₑ (160 dòng), kể cả giá trị thật của chúng trong bảng dự đoán ngoài mẫu: không được phân phối lại.
* Giá trị Tₘ, nhiệt độ sôi thực nghiệm và phân loại nguy hại đầy đủ của thư viện cấu tử, tên loài và họ thực vật của VIETHERB: không nằm trong gói công khai. Kết quả sàng lọc chỉ có tên chất, SMILES, mã VIETHERB và số loài cây.
* Thành viên Random Forest của mô hình η (224.466.850 byte): đính kèm riêng ở bản ghi Zenodo, xem `results/modeling_18model_v2/visc/rf__rdkit_only_peoe/MO_HINH_WINNER/TAI_MO_HINH.md`.
* Trợ lý NADES-Agent (mô hình ngôn ngữ lớn), bộ câu hỏi và kết quả đánh giá, dữ liệu tinh chỉnh, nhật ký chạy.
* Lưới 28 ứng viên, tối ưu siêu tham số, mốc so sánh, phần đóng góp ΔR², bộ dựng báo cáo. Hai tệp `dung_bao_cao_shap.py` và `dung_bao_cao_nhanh.py` có mặt chỉ vì phần giải thích SHAP của công cụ Sàng lọc gọi hàm nạp mô hình và đặt tên đặc trưng trong đó.

## Kiểm tính toàn vẹn

`SHA256SUMS.txt` ghi băm SHA-256 của mọi tệp trong repo (trừ chính nó). Kiểm sau khi tải hoặc sao chép repo:

```
sha256sum -c SHA256SUMS.txt                                                     # Linux, macOS (shasum -a 256 -c)
Get-Content SHA256SUMS.txt | ForEach-Object { $h, $p = $_ -split '  ', 2; if ((Get-FileHash $p -Algorithm SHA256).Hash -ne $h) { "LECH: $p" } }   # Windows PowerShell
```

Lệnh PowerShell không in gì khi mọi tệp khớp. Thành viên Random Forest của mô hình η không nằm trong repo nên không có trong `SHA256SUMS.txt`, SHA-256 của nó ghi ở `results/modeling_18model_v2/visc/rf__rdkit_only_peoe/MO_HINH_WINNER/TAI_MO_HINH.md`.

## Kiểm tra tự động

`kiem_tra_nhanh.py` biên dịch mọi tệp .py, nạp mọi mô-đun, dự đoán thử choline chloride với glycerol 1:2 ở 40°C cho Tₑ, σ, độ tan CO₂ (bỏ η vì thành viên lớn nằm riêng ở Zenodo), tính lại hiệu năng bằng `tinh_lai_hieu_nang.py` và đối chiếu `SHA256SUMS.txt`. GitHub Actions chạy tệp này mỗi lần đẩy mã hoặc mở yêu cầu gộp (`.github/workflows/kiem_tra.yml`, Python 3.8 cài bằng uv).

```
python kiem_tra_nhanh.py
```

## Giấy phép

* Mã: MIT (`LICENSE`).
* Dữ liệu huấn luyện: tổng hợp từ văn liệu, mỗi dòng ghi nguồn ở `doi_chuan`, người dùng trích dẫn bài báo gốc.
* `data/processed/screening_library/T_SOI_UNG_VIEN.csv`: CC BY-NC-SA 4.0, nguồn ở `data/processed/screening_library/NGUON_DU_LIEU_T_SOI.md`.
* `data/processed/screening_library/THU_VIEN_BA_TANG.csv.gz`: gom từ COCONUT (CC0), ChEBI (CC BY 4.0), LOTUS (CC BY 4.0), VIETHERB và các bộ DES đã công bố, ghi nguồn từng chất, chi tiết ở README cùng thư mục.
* Giá trị thực nghiệm của thư viện, cùng thư mục: `TM_THUC_NGHIEM_NGUON_MO.csv` và `PHAN_LOAI_HAI_HOA.csv` CC BY 4.0, `TM_THUC_NGHIEM_PHI_THUONG_MAI.csv` CC BY-NC 4.0, `T_SOI_THU_VIEN.csv` CC BY-NC-SA 4.0.
* Mã VIETHERB và số loài cây trong `results/screening/`: trích dẫn bài VIETHERB ở mục dưới.

## Trích dẫn

* Repo: DOI Zenodo 10.5281/zenodo.23885407 (chung mọi phiên bản), `CITATION.cff` (GitHub hiện nút Cite this repository).
* Dữ liệu: các bài báo gốc ở cột `doi_chuan`.
* VIETHERB: T.-H. Nguyen-Vo và cộng sự, J. Chem. Inf. Model. 2019, 59, 1 đến 9, doi 10.1021/acs.jcim.8b00399.
* NIST ILThermo, khi học lại η, σ với dữ liệu này: Q. Dong và cộng sự, J. Chem. Eng. Data 2007, 52, 1151 đến 1159, doi 10.1021/je700171f.
* DESignSolvents, khi học lại Tₑ với dữ liệu này: Odegova và cộng sự, Green Chem. 2024, 26, 3958, doi 10.1039/d3gc04533a.

## Phiên bản

* 1.1.0: công cụ Sàng lọc v1.12, thư viện cấu tử ba tầng (82.010 chất) kèm Tₘ dự đoán, giá trị Tₘ, nhiệt độ sôi và phân loại nguy hại theo giấy phép từng nguồn, bốn bảng 50 ứng viên xếp đầu lấy từ kết quả của bài báo. Dữ liệu huấn luyện và bốn mô hình không đổi so với 1.0.2.
* 1.0.2: bỏ khỏi repo 160 dòng Tₑ lấy từ bộ DESignSolvents (kho không có giấy phép), thêm tệp định danh và phần dựng lại Tₑ của `dung_lai_du_lieu_day_du.py`, bỏ giá trị thật của các dòng đó khỏi bảng dự đoán ngoài mẫu, `tinh_lai_hieu_nang.py` ghi riêng các số chưa tính lại được. Mô hình, mã lõi và kết quả sàng lọc không đổi.
* 1.0.1: thành viên Random Forest của mô hình η đính kèm ở bản ghi Zenodo.

## Bản quyền

© 2026 Nguyễn Bảo An. Giấy phép của mã và dữ liệu ghi ở mục Giấy phép.
