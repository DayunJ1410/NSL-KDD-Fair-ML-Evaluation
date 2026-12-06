# Đánh giá thực nghiệm các mô hình Học máy trong Phát hiện Xâm nhập Mạng (NSL-KDD)
Dự án 10 – Học phần Phương pháp Nghiên cứu Khoa học trong Khoa học Tự nhiên.  
**Sinh viên thực hiện:** Phan Trần Mai Uyên – MSSV: 3120225174 – Lớp: 25CNTT3.

## 1. Mục tiêu
Xây dựng quy trình đánh giá mô hình phát hiện xâm nhập mạng (NIDS) chuẩn thí nghiệm có đối chứng trên tập dữ liệu **NSL-KDD**, đảm bảo:
- **Chống rò rỉ dữ liệu tuyệt đối:** Toàn bộ bước chuẩn hóa (`StandardScaler`) và mã hóa (`OneHotEncoder`) được đóng gói trong `sklearn.pipeline.Pipeline`, chỉ `fit` trên tập huấn luyện của từng fold.
- **So sánh công bằng:** 1 Baseline (`Logistic Regression`) + 3 mô hình tổ hợp (`Random Forest`, `XGBoost`, `LightGBM`), cùng ngân sách tinh chỉnh siêu tham số (`RandomizedSearchCV`, `n_iter=10`), kiểm định chéo 5-fold lặp lại trên 3 seed cố định (`42`, `100`, `2026`).
- **Minh bạch & Tái lập (FAIR):** Lưu toàn bộ 60 lượt chạy, báo cáo khoảng tin cậy 95% (95% CI), kiểm định thống kê (Shapiro-Wilk, Paired t-test, Wilcoxon), phân tích lỗi và diễn giải mô hình bằng `SHAP`.

## 2. Cấu trúc thư mục
```text
NSL-KDD-Fair-ML-Evaluation/
├── data/
│   ├── raw/                  # KDDTrain+.txt và KDDTest+.txt gốc
│   └── metadata.json         # Thông tin nguồn gốc, giấy phép và mô tả biến
├── notebooks/
│   └── 01_repoducible_experiment.ipynb  # Notebook tái lập từ dữ liệu gốc đến biểu đồ
├── results/
│   ├── benchmarkallrun.csv   # Kết quả đầy đủ toàn bộ 60 lượt chạy
│   └── figures/              # Biểu đồ 95% CI, Confusion Matrix và SHAP
├── doc/
│   ├── Data_Card.pdf         # Thẻ dữ liệu
│   └── Model_Card.pdf        # Thẻ mô hình 
├── requirements.txt          # Khóa phiên bản thư viện Python
└── README.md
```

## 3. Hướng dẫn cài đặt và tái lập kết quả
1. Clone kho mã nguồn và tạo môi trường ảo:
   ```bash
   git clone [https://github.com/DayunJ1410/NSL-KDD-Fair-ML-Evaluation.git](https://github.com/DayunJ1410/NSL-KDD-Fair-ML-Evaluation.git)
   cd NSL-KDD-Fair-ML-Evaluation
   uv venv
   uv pip install ipykernel -r requirements.txt
   ```
   *(Hoặc dùng `pip install -r requirements.txt` trong môi trường Python >= 3.10).*
2. Đảm bảo 2 tệp dữ liệu gốc `KDDTrain+.txt` và `KDDTest+.txt` nằm trong thư mục `data/raw/`.
3. Mở `notebooks/01_repoducible_experiment.ipynb`, chọn kernel `.venv` và chạy lần lượt các cell:
   - **Cell 1:** Huấn luyện 5-fold × 3 seeds cho 4 mô hình và xuất `results/benchmarkallrun.csv` (~65 phút trên CPU).
   - **Cell 2:** Tính Mean, SD, 95% CI, kiểm định thống kê và xuất biểu đồ `cv_vs_test_ci.png`.
   - **Cell 3:** Xuất báo cáo phân loại chi tiết, ma trận nhầm lẫn (`confusion_matrix_xgb.png`) và biểu đồ diễn giải SHAP (`shap_summary_xgb.png`).

## 4. Tóm tắt kết quả chính
| Mô hình | 5-Fold CV (KDDTrain+, n=15) | KDDTest+ độc lập (n=3) |
| :--- | :---: | :---: |
| **LogisticRegression (Baseline)** | 0.7063 ± 0.0064 (95% CI: [0.7027, 0.7098]) | 0.5650 ± 0.0000 |
| **RandomForest** | 0.9455 ± 0.0202 (95% CI: [0.9343, 0.9567]) | 0.5236 ± 0.0167 |
| **XGBoost** | 0.9429 ± 0.0235 (95% CI: [0.9299, 0.9559]) | **0.5817 ± 0.0127** |
| **LightGBM** | **0.9480 ± 0.0225** (95% CI: [0.9355, 0.9605]) | 0.5782 ± 0.0144 |
````[cite: 29, 34, 35, 36]
