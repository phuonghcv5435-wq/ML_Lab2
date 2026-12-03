# FINAL AUDIT — Product Sales Prediction

**Ngày kiểm tra:** 18/11/2026  
**Phạm vi:** Đã chỉnh sửa source code, chạy lại `python run_pipeline.py`, chạy demo và test tự động trên gói dự án được cung cấp.

## 1. Kết quả rà soát

Phiên bản này thay phần training dựa trên Scikit-learn bằng bốn class thuật toán tự cài đặt. Tiền xử lý, One-Hot Encoding, time-series cross-validation, tuning và metric cũng được viết lại bằng Python/NumPy/Pandas. Scikit-learn đã được loại khỏi `requirements.txt`.

## 2. Requirement checklist

| Hạng mục | Trạng thái | Kết quả |
|---|---|---|
| Target và leakage check | PASS | `sales = unit_price * quantity`; `quantity`, `sales`, `order_id` không được phép nằm trong X cuối. |
| Chronological split | PASS | 409 Train / 91 Test; Train kết thúc 12/10/2022, Test bắt đầu 13/10/2022. |
| Historical features | PASS | Feature lịch sử chỉ nhìn giao dịch đứng trước; history của Test được giữ chỉ đọc từ Train. |
| Preprocessing custom | PASS | Median imputation, standardization và One-Hot Encoding được tự cài. |
| Linear Regression | PASS | Class tự giải hệ số với Normal Equation và L2 regularization. |
| Decision Tree | PASS | Class tự tìm feature/threshold theo mức giảm squared error. |
| Random Forest | PASS | Class tự Bootstrap mẫu, huấn luyện nhiều cây và lấy trung bình dự đoán. |
| Gradient Boosting | PASS | Class tự fit cây tuần tự trên residual. |
| Hyperparameter tuning | PASS | Vòng lặp tuning tự viết; không sử dụng GridSearchCV. |
| Time-series CV | PASS | Ba expanding-window folds được tự tạo; preprocessing và history của validation chỉ fit từ phần Train tương ứng. |
| Baseline | PASS | `DummyMean` được giữ làm mốc so sánh. |
| Inference | PASS | `python demo.py` chạy thành công và trả về dự đoán. |
| Automated tests | PASS | `pytest -q`: 8 tests passed. |
| Dependency cleanup | PASS | `scikit-learn` đã được gỡ khỏi `requirements.txt`; không có import sklearn trong source Python. |

## 3. Model comparison

Kết quả mới được sinh bởi pipeline:

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Random Forest | **603.766** | 648.931 | 795.331 | 0.304 |
| Gradient Boosting | 608.733 | **646.385** | **773.127** | **0.343** |
| Decision Tree | 613.688 | 686.024 | 817.340 | 0.265 |
| Linear Regression | 656.750 | 657.563 | 815.585 | 0.269 |
| Dummy Mean | 854.401 | 811.340 | 972.176 | -0.039 |

Random Forest được chọn để lưu làm model chính do có CV MAE thấp nhất. Gradient Boosting có Test MAE thấp nhất; kết quả Test không được sử dụng để đổi lựa chọn model sau khi đã đánh giá.

Cả bốn thuật toán custom đều tốt hơn Dummy Mean theo Test MAE. Gradient Boosting bản custom có MAE 646.385, cải thiện so với giá trị 653.421 của phiên bản Scikit-learn cũ trên cùng holdout. Random Forest gần như giữ nguyên Test MAE so với bản cũ; không nên tuyên bố tất cả thuật toán đều vượt kết quả trước đó.

## 4. Important implementation notes

- `src/algorithms/linear_regression.py`: Normal Equation với regularization.
- `src/algorithms/decision_tree.py`: CART-style regression tree, chọn split bằng SSE reduction.
- `src/algorithms/random_forest.py`: Bootstrap aggregation và random feature selection.
- `src/algorithms/gradient_boosting.py`: sequential residual fitting.
- `src/training.py`: custom preprocessor, validation, tuning, metrics, serialization.
- `src/inference.py`: tải bundle và dự đoán dữ liệu mới.

Feature `product_avg_quantity_prior`, `customer_avg_quantity_prior` và `global_avg_quantity_prior` là thống kê từ quantity của các giao dịch trước đó. Quantity của chính giao dịch hiện tại không được đưa vào X. Tài liệu README và presentation đã ghi rõ điểm khác biệt này.

## 5. Limitations

1. Dataset chỉ có 500 giao dịch trong một năm.
2. Vì quantity hiện tại không nằm trong feature, mô hình không thể tính doanh thu chính xác từ số lượng đặt trước.
3. R² Test cao nhất trong lần chạy này là 0.343; mô hình vẫn chỉ phù hợp mục tiêu thực hành.
4. Các ID sản phẩm/khách hàng chưa từng xuất hiện không có lịch sử riêng để khai thác.
5. Chỉ có một chu kỳ năm nên chưa thể xác nhận mùa vụ hằng năm.

## 6. Reproducibility

Từ thư mục dự án:

```bash
pip install -r requirements.txt
python run_pipeline.py
python demo.py
pytest -q
```

Kết quả đầu ra chính: `models/metrics.csv`, `models/tuning_results.csv`, `models/training_summary.json`, `models/best_sales_model.joblib`, `models/predictions.csv`, `figures/` và `doc/report.md`.
