# Algorithm Selection — Product Sales Prediction

## 1. Problem

Đây là bài toán **Supervised Learning — Regression**. Target là doanh thu giao dịch:

```python
sales = unit_price * quantity
```

`quantity` của giao dịch hiện tại được dùng để tạo Target nhưng không nằm trong X. Mô hình phải ước lượng doanh thu từ thông tin sản phẩm, khách hàng, đơn giá, lịch sử đã có và thời gian.

## 2. Feature groups

| Nhóm | Feature | Ý nghĩa |
|---|---|---|
| Product | `product_id`, `product_name`, `category` | Nhận dạng sản phẩm và nhóm sản phẩm |
| Customer | `customer_id`, `customer_age`, `customer_gender`, `country` | Thông tin khách hàng |
| Product history | `product_popularity_prior`, `product_avg_sales_prior`, `product_avg_quantity_prior` | Số giao dịch, doanh thu trung bình và số lượng trung bình trước đó của sản phẩm |
| Customer history | `customer_purchase_frequency`, `customer_lifetime_value_prior`, `customer_avg_sales_prior`, `customer_avg_quantity_prior` | Hành vi mua và doanh thu/số lượng trong các giao dịch trước đó của khách hàng |
| Global history | `global_avg_quantity_prior` | Số lượng trung bình của các giao dịch xảy ra trước đó trên toàn bộ dữ liệu |
| Expected-sales proxies | `product_expected_sales_prior`, `customer_expected_sales_prior`, `global_expected_sales_prior` | Đơn giá hiện tại nhân với số lượng trung bình trong lịch sử tương ứng |
| Calendar | `month`, `quarter`, `day_of_week`, `is_weekend`, `is_holiday_season`, `month_sin`, `month_cos`, `day_of_year_sin`, `day_of_year_cos` | Đặc trưng thời gian và chu kỳ |

Các thống kê về quantity chỉ lấy từ những giao dịch **đã xảy ra trước giao dịch hiện tại**. Chúng không lấy số lượng của chính giao dịch đang dự đoán. Khi xử lý Test, history từ Train được dùng ở chế độ chỉ đọc; nhãn của Test không được đưa ngược vào history.

`is_holiday_season` là proxy đánh dấu tháng 11–12, không phải lịch ngày lễ chính thức.

## 3. Four algorithms implemented from scratch

Các class nằm trong `src/algorithms/`. Việc tìm split, fit, predict và tổng hợp dự đoán được viết bằng Python/NumPy; không dùng estimator Scikit-learn.

### 3.1 Linear Regression — `linear_regression.py`

Mô hình học một hệ số cho mỗi feature:

\[
\hat y = b + w_1x_1 + w_2x_2 + \cdots + w_px_p
\]

Class tự tính hệ số bằng Normal Equation. Tham số `alpha` thêm L2 regularization để hạn chế hệ số quá lớn khi có nhiều cột One-Hot. Đây là mô hình tuyến tính dùng làm mốc so sánh.

### 3.2 Decision Tree — `decision_tree.py`

Mỗi node thử các feature và ngưỡng chia. Với từng cách chia, thuật toán tính tổng sai số bình phương của hai nhánh; cách làm giảm sai số nhiều nhất được chọn. Quá trình lặp lại cho đến khi đạt `max_depth` hoặc không đủ mẫu ở node.

### 3.3 Random Forest — `random_forest.py`

Class tạo nhiều bộ dữ liệu Bootstrap (lấy mẫu có hoàn lại). Mỗi bộ dữ liệu huấn luyện một Decision Tree; tại mỗi node, cây chỉ xem xét một nhóm feature ngẫu nhiên. Kết quả cuối cùng là trung bình dự đoán của các cây:

\[
\hat y = \frac{1}{T}\sum_{t=1}^{T}\hat y_t
\]

Cách tổng hợp nhiều cây giúp giảm sự phụ thuộc vào một cây đơn lẻ.

### 3.4 Gradient Boosting — `gradient_boosting.py`

Mô hình bắt đầu bằng dự đoán trung bình của Train. Sau đó, nó tính residual (giá trị thực trừ dự đoán hiện tại), huấn luyện một cây nông để dự đoán residual, rồi cộng phần hiệu chỉnh vào mô hình theo `learning_rate`:

\[
F_{m}(x) = F_{m-1}(x) + \eta h_m(x)
\]

Các cây được học tuần tự; mỗi cây mới cố gắng sửa phần sai số mà tổ hợp trước đó còn lại.

### Baseline: Dummy Mean

`DummyMean` không phải thuật toán thứ năm. Nó luôn dự đoán trung bình doanh thu của tập Train. Baseline giúp kiểm tra bốn thuật toán có học được tín hiệu hữu ích hơn một dự đoán hằng số hay không.

## 4. Custom preprocessing and parameter tuning

`TabularPreprocessor` trong `src/training.py` tự thực hiện:

- Điền giá trị số thiếu bằng Median tính từ phần Train của fold.
- Chuẩn hóa cột số bằng Mean và Standard Deviation tính từ Train.
- One-Hot Encoding các cột phân loại và ID; category mới ở dữ liệu mới được biểu diễn bằng vector 0.
- Lưu các tham số preprocessing vào model object để inference dùng đúng phép biến đổi đã học.

Vòng lặp tuning được viết trực tiếp trong `src/training.py`. Cấu hình tìm kiếm:

| Model | Tham số được thử |
|---|---|
| Linear Regression | `alpha`: 0.1, 1.0, 10.0 |
| Decision Tree | `max_depth`: 2, 3, 4; `min_samples_leaf`: 8, 14 |
| Random Forest | 50 cây; `max_depth`: 3, 5; `max_features`: `sqrt`, 0.7; `min_samples_leaf`: 8 |
| Gradient Boosting | `(n_estimators, learning_rate, max_depth)`: (40, 0.03, 1), (70, 0.03, 1), (40, 0.06, 2), (70, 0.06, 2); `min_samples_leaf`: 10 |

Các lưới tham số được giữ nhỏ để phù hợp với bộ dữ liệu Train có 409 dòng và giúp người học đọc được quy trình tuning.

## 5. Validation and test strategy

Dữ liệu được chia theo thời gian:

- Train: 409 giao dịch, đến ngày 12/10/2022.
- Test: 91 giao dịch, bắt đầu từ ngày 13/10/2022.

Trong Train, chương trình tự tạo 3 expanding-window folds. Mỗi fold chỉ dùng đoạn dữ liệu trước đó để fit; đoạn thời gian tiếp theo được dùng làm validation. Preprocessing được fit riêng trong từng fold. History để tạo feature của validation cũng chỉ được tạo từ phần Train của fold đó.

Test không tham gia tuning hoặc lựa chọn model. Nó chỉ được dùng sau khi chọn tham số để báo cáo kết quả cuối cùng.

## 6. Results

Kết quả được tạo bằng `python run_pipeline.py`:

| Model | CV MAE | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| Random Forest | **603.766** | 648.931 | 632,551.301 | 795.331 | 0.304 |
| Gradient Boosting | 608.733 | **646.385** | **611,862.705** | **773.127** | **0.343** |
| Decision Tree | 613.688 | 686.024 | 668,043.873 | 817.340 | 0.265 |
| Linear Regression | 656.750 | 657.563 | 665,179.213 | 815.585 | 0.269 |
| Dummy Mean | 854.401 | 811.340 | 945,125.931 | 972.176 | -0.039 |

Random Forest được chọn làm model bundle vì có CV MAE thấp nhất (603.766). Gradient Boosting có Test MAE thấp nhất (646.385). Cần nói rõ hai tiêu chí: model được chọn bằng CV trên Train; Test là đánh giá cuối cùng và không được dùng để chọn model.

Bốn thuật toán custom đều có Test MAE thấp hơn Dummy Mean. Gradient Boosting có Test MAE thấp hơn kết quả Gradient Boosting của phiên bản trước (653.421), còn Random Forest gần như giữ nguyên MAE so với bản trước. Vì vậy không nên khẳng định mọi thuật toán custom đều tốt hơn bản cũ; cải thiện được xác nhận ở Gradient Boosting và ở mức vừa phải.

## 7. Limitations

- Dataset chỉ có 500 giao dịch trong một năm; kết quả có thể biến động theo cách chia dữ liệu.
- Quantity của giao dịch hiện tại bị loại khỏi X; do đó mô hình không tính doanh thu từ số lượng đặt trước.
- Các feature lịch sử có thể chưa đại diện tốt khi sản phẩm/khách hàng hoàn toàn mới xuất hiện.
- R² của mô hình còn ở mức vừa phải. Đây là kết quả thực hành, chưa phải bằng chứng mô hình sẵn sàng dùng trong kinh doanh.
- Chỉ có một chu kỳ năm, nên chưa thể xác nhận mùa vụ lặp lại hằng năm.

## 8. Main files

- `src/algorithms/linear_regression.py`
- `src/algorithms/decision_tree.py`
- `src/algorithms/random_forest.py`
- `src/algorithms/gradient_boosting.py`
- `src/training.py`
- `src/eval.py`
- `src/inference.py`
- `models/metrics.csv`
- `models/tuning_results.csv`
- `models/training_summary.json`
