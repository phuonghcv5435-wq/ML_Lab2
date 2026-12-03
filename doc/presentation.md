# Kịch bản trình bày — Product Sales Prediction

**Thời lượng gợi ý:** 2–3 phút, chưa tính phần hỏi đáp.

## 1. Script trình bày

“Đề tài của em là **Product Sales Prediction**, xây dựng mô hình Machine Learning để dự đoán doanh thu của một giao dịch sản phẩm. Đây là bài toán Supervised Learning dạng Regression vì Target `sales` là một giá trị số liên tục, được tính bằng `unit_price × quantity`.

Dataset có 500 giao dịch. Sau khi làm sạch, em chia theo thời gian thành 409 dòng Train và 91 dòng Test. Test chứa giai đoạn thời gian sau Train để mô phỏng việc dự đoán giao dịch tương lai.

Ở bước Feature Engineering, em tạo thông tin lịch sử của sản phẩm và khách hàng. Ngoài số lần mua và doanh thu trước đó, em bổ sung trung bình số lượng của các giao dịch trước đó ở cấp sản phẩm, khách hàng và toàn bộ dữ liệu. Những giá trị này chỉ lấy từ giao dịch đã xảy ra trước đó; `quantity` của chính giao dịch cần dự đoán vẫn không được đưa vào X.

Điểm chính của phiên bản này là em **tự cài đặt bốn thuật toán bằng class Python**, không dùng model có sẵn của Scikit-learn. Linear Regression tự tính hệ số bằng Normal Equation. Decision Tree tự tìm feature và ngưỡng chia để giảm sai số. Random Forest tạo nhiều cây từ các mẫu Bootstrap và lấy trung bình dự đoán. Gradient Boosting huấn luyện các cây tuần tự để học residual, tức phần sai số mà mô hình trước đó chưa dự đoán được.

Em cũng tự viết phần xử lý dữ liệu đầu vào, One-Hot Encoding, vòng lặp Time Series Cross-Validation, tuning và tính MAE, MSE, RMSE, R² bằng NumPy/Pandas. `DummyMean` chỉ là baseline đối chứng, luôn dự đoán doanh thu trung bình của Train.

Kết quả cho thấy cả bốn thuật toán tự viết đều có MAE Test thấp hơn Dummy Mean 811.34. Random Forest được chọn để lưu làm model chính vì có CV MAE thấp nhất là 603.77. Tuy nhiên, trên Test độc lập, Gradient Boosting có MAE thấp nhất là 646.39 và R² là 0.343. Em giữ nguyên quy tắc chọn bằng CV, không chọn mô hình dựa trên kết quả Test.

Cuối cùng, class mô hình, preprocessing và lịch sử Train được lưu trong `models/best_sales_model.joblib`. Em có thể chạy `python demo.py` để dự đoán một giao dịch mới trực tiếp bằng Python; dự án không sử dụng API hay máy chủ web.”

## 2. Cách demo code cho giảng viên

1. Mở `src/algorithms/linear_regression.py`: chỉ vào `fit()` và `predict()`; giải thích class học hệ số và dùng hệ số để dự đoán.
2. Mở `src/algorithms/decision_tree.py`: chỉ vào `_best_split()`; đây là phần thử ngưỡng và chọn cách chia làm giảm squared error nhiều nhất.
3. Mở `src/algorithms/random_forest.py`: chỉ vào vòng lặp `n_estimators`, dòng lấy mẫu `sampled_rows` và phép lấy trung bình trong `predict()`.
4. Mở `src/algorithms/gradient_boosting.py`: chỉ vào `residuals = y - current_prediction`, cây học residual và cập nhật dự đoán bằng `learning_rate`.
5. Mở `src/training.py`: chỉ vào `TabularPreprocessor`, `_time_series_splits`, `_parameter_candidates`, `_cross_validate_candidate` và `train_models()`.
6. Mở `models/metrics.csv` và `models/tuning_results.csv` để trình bày kết quả tuning/đánh giá.
7. Chạy `python demo.py`, sau đó `pytest -q`.

## 3. Câu hỏi giảng viên có thể hỏi

### Model có sẵn hay nhóm tự xây dựng?

Bốn thuật toán được viết thành class trong `src/algorithms/`. Code tự thực hiện việc fit và predict; không import `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor` hoặc `GradientBoostingRegressor` từ Scikit-learn. NumPy được dùng cho phép tính ma trận và Pandas để xử lý bảng dữ liệu.

### Scikit-learn có được sử dụng không?

Không. Scikit-learn đã được gỡ khỏi `requirements.txt` và không còn được import trong code Python của pipeline. Phần preprocessing, cross-validation, tuning và metric cũng được tự cài đặt.

### Bốn thuật toán học như thế nào?

- Linear Regression: tìm bộ hệ số sao cho dự đoán tuyến tính gần Target nhất.
- Decision Tree: liên tục chia dữ liệu theo feature/threshold làm giảm squared error.
- Random Forest: huấn luyện nhiều cây trên các mẫu Bootstrap và lấy trung bình kết quả.
- Gradient Boosting: cây sau học residual của mô hình trước, rồi bổ sung phần hiệu chỉnh nhỏ.

### Tại sao vẫn có Dummy Mean?

Dummy Mean là baseline, không tính là thuật toán Machine Learning thứ năm. Nó tạo mốc so sánh để chứng minh mô hình có học tốt hơn dự đoán một giá trị trung bình cố định hay không.

### Tại sao không đưa quantity vào X nhưng lại có average quantity prior?

`quantity` hiện tại vẫn bị loại khỏi X. `average quantity prior` chỉ là trung bình số lượng của những giao dịch đã xảy ra trước đó, được tính trước khi cập nhật lịch sử bằng giao dịch hiện tại. Khi dự đoán một giao dịch mới, mô hình không nhìn thấy quantity của chính giao dịch đó.

### Vì sao Random Forest được lưu dù Gradient Boosting có Test MAE thấp hơn?

Quy tắc chọn được xác định trước là CV MAE thấp nhất trên Train. Random Forest có CV MAE 603.77, thấp hơn Gradient Boosting 608.73. Trên Test, Gradient Boosting có MAE 646.39, thấp hơn Random Forest 648.93. Test chỉ được dùng để đánh giá cuối cùng, không dùng để chọn model.

### Các mô hình có tốt hơn baseline không?

Có. Dummy Mean có Test MAE 811.34; cả bốn class tự viết đều có MAE Test thấp hơn. Gradient Boosting có MAE Test 646.39, thấp hơn baseline khoảng 20.3%.

### R² = 0.343 có nghĩa gì?

Trên tập Test, Gradient Boosting giải thích khoảng 32.7% biến thiên của Target theo định nghĩa R². Kết quả này có cải thiện so với baseline nhưng còn ở mức vừa phải; dataset chỉ có 500 dòng nên chưa thể kết luận khả năng hoạt động trên dữ liệu thực tế lớn hơn.

### Có API hoặc ứng dụng web không?

Không. Dự án chạy cục bộ bằng Python. `demo.py` tải model đã lưu và gọi hàm dự đoán trực tiếp.
