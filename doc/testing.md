# Kiểm thử và xác minh hoạt động

Dự án chạy bằng các lệnh Python cục bộ, không cần API hoặc web server. Bản hiện tại không cài đặt hoặc import Scikit-learn trong pipeline.

## Kết quả kiểm thử

Các lệnh đã chạy thành công trên phiên bản dự án sau chỉnh sửa:

| Lệnh | Kết quả |
|---|---|
| `python -m compileall -q src tests` | Passed |
| `pytest -q` | Passed — 8 bài kiểm thử |
| `python run_pipeline.py` | Passed — chạy từ thu thập dữ liệu đến report |
| `python demo.py` | Passed — tải bundle và trả về dự đoán |

## Kết quả đánh giá holdout

Tập Test gồm 91 giao dịch cuối theo thứ tự thời gian. Số liệu dưới đây được tạo bởi bốn thuật toán custom trong `src/algorithms/`:

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Random Forest | **603.766** | 648.931 | 795.331 | 0.304 |
| Gradient Boosting | 608.733 | **646.385** | **773.127** | **0.343** |
| Decision Tree | 613.688 | 686.024 | 817.340 | 0.265 |
| Linear Regression | 656.750 | 657.563 | 815.585 | 0.269 |
| Dummy Mean | 854.401 | 811.340 | 972.176 | -0.039 |

Random Forest được chọn để lưu làm model chính do CV MAE thấp nhất trên Train. Gradient Boosting có Test MAE thấp nhất; tập Test chỉ được dùng để đánh giá, không dùng để chọn mô hình.

## Giới hạn

Các kết quả phản ánh đúng bộ dữ liệu 500 giao dịch được cung cấp và cách chia thời gian hiện tại. Dataset nhỏ, chỉ có dữ liệu trong một năm và R² còn ở mức vừa phải; kết quả chưa chứng minh mô hình có thể đạt hiệu suất tương tự trong môi trường kinh doanh thật.
