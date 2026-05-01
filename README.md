# 🏆 Datathon 2026 - E-commerce Revenue & COGS Forecasting

Dự án này là giải pháp dự báo Chuỗi thời gian (Time-Series Forecasting) cho bài toán Thương mại Điện tử (E-commerce), với mục tiêu dự báo Doanh thu (`Revenue`) và Giá vốn hàng bán (`COGS`) cho giai đoạn tương lai. Giải pháp tập trung vào việc xử lý nhiễu dữ liệu (Regime Shifts), trích xuất đặc trưng các ngày Mega Sale tại Việt Nam, và tối ưu hóa triệt để theo độ đo **MAE (Mean Absolute Error)**.

---

## 📂 Cấu trúc thư mục và File code

### 1. Phân tích dữ liệu & Đưa ra Insight (EDA)
* **`insight_new.ipynb`**: Notebook chứa toàn bộ quá trình Phân tích Dữ liệu Khám phá (EDA). Dịch dữ liệu thô thành **5 Actionable Insights (5 Điểm mù & Nghịch lý kinh doanh)** mang tính chiến lược:
  1. **Tính mùa vụ ngược (Seasonality):** Đỉnh điểm rơi vào tháng 4-6, chạm đáy vào quý 4 (ngược với bán lẻ thông thường).
  2. **Nghịch lý danh mục (Portfolio):** Mảng Streetwear chiếm 80% doanh thu nhưng biên lợi nhuận thấp nhất, trong khi GenZ sinh lời cao lại bị bỏ ngỏ.
  3. **AOV ngược chiều Revenue:** Khách hàng cũ sẵn sàng chi tiêu cao hơn (AOV tăng 52%), nhưng tổng doanh thu giảm.
  4. **Khủng hoảng lượng khách mới (Acquisition Crisis):** 96.3% doanh thu năm 2022 đến từ khách cũ. Số lượng khách mới giảm 95% so với đỉnh cao.
  5. **Mỏ vàng miền Tây (West Region):** Thị trường khu vực West có ARPU (doanh thu trên user) cao nhất nhưng lại chưa được khai thác diện rộng.

### 2. Mô hình hóa (Modeling & Experimentation)
* **`forecasting.ipynb`**: Notebook thử nghiệm mô hình hóa nâng cao. Sử dụng **Optuna** để dò tìm siêu tham số (Hyperparameter Tuning) và xây dựng kiến trúc **Hybrid Stacking Ensemble** kết hợp Prophet cùng các mô hình Tree-based.
* **`run_xgboost_forecasting.py`**: **Script chạy mô hình chính thức mang lại kết quả tốt nhất.**
  * **Chiến thuật dữ liệu:** Loại bỏ hoàn toàn dữ liệu trước `2021-10-01` để tránh "bóng ma" dữ liệu cũ và sự biến động do COVID-19, giúp mô hình bắt đúng Regime Shift của "bình thường mới".
  * **Kiến trúc Stacking:** Sử dụng Meta-Model (Prophet dự báo Macro Trend) $\rightarrow$ Base Models (XGBoost, LightGBM, CatBoost học phần dư Residuals) $\rightarrow$ Stacking Meta (Ridge Regression với `positive=True` làm trọng tài).
  * **Tối ưu MAE:** Sử dụng hàm mất mát L1 (Absolute Error / MAE) thay vì L2, loại bỏ hàm Logarit để tránh bẫy tỷ lệ MAPE, đánh thẳng vào mục tiêu Kaggle.
  * Xây dựng biểu đồ phân tích Feature Importance bằng **SHAP**.

### 3. Kết quả đầu ra (Output)
* **`submission.csv`** & **`datathon2026/submission.csv`**: File dự báo cuối cùng chứa cột `Date`, `Revenue`, và `COGS`. Trong đó `COGS` được nội suy thông minh thông qua việc dự báo `COGS_Ratio` để đảm bảo tỷ suất lợi nhuận gộp bám sát thực tế.

---

## 🚀 Các Đặc trưng cốt lõi (Feature Engineering)

Mô hình tập trung phân rã dữ liệu chuỗi thời gian thông thường thành các biến số đại diện cho thị trường TMĐT Việt Nam:
* **Cyclical Features:** Mã hóa chu kỳ thời gian (tháng, ngày trong năm, ngày trong tuần) bằng sóng lượng giác Fourier (`sin`, `cos`).
* **Mega Sales & Payday:** Nắm bắt hiệu ứng bùng nổ doanh số vào các ngày số đôi (1/1, 2/2...), ngày nhận lương, và hiệu ứng nín thở chờ Sale (trước/sau Mega Sales).
* **Peak Seasonality:** Bắt được các tháng cao điểm đặc thù của doanh nghiệp (T4, T5, T11) thông qua biến khoảng cách nghịch đảo (`peak_proximity`).
* **Tết Nguyên Đán:** Tính toán chính xác khoảng thời gian trước, trong và sau Tết Âm lịch từ 2019 đến nay.

---

## ⚙️ Hướng dẫn cài đặt và sử dụng

**1. Cài đặt các thư viện cần thiết:**
```bash
pip install pandas numpy xgboost lightgbm catboost prophet optuna shap matplotlib scikit-learn
```

**2. Chạy kịch bản sinh file Submission:**
Chạy file script tốt nhất để sinh dự báo:
* Chạy multiple_choices.ipynb cho task 1
* Chạy insight_new.ipynb cho task 2
* Chạy forecasting.ipynb cho task 3
