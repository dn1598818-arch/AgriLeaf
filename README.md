### kthu cute phomai que

## Cách chạy bằng Jupyter Notebook

Dự án đã được chia thành từng notebook riêng cho mỗi module trong thư mục [`notebook/`](notebook/):

```text
notebook/
├── m01_quality.ipynb          # Module 1: Đánh giá chất lượng ảnh
├── m02_point_piecewise.ipynb  # Module 2: Biến đổi điểm & cắt cường độ
├── m03_histogram.ipynb        # Module 3: Cân bằng Histogram, Matching & CLAHE
├── m04_spatial_filter.ipynb   # Module 4: Nhiễu giả lập, PSNR, lọc không gian & Cosine Matching
├── m05_frequency.ipynb        # Module 5: Lọc miền tần số (FFT)
├── m06_edge_sharpen.ipynb     # Module 6: Khung chờ triển khai
├── m07_compression.ipynb      # Module 7: Khung chờ triển khai
├── run_1_to_3.ipynb           # Kiểm chứng hộp trắng 3×3 + chạy M01 → M03 + 8 ảnh so sánh
└── main_pipeline.ipynb        # Chạy toàn bộ pipeline M01 → M05
```

### Cài đặt thư viện
```bash
pip install -r requirements.txt
pip install jupyter ipykernel
```

### Cách chạy
- **Chạy từng module**: Mở `notebook/m01_quality.ipynb` → `m05_frequency.ipynb` theo thứ tự và nhấn **Run All** (mỗi notebook tự chuyển working directory về thư mục gốc project).
- **Chạy liên hoàn M01 → M03 & kiểm chứng hộp trắng**: Mở `notebook/run_1_to_3.ipynb` → **Run All**.
- **Chạy toàn bộ pipeline M01 → M05**: Mở `notebook/main_pipeline.ipynb` → **Run All**.
- **Google Colab**: Upload cả project (giữ nguyên cấu trúc `data/` và `notebook/`), bỏ comment dòng `%pip install ...` ở cell đầu của `notebook/main_pipeline.ipynb` rồi chạy.

### Ghi chú
- Đường dẫn ảnh chuẩn đã được chỉnh thành `data/golden_ref.jpg` (khớp với file có sẵn trong repo).
- `data/template.png` là tùy chọn cho bước định vị mẫu ở Module 4; nếu chưa có, notebook sẽ tự bỏ qua bước này.
- Các kết quả đầu ra được lưu trong thư mục `outputs/`.

