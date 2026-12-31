# AgriLeaf — Đồ án Xử lý ảnh (M01 → M07)

Pipeline xử lý ảnh lá cây từ đánh giá chất lượng, tăng cường độ tương phản, lọc khử nhiễu (miền không gian & tần số), làm nét, dò biên cho tới nén không mất mát.

## Cấu trúc notebook

```text
notebook/
├── m01_quality.ipynb          # Module 1: Đánh giá chất lượng ảnh (Mean, Var, Entropy, Sharpness)
├── m02_point_piecewise.ipynb  # Module 2: Biến đổi điểm, Gamma LUT, kéo dãn 2%–98% & cắt cường độ
├── m03_histogram.ipynb        # Module 3: Cân bằng Histogram, Matching & CLAHE
├── m04_spatial_filter.ipynb   # Module 4: Nhiễu giả lập, PSNR, lọc không gian phân tách & ZNCC Matching
├── m05_frequency.ipynb        # Module 5: Lọc miền tần số Fourier 2D (Ideal, Gaussian, Butterworth)
├── m06_edge_sharpen.ipynb     # Module 6: Làm nét Laplacian & so sánh 6 toán tử dò biên cùng mật độ điểm biên
├── m07_compression.ipynb      # Module 7: Nén không mất mát (RLE, Bit-packing, Huffman, LZW) & archive AGL1
├── run_1_to_3.ipynb           # Kiểm chứng hộp trắng 3×3 + chạy liên hoàn M01 → M03 + 8 ảnh so sánh
└── main_pipeline.ipynb        # Chạy toàn bộ pipeline M01 → M07 và xuất outputs/summary.csv
```

## Cài đặt thư viện

```bash
pip install -r requirements.txt
pip install jupyter ipykernel
```

## Cách chạy

- **Chạy từng module**: Mở `notebook/m01_quality.ipynb` → `m07_compression.ipynb` theo thứ tự và nhấn **Run All** (mỗi notebook tự chuyển working directory về thư mục gốc project).
- **Chạy liên hoàn M01 → M03 & kiểm chứng hộp trắng**: Mở `notebook/run_1_to_3.ipynb` → **Run All**.
- **Chạy toàn bộ pipeline M01 → M07**: Mở `notebook/main_pipeline.ipynb` → **Run All**.
- **Google Colab**: Upload cả project (giữ nguyên cấu trúc `data/` và `notebook/`), bỏ comment dòng `%pip install ...` ở cell đầu của `notebook/main_pipeline.ipynb` rồi chạy.

## Ghi chú

- `data/golden_ref.jpg` là ảnh lá chuẩn dùng cho bước Histogram Matching ở Module 3.
- `data/template.png` là mẫu đốm bệnh kích thước `64×64` (cắt từ vùng bệnh của `leaf_01.jpg` tại `(130, 92)`) dùng cho bước định vị mẫu ở Module 4. Nếu muốn thử định vị mẫu khác, thay bằng ảnh crop nhỏ hơn ảnh đầu vào.
- Ở Module 2, cắt mức cường độ `[A, B]` chạy trên ảnh xám để minh họa kỹ thuật biến đổi điểm/đoạn; với lá có vùng bệnh sáng hơn mô lá xanh khỏe, ngưỡng xám đơn thuần có thể lẫn bóng đổ hoặc nền lá tối (nên ghi chú hạn chế này trong báo cáo hoặc mở rộng sang kênh màu HSV/Lab).
- Ở Module 4, bảng PSNR được đánh giá trên `outputs/01_gray.npy` (trước khi CLAHE khuếch đại nhiễu hạt) để phản ánh đúng hiệu quả khử nhiễu; định vị mẫu dùng tương quan chuẩn hóa trừ trung bình (**ZNCC**).
- Ở Module 6, các toán tử dò biên (trừ Canny) được căn chỉnh ngưỡng để có **cùng mật độ điểm biên sau `skeletonize()`** như Canny nhằm so sánh công bằng.
- Ở Module 7, ảnh nhị phân (`02_roi_mask`, `06_edges`) được so sánh giữa **RLE (`<BH`)** và **Bit-packing (8 px/byte)**, ảnh xám so sánh giữa **Huffman chính tắc** và **LZW**, sau đó lưu phương án nhỏ nhất vào `outputs/<tên ảnh>/07_archive.bin` và kiểm chứng giải nén `np.array_equal`.
- Các kết quả đầu ra được lưu trong thư mục `outputs/` (bảng tổng hợp: `outputs/summary.csv`, ảnh từng bước: `outputs/leaf_01/` → `outputs/leaf_07/`).

## Bộ dữ liệu test (`data/raw/`) & Kết quả tổng hợp

| Ảnh | Đặc điểm / Chẩn đoán (`M01`) | Gamma (`M02`) | ZNCC (`M04`) | Toán tử biên tốt nhất (`M06`) | `Cr` tổng (`M07`) | `Dr` tổng (`M07`) |
|---|---|---|---|---|---:|---:|
| `leaf_01.jpg` | Bình thường (`mean=119.58`, `G=20.49`) | `1.0` | `(130, 92)` — `0.9999` | `canny` | `2.511` | `0.602` |
| `leaf_02.jpg` | Bình thường (`mean=130.83`, `G=25.69`) | `1.0` | `(15, 104)` — `0.2961` | `canny` | `2.481` | `0.597` |
| `leaf_03.jpg` | Bình thường (`mean=127.78`, `G=33.40`) | `1.0` | `(20, 4)` — `0.3087` | `canny` | `2.496` | `0.599` |
| `leaf_04.jpg` | Bị mờ (`G=4.86`) | `1.0` | `(178, 25)` — `0.3846` | `canny` | `2.668` | `0.625` |
| `leaf_05.jpg` | Quá sáng / Chói nắng (`mean=221.05`) | `1.6` | `(11, 39)` — `0.3102` | `canny` | `2.679` | `0.627` |
| `leaf_06.jpg` | Bình thường (`mean=109.20`, `G=30.86`) | `1.0` | `(14, 49)` — `0.3384` | `prewitt` | `2.483` | `0.597` |
| `leaf_07.jpg` | Quá tối, Ít chi tiết, Bị mờ (`mean=29.38`, `E=4.19`, `G=4.53`) | `0.6` | `(176, 148)` — `0.3224` | `canny` | `4.046` | `0.753` |
