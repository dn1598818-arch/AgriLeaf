### kthu cute phomai que

## Cách chạy bằng Jupyter Notebook

Dự án đã được gộp toàn bộ từ các file `.py` (Module 1 → 5 + kiểm chứng hộp trắng + pipeline chính) vào một notebook duy nhất: [`main_pipeline.ipynb`](main_pipeline.ipynb).

### Cài đặt thư viện
```bash
pip install -r requirements.txt
pip install jupyter ipykernel
```

### Chạy notebook
- **VS Code**: Mở `main_pipeline.ipynb` → chọn kernel Python → nhấn **Run All**.
- **Jupyter**: Chạy `jupyter notebook main_pipeline.ipynb` → chọn **Run All**.
- **Google Colab**: Tải repo/notebook lên Colab (đảm bảo giữ đúng thư mục `data/`), bỏ comment dòng `%pip install ...` ở cell đầu nếu cần rồi chạy lần lượt các cell.

### Ghi chú
- Đường dẫn ảnh chuẩn đã được chỉnh thành `data/golden_ref.jpg` (khớp với file có sẵn trong repo).
- `data/template.png` là tùy chọn cho bước định vị mẫu ở Module 4; nếu chưa có, notebook sẽ tự bỏ qua bước này.
- Các kết quả đầu ra sẽ được lưu trong thư mục `outputs/`.

