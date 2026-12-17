import matplotlib.pyplot as plt
import numpy as np
from modules.m01_quality import calc_metrics, run_m01
from modules.m02_point_piecewise import (
    contrast_stretch_lut,
    gamma_lut,
    negative,
    run_m02,
)
from modules.m03_histogram import hist_equalization, hist_matching, run_m03


def test_whitebox():
    """Kiểm chứng nhanh các công thức NumPy trên ma trận nhỏ 3x3"""
    sample = np.array([
        [0, 50, 100],
        [100, 150, 200],
        [200, 250, 255],
    ], dtype=np.uint8)
    ref_sample = np.array([
        [20, 60, 120],
        [120, 180, 220],
        [220, 240, 255],
    ], dtype=np.uint8)

    print("=== KIỂM CHỨNG HỘP TRẮNG (3x3) ===")
    print("M01 Metrics:", calc_metrics(sample))
    print("M02 Âm bản:\n", negative(sample))
    print("M02 Gamma (2.0):\n", gamma_lut(sample, gamma=2.0))
    print("M02 Kéo dãn 2%-98%:\n", contrast_stretch_lut(sample))
    print("M03 Cân bằng Hist:\n", hist_equalization(sample))
    print("M03 Hist Matching:\n", hist_matching(sample, ref_sample), "\n")


if __name__ == "__main__":
    test_whitebox()

    # Thay đường dẫn bằng ảnh thật của nhóm (đặt tên thư mục/file không dấu tiếng Việt)
    RAW_IMG = "data/raw/leaf_01.jpg"
    GOLDEN_REF = "data/golden_ref.png"

    # Chạy liên hoàn Module 1 -> 2 -> 3
    # Để gamma=None để tự chọn theo qa_baseline.json (khi Live Tuning có thể truyền số cụ thể)
    gray, _ = run_m01(RAW_IMG)
    photo, roi_mask, slice_t2 = run_m02(gamma=None, A=40, B=115)
    eq, matched, local_np, clahe_out = run_m03(ref_path=GOLDEN_REF)

    # Đối chiếu nhanh 4 chỉ số trước - sau xử lý để ghi báo cáo
    print("\n=== ĐỐI CHIẾU CHỈ SỐ (TRƯỚC - SAU) ===")
    print("Gốc (M01)   :", calc_metrics(gray))
    print("Quang (M02) :", calc_metrics(photo))
    print("CLAHE (M03) :", calc_metrics(clahe_out))

    # Hiển thị 8 ảnh so sánh
    titles = [
        "1. Ảnh gốc (Xám)", "2. Gamma + Kéo dãn", "2. ROI Loại 1", "2. Cắt Loại 2",
        "3. Cân bằng Hist", "3. Hist Matching", "3. Cục bộ (NumPy)", "3. CLAHE",
    ]
    imgs = [gray, photo, roi_mask, slice_t2, eq, matched, local_np, clahe_out]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, t, im in zip(axes.ravel(), titles, imgs):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("outputs/preview_1_to_3.png", dpi=150)
    plt.show()