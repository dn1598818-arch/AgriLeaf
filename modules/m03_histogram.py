import os
import cv2
import numpy as np


def calc_cdf(gray):
    """Hàm phân phối tích lũy (CDF) chuẩn hóa về [0, 1]"""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    return cdf / cdf[-1]


def hist_equalization(gray):
    """Cân bằng Histogram toàn cục bằng NumPy (tránh biến nền phẳng thành trắng)"""
    if gray.min() == gray.max():
        return gray.copy()
    lut = np.round(calc_cdf(gray) * 255).astype(np.uint8)
    return lut[gray]


def hist_matching(src, ref):
    """Đồng bộ ánh sáng ảnh src theo ảnh chuẩn ref bằng NumPy"""
    cdf_src = calc_cdf(src)
    cdf_ref = calc_cdf(ref)
    lut = np.array([np.argmin(np.abs(cdf_ref - c)) for c in cdf_src], dtype=np.uint8)
    return lut[src]


def local_hist_eq(gray, tiles=(8, 8)):
    """Histogram cục bộ tự viết bằng NumPy (chia lưới đều để so sánh với CLAHE)"""
    h, w = gray.shape
    out = np.zeros_like(gray)
    ys = np.linspace(0, h, tiles[0] + 1, dtype=int)
    xs = np.linspace(0, w, tiles[1] + 1, dtype=int)
    for i in range(tiles[0]):
        for j in range(tiles[1]):
            y1, y2 = ys[i], ys[i + 1]
            x1, x2 = xs[j], xs[j + 1]
            if y2 > y1 and x2 > x1:
                out[y1:y2, x1:x2] = hist_equalization(gray[y1:y2, x1:x2])
    return out


def run_m03(ref_path="data/golden_ref.png", out="outputs"):
    os.makedirs(out, exist_ok=True)
    img = np.load(f"{out}/02_photo.npy")

    # 1. Cân bằng Histogram toàn cục
    eq = hist_equalization(img)

    # 2. Đồng bộ ánh sáng theo ảnh chuẩn (kiểm tra cả lỗi không đọc được ảnh)
    ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(ref_path) else None
    if ref is not None:
        matched = hist_matching(img, ref)
    else:
        print(f"[Cảnh báo] Không đọc được {ref_path}, tạm dùng ảnh cân bằng toàn cục.")
        matched = eq.copy()

    # 3. So sánh Histogram cục bộ (NumPy) và CLAHE (OpenCV)
    local_np = local_hist_eq(matched, tiles=(8, 8))
    clahe_out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(matched)

    np.save(f"{out}/03_norm_local.npy", clahe_out)
    cv2.imwrite(f"{out}/03_eq.png", eq)
    cv2.imwrite(f"{out}/03_matched.png", matched)
    cv2.imwrite(f"{out}/03_local_numpy.png", local_np)
    cv2.imwrite(f"{out}/03_clahe.png", clahe_out)

    print("M03: Xong Cân bằng, Matching, Cục bộ (NumPy) & CLAHE.")
    return eq, matched, local_np, clahe_out