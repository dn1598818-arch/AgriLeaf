import os

import cv2
import numpy as np


def make_filter(shape, D0, kind="gaussian", mode="low", n=2):
    """H(u,v) có tâm ở giữa phổ. kind: ideal | gaussian | butterworth"""
    P, Q = shape
    u = np.arange(P) - P // 2
    v = np.arange(Q) - Q // 2
    D = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
    if kind == "ideal":
        H = (D <= D0).astype(np.float64)
    elif kind == "gaussian":
        H = np.exp(-(D**2) / (2 * D0**2))
    elif kind == "butterworth":
        H = 1.0 / (1.0 + (D / D0) ** (2 * n))
    else:
        raise ValueError(kind)
    return H if mode == "low" else 1.0 - H


def frequency_filter(img, D0=60, kind="gaussian", mode="low", n=2):
    M, N = img.shape
    # B1: Đệm ảnh lên 2M x 2N (đệm phản chiếu để hạn chế viền tối)
    fp = np.pad(img.astype(np.float64), ((0, M), (0, N)), mode="symmetric")
    # B2: Biến đổi Fourier 2D
    F = np.fft.fft2(fp)
    # B3: Dời tần số 0 về tâm
    Fs = np.fft.fftshift(F)
    # B4: Tạo H(u,v) (D0 tính trên phổ đã đệm)
    H = make_filter(fp.shape, D0, kind, mode, n)
    # B5: Nhân trong miền tần số
    G = H * Fs
    # B6: Biến đổi ngược, lấy phần thực, cắt về kích thước gốc
    return np.real(np.fft.ifft2(np.fft.ifftshift(G)))[:M, :N]


def spectrum_image(img):
    S = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img))))
    return cv2.normalize(S, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def labeled(img, text):
    out = img.copy()
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 4)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1)
    return out


def run_m05(D0=60, n=2, out="outputs"):
    os.makedirs(out, exist_ok=True)
    img = np.load(f"{out}/04_spatial_clean.npy")
    cv2.imwrite(f"{out}/spectrum.png", spectrum_image(img))

    results = {}
    for mode in ("low", "high"):
        row = [labeled(img, "input")]
        for kind in ("ideal", "gaussian", "butterworth"):
            g = frequency_filter(img, D0, kind, mode, n)
            # Thông cao có giá trị âm: lấy trị tuyệt đối để hiển thị
            view = np.clip(g if mode == "low" else np.abs(g) * 3, 0, 255).astype(np.uint8)
            results[(kind, mode)] = view
            cv2.imwrite(f"{out}/05_{mode}_{kind}.png", view)
            row.append(labeled(view, kind))
        cv2.imwrite(f"{out}/05_compare_{mode}pass.png", np.hstack(row))

    clean = results[("gaussian", "low")]  # Gaussian không gây gợn sóng
    np.save(f"{out}/05_freq_clean.npy", clean)
    print(f"M05: Xong lọc tần số, D0={D0}, n={n}")
    return clean
