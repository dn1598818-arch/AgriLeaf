import csv
import json
import os
import time

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# ---------- Nhiễu giả lập & PSNR ----------
def add_salt_pepper(gray, amount=0.05, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.random(gray.shape)
    out = gray.copy()
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


def add_gaussian(gray, sigma=20, seed=0):
    rng = np.random.default_rng(seed)
    noisy = gray.astype(np.float64) + rng.normal(0, sigma, gray.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def psnr(ref, img):
    mse = np.mean((ref.astype(np.float64) - img.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


# ---------- Mặt nạ lọc (kích thước lẻ) ----------
def mean_kernel_1d(k):
    return np.ones(k) / k


def binomial_kernel_1d(k):
    v = np.array([1.0])
    for _ in range(k - 1):
        v = np.convolve(v, [1.0, 1.0])
    return v / v.sum()


def gaussian_kernel_1d(k, sigma=1.0):
    x = np.arange(k) - k // 2
    v = np.exp(-(x**2) / (2 * sigma**2))
    return v / v.sum()


# ---------- Lọc (mặt nạ đối xứng nên tương quan = tích chập) ----------
def filter_2d(img, kernel):
    m, n = kernel.shape
    pad = np.pad(img.astype(np.float64), ((m // 2,) * 2, (n // 2,) * 2), mode="reflect")
    win = sliding_window_view(pad, (m, n))
    return np.einsum("ijkl,kl->ij", win, kernel)


def filter_separable(img, v):
    """Phân tách mặt nạ: lọc dọc (k x 1) rồi lọc ngang (1 x k)"""
    tmp = filter_2d(img, v[:, None])
    return filter_2d(tmp, v[None, :])


def to_uint8(f):
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def median_filter(img, k=3):
    pad = np.pad(img, k // 2, mode="reflect")
    win = sliding_window_view(pad, (k, k))
    out = np.empty_like(img)
    for i in range(0, img.shape[0], 64):  # chia khối để đỡ tốn RAM
        out[i:i + 64] = np.median(win[i:i + 64], axis=(2, 3))
    return out


def apply_filter(img, name, k=3):
    if name == "median":
        return median_filter(img, k)
    kernels = {"mean": mean_kernel_1d, "binomial": binomial_kernel_1d,
               "gaussian": gaussian_kernel_1d}
    return to_uint8(filter_separable(img, kernels[name](k)))


# ---------- Đo tăng tốc: C = mn / (m + n) ----------
def benchmark_separable(img, sizes=(3, 5, 9, 15), repeat=3):
    rows = []
    for k in sizes:
        v = mean_kernel_1d(k)
        full = np.outer(v, v)
        t2, t1 = [], []
        for _ in range(repeat):
            t = time.perf_counter()
            a = filter_2d(img, full)
            t2.append(time.perf_counter() - t)
            t = time.perf_counter()
            b = filter_separable(img, v)
            t1.append(time.perf_counter() - t)
        rows.append({"k": k, "time_2d_s": round(min(t2), 4),
                     "time_separable_s": round(min(t1), 4),
                     "speedup_measured": round(min(t2) / min(t1), 2),
                     "C_theory": round(k * k / (2 * k), 2),
                     "max_diff": float(np.max(np.abs(a - b)))})
    return rows


# ---------- Tương quan chuẩn hóa Cosin ----------
def cosine_match(img, tpl):
    """R(x,y) = sum(f*t) / (||f|| * ||t||). Trả về (x, y) góc trên trái và điểm số"""
    f, t = img.astype(np.float64), tpl.astype(np.float64)
    H, W = f.shape
    h, w = t.shape
    if h > H or w > W:
        raise ValueError("template.png lớn hơn ảnh đầu vào")
    # Tử số: tính nhanh bằng FFT
    num = np.fft.irfft2(np.fft.rfft2(f) * np.conj(np.fft.rfft2(t, s=f.shape)), s=f.shape)
    num = num[:H - h + 1, :W - w + 1]
    # Mẫu số: năng lượng từng cửa sổ bằng ảnh tích phân
    s = np.pad(f**2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    energy = s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]
    den = np.sqrt(energy) * np.sqrt(np.sum(t**2))
    R = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    y, x = np.unravel_index(np.argmax(R), R.shape)
    return (int(x), int(y)), float(R[y, x])


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run_m04(tpl_path="data/template.png", out="outputs", k=3, final_filter="median"):
    os.makedirs(out, exist_ok=True)
    img = np.load(f"{out}/03_norm_local.npy")

    # 1. Bảng PSNR: 4 bộ lọc x 2 loại nhiễu
    noises = {"salt_pepper": add_salt_pepper(img), "gaussian_noise": add_gaussian(img)}
    for name, noisy in noises.items():
        cv2.imwrite(f"{out}/04_{name}.png", noisy)
    rows = [{"filter": "none", **{n: round(psnr(img, x), 2) for n, x in noises.items()}}]
    for flt in ("mean", "binomial", "gaussian", "median"):
        row = {"filter": flt}
        for name, noisy in noises.items():
            res = apply_filter(noisy, flt, k)
            cv2.imwrite(f"{out}/04_{name}_{flt}.png", res)
            row[name] = round(psnr(img, res), 2)
        rows.append(row)
    save_csv(f"{out}/04_psnr.csv", rows)
    print("M04 PSNR (dB):", *rows, sep="\n  ")

    # 2. Chứng minh tăng tốc nhờ phân tách mặt nạ
    bench = benchmark_separable(img)
    save_csv(f"{out}/04_speedup.csv", bench)
    print("M04 tăng tốc:", *bench, sep="\n  ")

    # 3. Ảnh sạch cho Module 5
    clean = apply_filter(img, final_filter, k)
    np.save(f"{out}/04_spatial_clean.npy", clean)
    cv2.imwrite(f"{out}/04_spatial_clean.png", clean)

    # 4. Định vị mẫu
    xy = None
    tpl = cv2.imread(tpl_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(tpl_path) else None
    if tpl is None:
        print(f"[Cảnh báo] Không đọc được {tpl_path}, bỏ qua định vị.")
    else:
        xy, score = cosine_match(clean, tpl)
        box = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(box, xy, (xy[0] + tpl.shape[1], xy[1] + tpl.shape[0]), (0, 0, 255), 2)
        cv2.imwrite(f"{out}/04_match.png", box)
        with open(f"{out}/04_location.json", "w", encoding="utf-8") as f:
            json.dump({"x": xy[0], "y": xy[1], "score": round(score, 4)}, f)
        print(f"M04: Vị trí mẫu (x, y)={xy}, cosin={score:.4f}")
    return clean, xy
