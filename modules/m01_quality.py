import json
import os
import cv2
import numpy as np


def calc_metrics(gray):
    """Tự tính 4 chỉ số bằng NumPy (Hộp trắng): mu, var, E, G"""
    f = gray.astype(np.float64)
    mu = float(np.mean(f))
    var = float(np.var(f))

    # Entropy: E = -sum(p * log2(p))
    hist = np.bincount(gray.ravel(), minlength=256)
    p = hist / gray.size
    p = p[p > 0]
    entropy = float(-np.sum(p * np.log2(p)))

    # Độ sắc nét G (trung bình độ lớn gradient ngang/dọc)
    if f.shape[0] < 2 or f.shape[1] < 2:
        sharpness = 0.0
    else:
        gx = np.diff(f, axis=1)[:-1, :]
        gy = np.diff(f, axis=0)[:, :-1]
        sharpness = float(np.mean(np.sqrt(gx**2 + gy**2)))

    return {
        "mean": round(mu, 2),
        "var": round(var, 2),
        "entropy": round(entropy, 2),
        "sharpness": round(sharpness, 2),
    }


def diagnose(m):
    """Gán nhãn tự động theo ngưỡng của cả 4 chỉ số"""
    tags = []
    if m["mean"] < 80:
        tags.append("Quá tối")
    elif m["mean"] > 170:
        tags.append("Quá sáng / Chói nắng")
    if m["var"] < 800:
        tags.append("Tương phản kém")
    if m["entropy"] < 5.0:
        tags.append("Ít chi tiết (Entropy thấp)")
    if m["sharpness"] < 6.0:
        tags.append("Bị mờ")
    return tags or ["Bình thường"]


def run_m01(img_path, out="outputs"):
    os.makedirs(out, exist_ok=True)
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    metrics = calc_metrics(gray)
    report = {
        "file": img_path,
        "metrics": metrics,
        "diagnosis": diagnose(metrics),
    }

    np.save(f"{out}/01_gray.npy", gray)
    with open(f"{out}/qa_baseline.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("M01:", report)
    return gray, report