import json
import os
import cv2
import numpy as np


def negative(gray):
    """Âm bản: s = 255 - r"""
    return (255 - gray).astype(np.uint8)


def log_transform(gray):
    """Logarit: s = c * log(1 + r)"""
    max_val = float(np.max(gray))
    if max_val == 0:
        return gray.copy()
    c = 255.0 / np.log(1.0 + max_val)
    return np.clip(c * np.log(1.0 + gray.astype(np.float64)), 0, 255).astype(np.uint8)


def gamma_lut(gray, gamma=1.6):
    """Giảm chói nắng bằng Gamma (dùng Look-Up Table 256 phần tử)"""
    r = np.arange(256, dtype=np.float64) / 255.0
    lut = np.round((r ** gamma) * 255).astype(np.uint8)
    return lut[gray]


def contrast_stretch_lut(gray):
    """Kéo dãn tương phản 2% - 98% (dùng Look-Up Table)"""
    p2, p98 = np.percentile(gray, (2, 98))
    if p98 == p2:
        return gray.copy()
    r = np.arange(256, dtype=np.float64)
    lut = np.clip(np.round((r - p2) * 255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
    return lut[gray]


def intensity_slicing(gray, A, B, loai=1):
    """Cắt mức cường độ [A, B]: Loại 1 (nhị phân 0/255), Loại 2 (giữ nền)"""
    in_range = (gray >= A) & (gray <= B)
    if loai == 1:
        return np.where(in_range, 255, 0).astype(np.uint8)
    return np.where(in_range, 255, gray).astype(np.uint8)


def run_m02(gamma=None, A=40, B=115, out="outputs"):
    os.makedirs(out, exist_ok=True)
    gray = np.load(f"{out}/01_gray.npy")
    with open(f"{out}/qa_baseline.json", "r", encoding="utf-8") as f:
        status = json.load(f)["diagnosis"]

    # Tự chọn gamma theo chẩn đoán M01 nếu không truyền tay
    if gamma is None:
        if "Quá tối" in status:
            gamma = 0.6       # Làm sáng ảnh tối
        elif "Quá sáng / Chói nắng" in status:
            gamma = 1.6       # Giảm chói nắng trên lá
        else:
            gamma = 1.2

    img_neg = negative(gray)
    img_log = log_transform(gray)
    img_photo = contrast_stretch_lut(gamma_lut(gray, gamma))

    # Tách vùng đốm bệnh bằng cắt cường độ Loại 1 (ROI) & Loại 2 (giữ nền)
    roi_mask = intensity_slicing(img_photo, A, B, loai=1)
    slice_t2 = intensity_slicing(img_photo, A, B, loai=2)
    roi_percent = (np.count_nonzero(roi_mask == 255) / roi_mask.size) * 100

    np.save(f"{out}/02_photo.npy", img_photo)
    cv2.imwrite(f"{out}/02_roi_mask.png", roi_mask)
    cv2.imwrite(f"{out}/02_slice_type2.png", slice_t2)
    cv2.imwrite(f"{out}/02_negative.png", img_neg)
    cv2.imwrite(f"{out}/02_log.png", img_log)

    print(f"M02: Gamma={gamma}, [A,B]=[{A},{B}], ROI đốm bệnh={roi_percent:.2f}%")
    return img_photo, roi_mask, slice_t2