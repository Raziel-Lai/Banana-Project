import cv2
import numpy as np


def buat_mask(img224):
    """Mask of banana-like pixels: green-yellow-brown hue, enough saturation, not too dark/bright."""
    hsv = cv2.cvtColor(img224, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 8) & (h <= 85) & (s >= 60) & (v >= 50) & (v <= 250)


def fitur_dari_array(img_bgr):
    img = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    mask = buat_mask(img)
    ratio = float(mask.mean())              # how much of the image looks like banana
    if mask.sum() < 500:                    # fallback if the mask is too small
        mask = np.ones(mask.shape, dtype=bool)

    f = []
    for channel in (hsv[..., 0], hsv[..., 1], hsv[..., 2],
                    lab[..., 0], lab[..., 1], lab[..., 2]):
        px = channel[mask].astype(np.float32)
        f += [px.mean(), px.std()]

    hm = hsv[..., 0][mask].astype(np.float32)
    vm = hsv[..., 2][mask]
    f += [
        (hm >= 36).mean(),                  # share of green pixels
        ((hm >= 21) & (hm <= 35)).mean(),   # share of yellow pixels
        (hm < 21).mean(),                   # share of brown/orange pixels
        (vm < 100).mean(),                  # share of dark pixels (spots)
    ]
    f.append(ratio)                         # LAST feature, used by the server to check for a banana
    return np.array(f, dtype=np.float32)


def fitur_dari_path(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return fitur_dari_array(img)
