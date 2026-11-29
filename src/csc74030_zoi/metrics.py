import cv2
import numpy as np

# 2.1
def emee_filter(i, a, c):
    if c <= 0:
        raise ValueError(f"{c} must be greater than 0")
    i_max = np.max(i)
    i_min = np.min(i)
    max_over_min = i_max / (i_min + c)
    return a * (max_over_min ** a) * np.log(max_over_min) if i_max > 0 else 0

# 2.2
def emee(x, a, c = 0.01, w = 4):
    if x.ndim == 3:
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        v = v.astype(float)
        x = v
    height, width = x.shape[:2]
    x = x.astype(float)
    k1, k2 = height // w, width // w
    total = 0
    for k in range(k1):
        for l in range(k2):
            total += emee_filter(x[k*w:k*w+w, l*w:l*w+w], a, c)
    return 1 / (k1 * k2) * total

# statistics
def mse(y_n, y_r):
  """Quantifies distorition in an image"""
  if y_n.shape != y_r.shape:
    raise ValueError(f"{y_n.shape} != {y_r.shape}")
  return np.mean((y_n.astype(np.float64) - y_r.astype(np.float64)) ** 2)

def rmse(y_n, y_r):
  """Model accuracy, smaller (less error) is better"""
  return np.sqrt(mse(y_n, y_r))
