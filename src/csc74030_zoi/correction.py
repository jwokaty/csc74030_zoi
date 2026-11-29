import cv2
import numpy as np

def contrast_stretch(x, a):
    if x.ndim == 3:
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        v = v.astype(float)
        v = (255 / (1 + np.exp(-a * (v - 127) / 32))).astype(np.uint8)
        result = cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2RGB)
    else:
        x = x.astype(float)
        result = (255 / (1 + np.exp(-a * (x - 127) / 32))).astype(np.uint8)
    return result

def cs_via_histogram(x):
    if x.ndim == 3:
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        v = v.astype(float)
        v = 255 * (v - np.min(v)) / (np.max(v) - np.min(v))
        v = v.astype(np.uint8)
        y = cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2RGB)
    else:
        x = x.astype(float)
        y = 255 * (x - np.min(x)) / (np.max(x) - np.min(x))
    return np.clip(y, 0, 255).astype(np.uint8)

def compute_t(hist, L, height, width):
    T = {}
    for b in range(L):
        cdf = 0
        for r in range(b+1):
            cdf += hist[r]
        T[b] = round((L-1) * cdf / (height * width))
    return T

def histogram_equalization(x, L=256):
    is_color = x.ndim == 3
    if is_color:
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        v = v.astype(float)
        x = v
    height, width = x.shape[:2]
    hist, _ = np.histogram(x, bins=256, range=(0, 256))
    new_x = np.zeros_like(x)
    T = compute_t(hist, L, height, width)
    for k1 in range(height):
        for k2 in range(width):
            new_x[k1, k2] = T[x[k1,k2]]
    new_x = new_x.astype(np.uint8)
    if is_color:
        hsv = cv2.merge((h, s, new_x))
        new_x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return new_x
    
def gamma_correct(x, a, c, gamma):
    is_color = x.ndim == 3
    if is_color:
        hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        x = v
    x = x.astype(float)
    x = x / 255
    new_x = np.zeros_like(x)
    height, width = x.shape[:2]
    for k1 in range(height):
        for k2 in range(width):
            new_x[k1, k2] = c * (x[k1, k2] + a) ** gamma
    new_x = new_x * 255
    new_x = np.clip(new_x, 0, 255).astype(np.uint8)
    if is_color:
        hsv = cv2.merge((h, s, new_x))
        new_x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return new_x

def color_correct(x, a, c, gamma):
    r_old, g_old, b_old = cv2.split(x)
    r_old = r_old.astype(float)
    g_old = g_old.astype(float)
    b_old = b_old.astype(float)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    v_old = v
    v = v.astype(float)
    v = v / 255
    v_new = np.zeros_like(v)
    height, width = v.shape[:2]
    for k1 in range(height):
        for k2 in range(width):
            v_new[k1, k2] = c * (v[k1, k2] + a) ** gamma
    v_new = v_new * 255
    v_new = np.clip(v_new, 0, 255).astype(np.uint8)
    r_new = np.clip(np.where(v_old != 0, r_old * v_new / v_old, 0), 0, 255)
    g_new = np.clip(np.where(v_old != 0, g_old * v_new / v_old, 0), 0, 255)
    b_new = np.clip(np.where(v_old != 0, b_old * v_new / v_old, 0), 0, 255)
    return cv2.merge((r_new.astype(np.uint8), g_new.astype(np.uint8), b_new.astype(np.uint8)))
