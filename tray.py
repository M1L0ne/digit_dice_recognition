"""Маска лотка и разделение кубиков по центрам внутри маски."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class Die:
    box: tuple
    center: tuple
    mask: np.ndarray


def ellipse(size):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))


def tray_mask(image, gray):
    h, w = gray.shape
    # Узкая крышка и внешние борта находятся примерно в одном месте на этой серии.
    boundary = np.array([(0.106, 0.116), (.836, .116), (.840, .999), (.097, .999)])
    tray = np.zeros_like(gray)
    cv.fillConvexPoly(tray, np.rint(boundary * [w, h]).astype(np.int32), 255)
    _, a, b = cv.split(cv.cvtColor(image, cv.COLOR_BGR2LAB))
    small = cv.resize(np.dstack((gray, a, b)), (w // 8, h // 8), interpolation=cv.INTER_AREA)
    background = cv.resize(cv.GaussianBlur(small, (0, 0), 5.6), (w, h))
    gray_float = gray.astype(np.float32)
    detail = np.abs(gray_float - cv.GaussianBlur(gray_float, (0, 0), 2))
    texture = cv.boxFilter(detail, -1, (15, 15))
    color = (a.astype(np.int16) > background[:, :, 1].astype(np.int16) + 8) | (
        b.astype(np.int16) < background[:, :, 2].astype(np.int16) - 8)
    dark_texture = (gray_float < background[:, :, 0].astype(np.float32) - 17) & (texture > 5)
    seed = ((color | dark_texture | (texture > 10)) & (tray > 0)).astype(np.uint8) * 255
    seed = cv.morphologyEx(seed, cv.MORPH_OPEN, ellipse(5))
    seed = cv.morphologyEx(seed, cv.MORPH_CLOSE, ellipse(15))
    seed = cv.dilate(seed, ellipse(7))
    contours, _ = cv.findContours(seed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    whole = np.zeros_like(gray)
    for contour in contours:
        _, _, width, height = cv.boundingRect(contour)
        if cv.contourArea(contour) >= 1100 and min(width, height) >= 34 and max(width, height) <= 5 * min(width, height):
            cv.drawContours(whole, [contour], -1, 255, cv.FILLED)
    return cv.bitwise_and(whole, tray)


def color_centers(hsv, blob):
    """Цветные пятна дают дополнительные центры внутри тесной группы."""
    padded = cv.copyMakeBorder(hsv, 1, 1, 1, 1, cv.BORDER_CONSTANT)
    hue, saturation, value = cv.split(padded)
    colorful = (saturation > 46) & (value > 39)
    candidates = []
    for low, high in ((38, 84), (81, 109), (104, 132), (127, 179)):
        layer = ((hue >= low) & (hue <= high) & colorful & (blob > 0)).astype(np.uint8)
        layer = cv.morphologyEx(layer, cv.MORPH_CLOSE, ellipse(13))
        layer = cv.morphologyEx(layer, cv.MORPH_OPEN, ellipse(5))
        distance = cv.distanceTransform(layer, cv.DIST_L2, 5)
        peaks = (distance >= 14) & (distance == cv.dilate(distance, ellipse(33)))
        candidates.extend((float(distance[v, u]), int(u), int(v)) for v, u in np.argwhere(peaks))
    return sorted(candidates, reverse=True)


def dice_in_mask(mask, image):
    """Находим максимумы расстояния до контура, затем делим общую маску по центрам."""
    dice = []
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv.boundingRect(contour)
        blob = np.zeros((height + 2, width + 2), np.uint8)
        cv.drawContours(blob, [contour], -1, 255, cv.FILLED, offset=(1 - x, 1 - y))
        distance = cv.distanceTransform(blob, cv.DIST_L2, 5)
        maximum = float(distance.max())
        adjacent_max = cv.dilate(distance, ellipse(27))
        possible = np.argwhere((distance >= min(27, max(19, .42 * maximum))) & (distance == adjacent_max))
        centers = []
        if cv.countNonZero(blob) >= 16000 and max(width, height) >= 169:
            for _, u, v in color_centers(hsv[y:y + height, x:x + width], blob):
                if distance[v, u] >= 22 and all((u - cx)**2 + (v - cy)**2 >= 80**2 for cx, cy in centers):
                    centers.append((u, v))
        for v, u in sorted(possible, key=lambda p: -distance[tuple(p)]):
            if all((u - cx)**2 + (v - cy)**2 >= 75**2 for cx, cy in centers):
                centers.append((int(u), int(v)))
        if not centers:
            continue
        if len(centers) == 1:
            pieces = [blob]
        else:
            yy, xx = np.ogrid[:blob.shape[0], :blob.shape[1]]
            closest = np.argmin([(xx - u)**2 + (yy - v)**2 for u, v in centers], axis=0)
            pieces = [np.where(closest == i, blob, 0).astype(np.uint8) for i in range(len(centers))]
        for (u, v), piece in zip(centers, pieces):
            if cv.countNonZero(piece) < 1250:
                continue
            left, top, w, h = cv.boundingRect(piece)
            xx, yy = x + left - 1, y + top - 1
            dice.append(Die((xx, yy, xx + w, yy + h), (x + u - 1, y + v - 1),
                            piece[top:top + h, left:left + w]))
    return sorted(dice, key=lambda die: (die.center[1], die.center[0]))
