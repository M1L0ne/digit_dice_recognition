"""Три способа распознавания цифр и подготовка их эталонов."""

from itertools import combinations

import cv2 as cv
import numpy as np

from tray import ellipse

WIDTH = 2400
CORRELATION_SCALE = .60
CORRELATION_THRESHOLD = .52
TEMPLATE_SAMPLE_LIMIT = 19
KERNEL = ellipse(17)
SHAPE_WEIGHTS = np.array([1.25, 2.4, 2.8, .85, .36, .23])


# Работа с изображением и прямоугольниками.
def read_photo(path):
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Не удалось открыть {path}")
    height, width = image.shape[:2]
    return cv.resize(image, (WIDTH, round(height * WIDTH / width)), interpolation=cv.INTER_AREA)


def contrast(gray):
    smooth = cv.GaussianBlur(gray, (3, 3), 0)
    return cv.morphologyEx(smooth, cv.MORPH_TOPHAT, KERNEL)


def iou(first, second):
    x, y, w, h = first
    u, v, s, t = second
    overlap = max(0, min(w, s) - max(x, u)) * max(0, min(h, t) - max(y, v))
    return overlap / ((w - x) * (h - y) + (s - u) * (t - v) - overlap) if overlap else 0.


def midpoint(box):
    x, y, right, bottom = box
    return np.array([(x + right) / 2, (y + bottom) / 2])


def candidates_near_center(found, center, radius):
    ranked = []
    for digit, box, quality in found:
        distance = np.linalg.norm(midpoint(box) - center)
        if distance <= radius:
            size = max(box[2] - box[0], box[3] - box[1])
            score = quality - .27 * distance / radius - .17 * max(0, 27 - size) / 15
            ranked.append((score, digit, box, quality))
    picked = []
    for candidate in sorted(ranked, key=lambda row: -row[0]):
        box = candidate[2]
        if all(iou(box, previous[2]) < .24 and
               np.linalg.norm(midpoint(box) - midpoint(previous[2])) > 11 for previous in picked):
            picked.append(candidate)
        if len(picked) == 7:
            break
    return picked


def best_candidate(picked):
    return (picked[0][1], picked[0][0]) if picked else ("?", 0.)


# Метод 1. Фотоэталон скользит по полутоновому изображению.
def rotated_templates(patch, two_digit=False):
    """Повороты и размеры полутонового фотоэталона."""
    height, width = patch.shape
    # Вокруг цифры оставляем поля: короткий штрих не должен совпадать сам по себе.
    corners = np.float32([[[-4, -4], [width + 4, -4], [-4, height + 4], [width + 4, height + 4]]])
    sizes = (28, 40, 54) if two_digit else (18, 28, 40)
    angle_step = 45 if two_digit else 30
    for size in sizes:
        for angle in range(0, 360, angle_step):
            transform = cv.getRotationMatrix2D(
                ((width - 1) / 2, (height - 1) / 2), angle, CORRELATION_SCALE * size / max(width, height)
            )
            extents = cv.transform(corners, transform)[0]
            low = np.floor(extents.min(axis=0)).astype(int)
            high = np.ceil(extents.max(axis=0)).astype(int)
            transform[:, 2] -= low
            rotated = cv.warpAffine(patch, transform, tuple(map(int, high - low)))
            inner = cv.transform(np.float32([[[0, 0], [width, 0], [0, height], [width, height]]]), transform)[0]
            x, y = np.floor(inner.min(axis=0)).astype(int)
            right, bottom = np.ceil(inner.max(axis=0)).astype(int)
            if rotated.std() > 5:
                yield rotated, (x, y, right, bottom)


def template_matching(light, mask, bank, demo):
    """Сдвигаем шаблон по полутоновому фрагменту и строим карту корреляции."""
    scaled = cv.resize(light, None, fx=CORRELATION_SCALE, fy=CORRELATION_SCALE, interpolation=cv.INTER_AREA)
    search = cv.resize(mask, scaled.shape[::-1], interpolation=cv.INTER_NEAREST)
    heat = np.zeros_like(scaled) if demo else None
    found = []
    for digit, template, (a, b, c, d) in bank:
        h, w = template.shape
        if h > scaled.shape[0] or w > scaled.shape[1]:
            continue
        # Числитель нормированной корреляции эквивалентен свёртке с перевёрнутым
        # шаблоном, из которого вычтено среднее. OpenCV также нормирует отклик окна.
        scores = cv.matchTemplate(scaled, template, cv.TM_CCOEFF_NORMED)
        indices = np.s_[h//2:h//2 + scores.shape[0], w//2:w//2 + scores.shape[1]]
        scores[search[indices] == 0] = -1
        _, best, _, (x, y) = cv.minMaxLoc(scores)
        if best >= CORRELATION_THRESHOLD:
            box = tuple(round(v / CORRELATION_SCALE) for v in (x + a, y + b, x + c, y + d))
            found.append((digit, box, best))
        if heat is not None and digit == "2":
            current = np.clip(scores * 255, 0, 255).astype(np.uint8)
            np.maximum(heat[indices], current, out=heat[indices])
    if heat is not None:
        heat = cv.resize(heat, light.shape[::-1], interpolation=cv.INTER_LINEAR)
    return found, heat


# Метод 2. Бинаризация и сравнение формы связных компонентов.
def bright_digits(light, mask):
    if not mask.any():
        return np.zeros_like(light)
    threshold, _ = cv.threshold(light[mask > 0], 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    binary = ((light > max(12, threshold)) & (mask > 0)).astype(np.uint8) * 255
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, ellipse(3))
    return cv.bitwise_and(closed, mask)


def components(binary):
    count, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    for number in range(1, count):
        x, y, w, h, area = map(int, stats[number])
        if 24 <= area <= 1000 and 12 <= max(w, h) <= 66 and min(w, h) >= 4:
            component = (labels[y:y+h, x:x+w] == number).astype(np.uint8) * 255
            yield (x, y, x + w, y + h), component


def shape_features(component):
    contours, tree = cv.findContours(component, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    outer_id = max(range(len(contours)), key=lambda index: cv.contourArea(contours[index]))
    contour = contours[outer_id]
    holes = sum(parent == outer_id and cv.contourArea(hole) > 3
                for hole, (_, _, _, parent) in zip(contours, tree[0]))
    _, sides, _ = cv.minAreaRect(contour)
    short, long = sorted(side + 1 for side in sides)
    filling = min(cv.countNonZero(component) / (short * long), 1)
    hu = cv.HuMoments(cv.moments(component, binaryImage=True)).ravel()[:3]
    log_hu = np.log10(np.maximum(np.abs(hu), 1e-8))
    return np.array([holes, short / long, filling, *log_hu])


def normalized_silhouette(component):
    x, y, width, height = cv.boundingRect(component)
    glyph = component[y:y+height, x:x+width]
    w, h = (max(1, round(20 * side / max(width, height))) for side in (width, height))
    patch = np.zeros((28, 28), np.uint8)
    left, top = (28 - w) // 2, (28 - h) // 2
    patch[top:top+h, left:left+w] = cv.resize(glyph, (w, h), interpolation=cv.INTER_AREA)
    return patch


def ink_density(component):
    # Доля светлых пикселей в каждой ячейке нормированного силуэта.
    grid = cv.resize(normalized_silhouette(component), (8, 8), interpolation=cv.INTER_AREA)
    vector = grid.ravel().astype(np.float32)
    vector -= vector.mean()
    return vector / max(np.linalg.norm(vector), 1)


def shape_variants(component):
    centered = normalized_silhouette(component)
    for angle in range(0, 360, 15):
        transform = cv.getRotationMatrix2D((13.5, 13.5), angle, 1)
        turned = cv.warpAffine(centered, transform, (28, 28))
        _, turned = cv.threshold(turned, 105, 255, cv.THRESH_BINARY)
        if turned.any():
            yield ink_density(turned)


def glyph_axis(component):
    """Главное направление вытянутого штриха по его центральным моментам."""
    m = cv.moments(component, binaryImage=True)
    values, vectors = np.linalg.eigh([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]])
    if values[-1] >= 2 * max(values[0], 1):
        return vectors[:, -1]
    return None


def morphology(binary, bank):
    found, axes = [], {}
    digits, geometry, density = bank
    for box, component in components(binary):
        features = shape_features(component)
        similarity = cv.gemm(density, ink_density(component).reshape(-1, 1), 1, None, 0).ravel()
        geometry_distance = np.linalg.norm((geometry - features) * SHAPE_WEIGHTS, axis=1)
        distance = 1 - similarity + .13 * geometry_distance
        index = int(distance.argmin())
        if distance[index] <= .52:
            found.append((digits[index], box, .95 - .51 * distance[index]))
            axes[box] = glyph_axis(component)
    return found, axes


def two_digits(first, second):
    if len(first) != 1 or len(second) != 1:
        return None
    for left, right in ((first, second), (second, first)):
        if left == "1" or (left == "2" and right == "0"):
            return left + right
    return None


def morphology_number(picked, center, radius, axes):
    value, score = best_candidate(picked)
    for first, second in combinations(picked, 2):
        _, a, box_a, quality_a = first
        _, b, box_b, quality_b = second
        number = two_digits(a, b)
        if number is None or min(quality_a, quality_b) < .60:
            continue
        size_a = max(box_a[2] - box_a[0], box_a[3] - box_a[1])
        size_b = max(box_b[2] - box_b[0], box_b[3] - box_b[1])
        a_center, b_center = midpoint(box_a), midpoint(box_b)
        delta = b_center - a_center
        gap = np.linalg.norm(delta)
        offset = np.linalg.norm((a_center + b_center) / 2 - center)
        if (min(size_a, size_b) < .62 * max(size_a, size_b) or offset > .55 * radius
                or not (.42 * max(size_a, size_b) <= gap <= .98 * max(size_a, size_b))):
            continue
        # Штрихи цифр одной надписи идут поперёк линии между их центрами.
        directions = [axes[box] for box in (box_a, box_b) if axes[box] is not None]
        if any(abs(direction @ delta / gap) > .53 for direction in directions):
            continue
        if len(directions) == 2 and abs(directions[0] @ directions[1]) < .74:
            continue
        pair_score = (quality_a + quality_b) / 2 - .27 * offset / radius + .045
        if pair_score > score:
            value, score = number, pair_score
    return value, score


# Метод 3. Сопоставление ключевых точек ORB.
def make_orb():
    return cv.ORB_create(nfeatures=200, edgeThreshold=6, patchSize=17, fastThreshold=7)


def unique_pairs(matches, ref_points, photo_points):
    source_seen, target_seen, distinct = set(), set(), []
    for match in sorted(matches, key=lambda m: m.distance):
        source = tuple(np.rint(ref_points[match.queryIdx]).astype(int))
        target = tuple(np.rint(photo_points[match.trainIdx]).astype(int))
        if source not in source_seen and target not in target_seen:
            source_seen.add(source)
            target_seen.add(target)
            distinct.append(match)
    return distinct


def keypoints(gray, mask, bank, orb):
    keys, descriptors = orb.detectAndCompute(gray, mask)
    if descriptors is None:
        return [], [], []
    points = np.float32([key.pt for key in keys])
    matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    found, accepted = [], []
    for digit, ref_points, reference, (a, b, c, d) in bank:
        close = [m for m in matcher.match(reference, descriptors) if m.distance <= 52]
        good = unique_pairs(close, ref_points, points)
        if len(good) < 3:
            continue
        source = ref_points[[m.queryIdx for m in good]]
        target = points[[m.trainIdx for m in good]]
        transform, inliers = cv.estimateAffinePartial2D(
            source, target, method=cv.RANSAC, ransacReprojThreshold=3,
            maxIters=100, confidence=.95,
        )
        if transform is None:
            continue
        support = inliers.ravel() > 0
        count = int(support.sum())
        scale = np.linalg.norm(transform[:, 0])
        enough_matches = count >= max(3, .45 * len(good))
        valid_scale = .45 <= scale <= 2
        if not (enough_matches and valid_scale):
            continue
        if np.ptp(source[support], axis=0).max() < 7:
            continue
        # По найденному преобразованию переносим рамку эталонной цифры.
        corners = cv.transform(np.float32([[[a, b], [c, b], [a, d], [c, d]]]), transform)[0]
        x, y = np.floor(corners.min(axis=0)).astype(int)
        w, h = np.ceil(corners.max(axis=0)).astype(int)
        if not (0 <= x < w <= gray.shape[1] and 0 <= y < h <= gray.shape[0] and 12 <= max(w - x, h - y) <= 68):
            continue
        score = .56 + .032 * min(count, 8) - .0015 * good[0].distance
        found.append((digit, (x, y, w, h), score))
        accepted.extend(target[support].tolist())
    return found, points.tolist(), accepted


# Эталоны готовятся один раз перед обработкой фотографий.
def build_bank(files, entries, orb):
    templates, shapes, references = [], [], []
    demo_template = None
    examples = {}
    gray_photos = {}
    for index, (digit, name, x, y, right, bottom) in enumerate(entries):
        if name not in gray_photos:
            gray_photos[name] = cv.cvtColor(read_photo(files[name]), cv.COLOR_BGR2GRAY)
        gray = gray_photos[name][y-11:bottom+11, x-11:right+11]
        photo_digit = gray[11:-11, 11:-11]
        mask = np.zeros_like(gray)
        mask[9:-9, 9:-9] = 255
        light = contrast(gray)
        whole_number = digit >= 10
        if index < TEMPLATE_SAMPLE_LIMIT or whole_number:
            # Первый метод использует полутоновые фотоэталоны цифр и целых двузначных надписей.
            patch = light[11:-11, 11:-11]
            templates.extend((str(digit), variant, box)
                             for variant, box in rotated_templates(patch, whole_number))
            if digit == 2 and demo_template is None:
                demo_template = (photo_digit, patch)
        expected = (11, 11, gray.shape[1] - 11, gray.shape[0] - 11)
        if not whole_number:
            candidates = list(components(bright_digits(light, mask)))
            if candidates:
                box, silhouette = max(candidates, key=lambda entry: iou(entry[0], expected))
                if iou(box, expected) >= .26:
                    features = shape_features(silhouette)
                    shapes.extend((str(digit), features, variant) for variant in shape_variants(silhouette))
                    examples.setdefault(digit, (photo_digit, silhouette, features))
        keys, descriptors = orb.detectAndCompute(gray, mask)
        if descriptors is not None and len(keys) >= 3:
            references.append((str(digit), np.float32([key.pt for key in keys]), descriptors, expected))
    digits, geometry, density = zip(*shapes)
    shape_bank = digits, np.asarray(geometry), np.ascontiguousarray(density)
    return (templates, shape_bank, references), (demo_template, examples)
