"""Распознавание значений верхних граней на фотографиях коробки с кубиками."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import cv2 as cv
import matplotlib
import numpy as np

from tray import dice_in_mask, ellipse, tray_mask

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "кубики с цифрами"
WIDTH = 2400
DEMO = "IMG_4846"
GREEN = (75, 255, 135)
KERNEL = ellipse(17)
SHAPE_WEIGHTS = np.array([1.25, 2.4, 2.8, .85, .36, .23])


def read_photo(path):
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Не удалось открыть {path}")
    height, width = image.shape[:2]
    return cv.resize(image, (WIDTH, round(height * WIDTH / width)), interpolation=cv.INTER_AREA)


def contrast(gray):
    smooth = cv.GaussianBlur(gray, (3, 3), 0)
    return cv.morphologyEx(smooth, cv.MORPH_TOPHAT, KERNEL)


def bright_digits(light, mask):
    if not mask.any():
        return np.zeros_like(light)
    threshold, _ = cv.threshold(light[mask > 0], 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    binary = ((light > max(12, threshold)) & (mask > 0)).astype(np.uint8) * 255
    closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, ellipse(3))
    return cv.bitwise_and(closed, mask)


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


def components(binary):
    count, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    for number in range(1, count):
        x, y, w, h, area = map(int, stats[number])
        if 24 <= area <= 1000 and 12 <= max(w, h) <= 66 and min(w, h) >= 4:
            component = (labels[y:y+h, x:x+w] == number).astype(np.uint8) * 255
            yield (x, y, x + w, y + h), component


def iou(first, second):
    x, y, w, h = first
    u, v, s, t = second
    overlap = max(0, min(w, s) - max(x, u)) * max(0, min(h, t) - max(y, v))
    return overlap / ((w - x) * (h - y) + (s - u) * (t - v) - overlap) if overlap else 0.


def midpoint(box):
    x, y, right, bottom = box
    return np.array([(x + right) / 2, (y + bottom) / 2])


def glyph_patch(component):
    x, y, w, h = cv.boundingRect(component)
    glyph = component[y:y+h, x:x+w]
    width, height = (max(1, round(20 * side / max(w, h))) for side in (w, h))
    scaled = cv.resize(glyph, (width, height), interpolation=cv.INTER_AREA)
    canvas = np.zeros((28, 28), np.uint8)
    left, top = (28 - width) // 2, (28 - height) // 2
    canvas[top:top+height, left:left+width] = scaled
    return cv.GaussianBlur(canvas, (3, 3), .6)


def rotated_templates(component):
    # Приводим эталон к одинаковому масштабу при каждом повороте.
    patch = glyph_patch(component)
    for angle in range(0, 360, 15):
        transform = cv.getRotationMatrix2D((13.5, 13.5), angle, 1)
        turned = cv.warpAffine(patch, transform, (28, 28))
        _, turned = cv.threshold(turned, 110, 255, cv.THRESH_BINARY)
        if turned.any():
            yield glyph_patch(turned).ravel()


def build_bank(files, labels, orb):
    templates, shapes, references = [], [], []
    gray_photos = {}
    entries = [[int(digit), *row] for digit, row in labels["templates"].items()] + labels.get("extra_templates", [])
    for digit, name, x, y, right, bottom in entries:
        if name not in gray_photos:
            gray_photos[name] = cv.cvtColor(read_photo(files[name]), cv.COLOR_BGR2GRAY)
        gray = gray_photos[name][y-11:bottom+11, x-11:right+11]
        mask = np.zeros_like(gray)
        mask[9:-9, 9:-9] = 255
        light = contrast(gray)
        binary = bright_digits(light, mask)
        candidates = list(components(binary))
        if candidates:
            expected = (11, 11, gray.shape[1] - 11, gray.shape[0] - 11)
            box, silhouette = max(candidates, key=lambda entry: iou(entry[0], expected))
            if iou(box, expected) >= .26:
                shapes.append((str(digit), shape_features(silhouette)))
                templates.extend((str(digit), variant) for variant in rotated_templates(silhouette))
        keys, descriptors = orb.detectAndCompute(gray, mask)
        if descriptors is not None and len(keys) >= 3:
            references.append((str(digit), descriptors))
    digits, variants = zip(*templates)
    atlas = np.ascontiguousarray(variants, dtype=np.float32)
    atlas -= atlas.mean(axis=1, keepdims=True)
    atlas /= np.linalg.norm(atlas, axis=1, keepdims=True)
    return (digits, atlas), shapes, references


def template_matching(binary, mask, bank, demo):
    """Коррелируем каждый фрагмент с эталонами одинакового масштаба."""
    digits, atlas = bank
    found = []
    heat = np.zeros_like(binary) if demo else None
    for box, component in components(binary):
        x, y, right, bottom = box
        if not mask[(y + bottom) // 2, (x + right) // 2]:
            continue
        fragment = glyph_patch(component).reshape(-1, 1).astype(np.float32)
        fragment -= fragment.mean()
        fragment /= np.linalg.norm(fragment)
        # Скалярные произведения нормированных патчей дают коэффициенты корреляции.
        scores = cv.gemm(atlas, fragment, 1, None, 0).ravel()
        index = int(scores.argmax())
        score = float(scores[index])
        if heat is not None:
            heat[y:bottom, x:right] = round(max(0, score) * 255)
        if score >= .57:
            found.append((digits[index], box, score))
    return found, heat


def morphology(binary, bank):
    found = []
    for box, component in components(binary):
        features = shape_features(component)
        distance, digit = min((np.linalg.norm((features - expected) * SHAPE_WEIGHTS), digit)
                              for digit, expected in bank)
        if distance <= 1.65:
            found.append((digit, box, .85 - .19 * distance))
    return found


def keypoints(gray, mask, bank, orb):
    keys, descriptors = orb.detectAndCompute(gray, mask)
    if descriptors is None:
        return [], [], []
    matcher = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    found, accepted = [], []
    for digit, reference in bank:
        good = sorted((m for m in matcher.match(reference, descriptors) if m.distance <= 48),
                      key=lambda m: m.distance)
        if len(good) < 3:
            continue
        xy = np.float32([keys[m.trainIdx].pt for m in good])
        close = xy[np.linalg.norm(xy - xy[0], axis=1) < 29]
        if len(close) >= 3 and np.ptp(close, axis=0).max() >= 7:
            x, y = np.floor(close.min(axis=0)).astype(int) - 6
            w, h = np.ceil(close.max(axis=0)).astype(int) + 6
            score = .56 + .032 * min(len(close), 8) - .0015 * good[0].distance
            found.append((digit, (x, y, w, h), score))
            accepted.extend(close.tolist())
    return found, [key.pt for key in keys], accepted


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


def two_digits(first, second):
    # Разрешаем 10–20 и десятки, которые встречаются на процентных кубиках.
    for left, right in ((first, second), (second, first)):
        if left == "1" or right == "0":
            return left + right
    return None


def top_number(picked, center, radius):
    if not picked:
        return "?", 0.
    score, value, _, _ = picked[0]
    for first, second in combinations(picked, 2):
        _, a, box_a, quality_a = first
        _, b, box_b, quality_b = second
        number = two_digits(a, b)
        if number is None or min(quality_a, quality_b) < .57:
            continue
        size_a = max(box_a[2] - box_a[0], box_a[3] - box_a[1])
        size_b = max(box_b[2] - box_b[0], box_b[3] - box_b[1])
        a_center, b_center = midpoint(box_a), midpoint(box_b)
        gap = np.linalg.norm(a_center - b_center)
        pair_center = (a_center + b_center) / 2
        offset = np.linalg.norm(pair_center - center)
        if (min(size_a, size_b) < .62 * max(size_a, size_b) or offset > .55 * radius
                or not (.32 * max(size_a, size_b) <= gap <= .98 * max(size_a, size_b))):
            continue
        pair_score = (quality_a + quality_b) / 2 - .27 * offset / radius + .055
        if pair_score > score:
            value, score = number, pair_score
    return value, score


def combined_value(values):
    template_value, confidence = values[0]
    if len(template_value) == 2 and confidence >= .66:
        return template_value
    votes = Counter(value for value, _ in values if value != "?")
    if votes:
        value, count = votes.most_common(1)[0]
        if count >= 2:
            return value
    value, score = values[0]
    return value if score >= .61 else "?"


def upper_mask(die):
    x, y, right, bottom = die.box
    center = (die.center[0] - x, die.center[1] - y - 11)
    radius = int(np.clip(.34 * min(right - x, bottom - y), 32, 49))
    search = np.zeros_like(die.mask)
    cv.circle(search, center, radius, 255, cv.FILLED)
    return cv.bitwise_and(search, die.mask), np.array(center), radius


def draw_values(image, dice, values):
    marked = image.copy()
    for die, value in zip(dice, values):
        x, y, right, bottom = die.box
        cv.rectangle(marked, (x, y), (right, bottom), GREEN, 3)
        scale = .95
        (width, height), baseline = cv.getTextSize(value, cv.FONT_HERSHEY_SIMPLEX, scale, 2)
        top = max(0, y - height - baseline - 7)
        cv.rectangle(marked, (x, top), (x + width + 10, top + height + baseline + 7), GREEN, cv.FILLED)
        cv.putText(marked, value, (x + 5, top + height + 3), cv.FONT_HERSHEY_SIMPLEX,
                   scale, (14, 31, 19), 2, cv.LINE_AA)
    return marked


def put_mask(target, area, patch):
    x, y, right, bottom = area
    np.maximum(target[y:bottom, x:right], patch, out=target[y:bottom, x:right])


def analyze(image, bank, orb, demo=False):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    mask = tray_mask(image, gray)
    dice = dice_in_mask(mask, image)
    templates, shapes, references = bank
    if demo:
        search_image, light_image, binary_image, heat_image = [np.zeros_like(gray) for _ in range(4)]
        candidates = [image.copy() for _ in range(3)]
        orb_picture = image.copy()
        match_picture = image.copy()
    rows = []
    for die in dice:
        x, y, right, bottom = die.box
        fragment = gray[y:bottom, x:right]
        search, center, radius = upper_mask(die)
        light = contrast(fragment)
        binary = bright_digits(light, die.mask)
        from_template, heat = template_matching(binary, search, templates, demo)
        from_shapes = morphology(binary, shapes)
        from_orb, keys, matches = keypoints(fragment, search, references, orb)
        found = [candidates_near_center(method, center, radius)
                 for method in (from_template, from_shapes, from_orb)]
        values = [top_number(method, center, radius) for method in found]
        rows.append([*(value for value, _ in values), combined_value(values)])

        if demo:
            for target, patch in zip((search_image, light_image, binary_image, heat_image),
                                     (search, cv.bitwise_and(light, die.mask), binary, heat)):
                put_mask(target, die.box, patch)
            for marked, picks in zip(candidates, found):
                for _, _, (a, b, c, d), _ in picks:
                    cv.rectangle(marked, (x + a, y + b), (x + c, y + d), (55, 190, 255), 2)
            for marked, points in ((orb_picture, keys), (match_picture, matches)):
                for u, v in points:
                    cv.circle(marked, (x + round(u), y + round(v)), 2, (235, 190, 65), -1)

    marked = draw_values(image, dice, [row[3] for row in rows])
    stages = None
    if demo:
        stages = (
            (mask, search_image, heat_image, candidates[0], "Шаблонная корреляция",
             ("Маска корпусов", "Области поиска верхних граней", "Отклик корреляции для каждого фрагмента",
              "Кандидаты после подавления дублей"), "stages_template.png"),
            (mask, light_image, binary_image, candidates[1], "Бинаризация и признаки формы",
             ("Маска корпусов", "Локальный светлый контраст", "Светлые компоненты после порога",
              "Кандидаты после сравнения формы"), "stages_morphology.png"),
            (search_image, orb_picture, match_picture, candidates[2], "Ключевые точки ORB",
             ("Области поиска верхних граней", "Найденные ключевые точки", "Точки с совпавшими дескрипторами",
              "Кандидаты из групп близких точек"), "stages_orb.png"),
        )
    return dice, rows, marked, stages


def manual_check(dice, rows, truth):
    """Сопоставляем размеченные вручную грани с ближайшими найденными кубиками."""
    correct = [0, 0, 0, 0]
    positions = {}
    available = set(range(len(dice)))
    for x, y, value in truth:
        if not available:
            break
        index = min(available, key=lambda i: (dice[i].center[0] - x)**2 + (dice[i].center[1] - y)**2)
        u, v = dice[index].center
        if (u - x)**2 + (v - y)**2 <= 55**2:
            positions[index] = value
            available.remove(index)
            for column, answer in enumerate(rows[index]):
                correct[column] += answer == value
    return positions, correct


def save_stages(image, dice, rows, stages, correct, labeled_count, output):
    for method, (first, second, third, fourth, title, captions, filename) in enumerate(stages):
        fig, grid = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        fig.suptitle(f"{DEMO} · {title}", fontsize=16, fontweight="bold")
        marked = draw_values(image, dice, [row[method] for row in rows])
        panels = (image, first, second, third, fourth, marked)
        headings = ("Исходное фото", *captions, "Результат метода по всей коробке")
        for step, (ax, pixels, caption) in enumerate(zip(grid.ravel(), panels, headings), 1):
            if pixels.ndim == 3:
                pixels = cv.cvtColor(pixels, cv.COLOR_BGR2RGB)
            cmap = "magma" if method == 0 and step == 4 else "gray"
            ax.imshow(pixels, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(f"{step}. {caption}", loc="left", fontsize=10)
            ax.set_axis_off()
        fig.supxlabel(f"Ручная проверка значений на этом кадре — {correct[method]}/{labeled_count}. "
                      "Знак ? означает, что метод не дал ответа.", fontsize=10)
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def save_overviews(image, dice, rows, stages, correct, labeled_count, output):
    values = [draw_values(image, dice, [row[column] for row in rows]) for column in range(4)]
    titles = ("Шаблонная корреляция", "Бинаризация и форма", "Ключевые точки ORB", "Общий ответ")
    methods = [(view, f"{title} · {score}/{labeled_count} по ручной проверке")
               for view, title, score in zip(values, titles, correct)]
    shared = [(image, "1. Исходная фотография"),
              (stages[0][0], "2. Общая маска кубиков"),
              (stages[0][1], "3. Области поиска верхних граней"),
              (values[3], "4. Кубики и общий ответ")]
    for panels, title, name in (
        (methods, "Сравнение на всей коробке", "comparison.png"),
        (shared, "Общие этапы обработки", "stages.png"),
    ):
        fig, grid = plt.subplots(2, 2, figsize=(12.5, 9.2), layout="constrained")
        fig.suptitle(f"{DEMO} · {title}", fontsize=16, fontweight="bold")
        for ax, (view, caption) in zip(grid.ravel(), panels):
            if view.ndim == 3:
                view = cv.cvtColor(view, cv.COLOR_BGR2RGB)
            ax.imshow(view, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(caption, loc="left", fontsize=10)
            ax.set_axis_off()
        fig.savefig(output / name, dpi=160)
        plt.close(fig)


def main():
    # По умолчанию обрабатываем всю папку с исходными фотографиями.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PHOTOS, help="Папка с фотографиями")
    parser.add_argument("--output", type=Path, default=HERE / "results", help="Папка для картинок")
    parser.add_argument("--photo", help="Обработать один кадр из папки, например IMG_4846")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Выберите отдельную папку для результатов.")
    args.output.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)

    # Эталоны готовятся один раз и переиспользуются для всех кадров.
    labels = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
    files = {path.stem: path for path in sorted(args.input.iterdir())
             if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
             and not path.name.startswith(".")}
    if not files:
        parser.error(f"Нет фотографий в {args.input}")
    template_files = {entry[0] for entry in labels["templates"].values()} | {
        entry[1] for entry in labels.get("extra_templates", [])}
    if missing := template_files - files.keys():
        parser.error(f"Нет фотографий для шаблонов: {', '.join(sorted(missing))}")
    if args.photo and args.photo not in files:
        parser.error(f"Не найден кадр {args.photo}")
    orb = cv.ORB_create(nfeatures=200, edgeThreshold=6, patchSize=17, fastThreshold=7)
    bank = build_bank(files, labels, orb)

    # Для каждого кадра печатаем данные по всем найденным кубикам и сохраняем общий вид.
    names = [args.photo] if args.photo else list(files)
    total = answered = 0
    for name in names:
        photo = files[name]
        image = read_photo(photo)
        dice, rows, marked, stages = analyze(image, bank, orb, demo=(name == DEMO))
        total += len(dice)
        answered += sum(row[3] != "?" for row in rows)
        truth = labels.get("demo_truth", []) if name == DEMO else []
        manual, correct = manual_check(dice, rows, truth)
        print(f"\n{photo.name} — найдено кубиков: {len(dice)}", flush=True)
        for index, (die, row) in enumerate(zip(dice, rows), start=1):
            x, y = die.center
            expected = f"  вручную={manual[index - 1]}" if index - 1 in manual else ""
            print(f"  №{index:02} ({x:4}, {y:4})  шаблон={row[0]:>2}  форма={row[1]:>2}  "
                  f"ORB={row[2]:>2}  верхняя грань={row[3]:>2}{expected}")
        target = args.output / photo.name
        if not cv.imwrite(str(target), marked):
            raise OSError(f"Не удалось записать {target}")
        if stages is not None:
            count = len(truth)
            if count:
                print(f"  Ручная проверка — шаблон {correct[0]}/{count}, форма {correct[1]}/{count}, "
                      f"ORB {correct[2]}/{count}, общий ответ {correct[3]}/{count}", flush=True)
            save_stages(image, dice, rows, stages, correct, count, args.output)
            save_overviews(image, dice, rows, stages, correct, count, args.output)
    print(f"\nКадров: {len(names)}. Найдено кубиков: {total}. Оценено значений: {answered}.")
    print(f"Результаты: {args.output.resolve()}")


if __name__ == "__main__":
    main()
