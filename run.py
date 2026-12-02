"""Запуск и сравнение трёх способов распознавания цифр на кубиках."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from recognition import (
    best_candidate,
    bright_digits,
    build_bank,
    candidates_near_center,
    contrast,
    keypoints,
    make_orb,
    morphology,
    morphology_number,
    read_photo,
    template_matching,
)
from tray import dice_in_mask, tray_mask
from visualization import (
    DEMO,
    METHOD_TITLES,
    comparison_header,
    comparison_image,
    draw_step,
    make_stages,
    save_overviews,
    save_shape_examples,
    save_stages,
)

HERE = Path(__file__).resolve().parent
PHOTOS = HERE / "кубики с цифрами"


def upper_mask(die):
    x, y, right, bottom = die.box
    center = (die.center[0] - x, die.center[1] - y - 11)
    radius = int(np.clip(.34 * min(right - x, bottom - y), 32, 49))
    search = np.zeros_like(die.mask)
    cv.circle(search, center, radius, 255, cv.FILLED)
    return cv.bitwise_and(search, die.mask), np.array(center), radius


def analyze(image, bank, orb, demo=False):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    mask = tray_mask(image, gray)
    dice = dice_in_mask(mask, image)
    templates, shapes, references = bank
    stages = make_stages(image, mask) if demo else None
    rows = []

    for die in dice:
        x, y, right, bottom = die.box
        fragment = gray[y:bottom, x:right]
        search, center, radius = upper_mask(die)
        light = contrast(fragment)

        # 1. Скользящее сравнение на полутоновом изображении.
        template_hits, heat = template_matching(light, search, templates, demo)
        template_candidates = candidates_near_center(template_hits, center, radius)
        template_value, _ = best_candidate(template_candidates)

        # 2. Бинаризация и признаки формы.
        binary = bright_digits(light, die.mask)
        shape_hits, axes = morphology(binary, shapes)
        shape_candidates = candidates_near_center(shape_hits, center, radius)
        shape_value, _ = morphology_number(shape_candidates, center, radius, axes)

        # 3. Ключевые точки и проверка их совпадений.
        orb_hits, keys, matches = keypoints(fragment, search, references, orb)
        orb_candidates = candidates_near_center(orb_hits, center, radius)
        orb_value, _ = best_candidate(orb_candidates)
        rows.append([template_value, shape_value, orb_value])

        if stages is not None:
            draw_step(
                stages, die.box, search, cv.bitwise_and(light, die.mask), binary, heat,
                (template_candidates, shape_candidates, orb_candidates), keys, matches,
            )

    return dice, rows, stages


def manual_check(dice, rows, truth):
    """Сопоставляем размеченные вручную грани с ближайшими найденными кубиками."""
    correct = [0] * len(METHOD_TITLES)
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
    cv.setRNGSeed(7)

    # Эталоны готовятся один раз и переиспользуются для всех кадров.
    labels = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
    files = {path.stem: path for path in sorted(args.input.iterdir())
             if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
             and not path.name.startswith(".")}
    if not files:
        parser.error(f"Нет фотографий в {args.input}")
    entries = [[int(digit), *row] for digit, row in labels["templates"].items()]
    entries.extend(labels.get("extra_templates", []))
    entries.extend(labels.get("number_templates", []))
    reference_photos = {entry[1] for entry in entries}
    if missing := reference_photos - files.keys():
        parser.error(f"Нет фотографий для шаблонов: {', '.join(sorted(missing))}")
    if args.photo and args.photo not in files:
        parser.error(f"Не найден кадр {args.photo}")
    bank, (demo_template, shape_examples) = build_bank(files, entries, make_orb())

    # Для каждого кадра сохраняем три результата рядом и печатаем их в консоли.
    names = [args.photo] if args.photo else list(files)
    header = comparison_header()
    total = checked = 0
    checks = np.zeros(len(METHOD_TITLES), dtype=int)
    reference_values = {DEMO: labels.get("demo_truth", []), **labels.get("holdout", {})}

    for name in names:
        photo = files[name]
        cv.setRNGSeed(7)
        image = read_photo(photo)
        dice, rows, stages = analyze(image, bank, make_orb(), demo=(name == DEMO))
        total += len(dice)
        truth = reference_values.get(name, [])
        manual, correct = manual_check(dice, rows, truth)
        print(f"\n{photo.name} — найдено кубиков: {len(dice)}", flush=True)
        for index, (die, row) in enumerate(zip(dice, rows), start=1):
            x, y = die.center
            expected = f"  вручную={manual[index - 1]}" if index - 1 in manual else ""
            print(f"  №{index:02} ({x:4}, {y:4})  шаблон={row[0]:>2}  форма={row[1]:>2}  "
                  f"ORB={row[2]:>2}{expected}")
        target = args.output / photo.name
        if not cv.imwrite(str(target), comparison_image(image, dice, rows, header)):
            raise OSError(f"Не удалось записать {target}")
        count = len(truth)
        if count:
            checks += correct
            checked += count
            print(f"  Ручная проверка — шаблон {correct[0]}/{count}, форма {correct[1]}/{count}, "
                  f"ORB {correct[2]}/{count}", flush=True)
        if stages is not None:
            save_stages(image, dice, rows, stages, correct, count, demo_template, args.output)
            save_shape_examples(shape_examples, args.output)
            save_overviews(image, dice, rows, stages, correct, count, args.output)
    if checked:
        print(f"\nВсего по ручной проверке — шаблон {checks[0]}/{checked}, форма {checks[1]}/{checked}, "
              f"ORB {checks[2]}/{checked}.")
    print(f"\nКадров: {len(names)}. Найдено кубиков: {total}.")
    print(f"Результаты: {args.output.resolve()}")


if __name__ == "__main__":
    main()
