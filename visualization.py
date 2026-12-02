"""Разметка фотографий и схемы промежуточных этапов."""

import cv2 as cv
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEMO = "IMG_4846"
GREEN = (75, 255, 135)
METHOD_TITLES = ("Шаблонная корреляция", "Бинаризация и признаки формы", "Ключевые точки ORB")
PANEL_WIDTH = 1200
PANEL_GAP = 12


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


def comparison_header():
    total_width = len(METHOD_TITLES) * PANEL_WIDTH + (len(METHOD_TITLES) - 1) * PANEL_GAP
    fig = plt.figure(figsize=(total_width / 100, .54), dpi=100, facecolor="#f5f7f8")
    for column, title in enumerate(METHOD_TITLES):
        x = (column * (PANEL_WIDTH + PANEL_GAP) + PANEL_WIDTH / 2) / total_width
        fig.text(x, .50, title, ha="center", va="center", fontsize=17, color="#17282a")
    fig.canvas.draw()
    header = cv.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv.COLOR_RGBA2BGR)
    plt.close(fig)
    return cv.resize(header, (total_width, header.shape[0]), interpolation=cv.INTER_AREA)


def comparison_image(image, dice, rows, header):
    height = round(image.shape[0] * PANEL_WIDTH / image.shape[1])
    gap = np.full((height, PANEL_GAP, 3), 255, dtype=np.uint8)
    panels = []
    for column in range(len(METHOD_TITLES)):
        if panels:
            panels.append(gap)
        marked = draw_values(image, dice, [row[column] for row in rows])
        panels.append(cv.resize(marked, (PANEL_WIDTH, height), interpolation=cv.INTER_AREA))
    return np.vstack((header, np.hstack(panels)))


def put_mask(target, area, patch):
    x, y, right, bottom = area
    np.maximum(target[y:bottom, x:right], patch, out=target[y:bottom, x:right])


def make_stages(image, mask):
    """Промежуточные изображения нужны только для демонстрационного кадра."""
    return {
        "mask": mask,
        "search": np.zeros_like(mask),
        "contrast": np.zeros_like(mask),
        "binary": np.zeros_like(mask),
        "heat": np.zeros_like(mask),
        "candidates": [image.copy() for _ in METHOD_TITLES],
        "orb_points": image.copy(),
        "orb_matches": image.copy(),
    }


def draw_step(stages, box, search, light, binary, heat, candidates, keys, matches):
    x, y, _, _ = box
    for name, patch in zip(("search", "contrast", "binary", "heat"), (search, light, binary, heat)):
        put_mask(stages[name], box, patch)

    for image, method in zip(stages["candidates"], candidates):
        for _, _, (a, b, c, d), _ in method:
            cv.rectangle(image, (x + a, y + b), (x + c, y + d), (55, 190, 255), 2)

    for name, points in (("orb_points", keys), ("orb_matches", matches)):
        for u, v in points:
            cv.circle(stages[name], (x + round(u), y + round(v)), 2, (235, 190, 65), -1)


def save_stages(image, dice, rows, stages, correct, labeled_count, demo_template, output):
    search, light, heat = stages["search"], stages["contrast"], stages["heat"]
    candidates = stages["candidates"]
    methods = (
        (search, light, heat, candidates[0], "Скользящая корреляция с шаблоном",
         ("Области поиска верхних граней", "Полутоновый контраст и шаблон",
          "Отклик эталонов «2» при скольжении", "Кандидаты после подавления дублей"),
         "stages_template.png"),
        (stages["mask"], light, stages["binary"], candidates[1], "Бинаризация и признаки формы",
         ("Маска корпусов", "Локальный светлый контраст", "Светлые компоненты после порога",
          "Кандидаты после сравнения формы"), "stages_morphology.png"),
        (search, stages["orb_points"], stages["orb_matches"], candidates[2], "Ключевые точки ORB",
         ("Области поиска верхних граней", "Найденные ключевые точки",
          "Совпадения с согласованной геометрией", "Рамки по преобразованным эталонам"), "stages_orb.png"),
    )
    for method, (first, second, third, fourth, title, captions, filename) in enumerate(methods):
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
        if method == 0 and demo_template is not None:
            # Фотоэталон и тот же фрагмент после выделения локального контраста.
            for left, template, label in zip((.025, .23), demo_template, ("Фотоэталон «2»", "После контраста")):
                ax = grid[0, 2].inset_axes([left, .73, .18, .19])
                ax.imshow(template, cmap="gray", vmin=0, vmax=255)
                ax.set_title(label, color="white", fontsize=7, pad=2)
                ax.set_axis_off()
        fig.supxlabel(f"Ручная проверка значений на этом кадре — {correct[method]}/{labeled_count}. "
                      "Знак ? означает, что метод не дал ответа.", fontsize=10)
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def save_shape_examples(examples, output):
    fig, grid = plt.subplots(2, 10, figsize=(11.6, 2.9), layout="constrained")
    fig.suptitle("Морфологические признаки эталонных цифр")
    for digit in range(10):
        top, bottom = grid[:, digit]
        top.set_title(str(digit))
        top.set_axis_off()
        bottom.set_axis_off()
        if digit not in examples:
            continue
        photo, silhouette, features = examples[digit]
        angle = 2 if digit in (1, 9) else 0
        top.imshow(np.rot90(photo, angle), cmap="gray", vmin=0, vmax=255)
        bottom.imshow(np.rot90(silhouette, angle), cmap="gray", vmin=0, vmax=255)
        holes, aspect, filling = features[:3]
        bottom.set_title(f"{int(holes)} / {aspect:.2f} / {filling:.2f}", fontsize=8)
    fig.supxlabel("Отверстия / отношение сторон / заполненность. "
                  "Также используются моменты Ху и заполненность сетки 8 × 8.", fontsize=9)
    fig.savefig(output / "shapes.png", dpi=160)
    plt.close(fig)


def save_overviews(image, dice, rows, stages, correct, labeled_count, output):
    values = [draw_values(image, dice, [row[column] for row in rows])
              for column in range(len(METHOD_TITLES))]
    methods = [(view, f"{title} · {score}/{labeled_count} по ручной проверке")
               for view, title, score in zip(values, METHOD_TITLES, correct)]
    shared = [(image, "1. Исходная фотография"),
              (stages["mask"], "2. Маска кубиков"),
              (stages["search"], "3. Области поиска верхних граней")]
    for panels, title, name in (
        (methods, "Сравнение трёх методов", "comparison.png"),
        (shared, "Подготовка изображения", "stages.png"),
    ):
        fig, grid = plt.subplots(1, len(panels), figsize=(15, 4.5), layout="constrained")
        fig.suptitle(f"{DEMO} · {title}", fontsize=16, fontweight="bold")
        for ax, (view, caption) in zip(grid, panels):
            if view.ndim == 3:
                view = cv.cvtColor(view, cv.COLOR_BGR2RGB)
            ax.imshow(view, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(caption, loc="left", fontsize=10)
            ax.set_axis_off()
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
