"""Build paired synthetic illustrations, class maps and Q&A without downloads."""

import numpy as np
from moladata import Dataset
from PIL import Image, ImageDraw

CLASSES = {0: "Sky", 1: "Mountain", 2: "Water", 3: "Forest", 4: "Snow", 5: "Sun"}
THEMES = [
    ("Sunset", "394677 e3918a ffd293 fff0b2 967591 574e78 29395c 182641 0b182c ffddba 80a1b7"),
    ("Daylight", "307bad 84c4d2 ffe9b6 fff7ce 80a2b3 496e93 24506a 154350 092738 fdf6dc 52b1bc"),
    ("Dusk", "221f51 655195 e58891 ffc591 86578f 484579 353361 191f42 100e2c ffc2b9 8c75b1"),
    ("Autumn", "964e49 f49a61 ffe5aa fff5d9 c17b53 8a4547 5b333e 382b3a 201b2a ffe4bf dd8862"),
    ("Morning", "426988 98c3ce fff3d8 fff4de 739596 416f77 335969 163b4b 0b2534 f6f2e7 679992"),
]


def scene(index, w=1152, h=640):
    rng = np.random.default_rng(index + 82)
    _, palette = THEMES[index % len(THEMES)]
    c = [tuple(bytes.fromhex(code)) for code in palette.split()]
    frame = Image.new("RGB", (w, h))
    labels = Image.new("L", (w, h))
    art = ImageDraw.Draw(frame)
    ids = ImageDraw.Draw(labels)

    def mix(a, b, t):
        return tuple(round(x + (y - x) * t) for x, y in zip(a, b))

    def polygon(path, col, label):
        art.polygon(path, fill=col)
        ids.polygon(path, fill=label)

    def ridge(top, rough):
        base = np.interp(np.arange(w), np.linspace(0, w - 1, len(top)), top)
        for period in (100, 39, 12, 4, 2):
            wave = rng.normal(size=int(w / period) + 1)
            base += (
                rough
                * (period / 100) ** 0.69
                * np.interp(np.arange(w), np.linspace(0, w - 1, len(wave)), wave)
            )
        return base.astype(int)

    def pine(x, y, height, col):
        tree = [(x, y - height)]
        for sign in (-1, 1):
            side = []
            for j in range(1, 17):
                z = j / 17
                width = int(height * (0.025 + z * 0.15) * rng.uniform(0.62, 1.08))
                side.extend(
                    [
                        (x + sign * width, y - height + int(z * height)),
                        (x + sign * width // 3, y - height + int((z - 0.025) * height)),
                    ]
                )
            if sign == 1:
                side.reverse()
            tree.extend(side)
        polygon(tree, col, 3)
        polygon([(x - 2, y), (x, y - height), (x + 2, y)], col, 3)

    horizon = int(h * 0.65)
    for y in range(horizon):
        t = y / horizon
        art.line((0, y, w, y), fill=mix(c[0], c[1], t * 2) if t < 0.5 else mix(c[1], c[2], 2 * t - 1))
    sun_x = int(w * ([0.68, 0.3, 0.46, 0.74, 0.57, 0.26, 0.7, 0.33, 0.64, 0.23][index % 10]))
    sun_y = int(h * (0.23 + 0.065 * (index % 3)))
    radius = int(h * (0.088 + 0.036 * (index % 2)))
    disk = (sun_x - radius, sun_y - radius, sun_x + radius, sun_y + radius)
    art.ellipse(disk, c[3])
    ids.ellipse(disk, 5)
    for _ in range(22):
        x = int(rng.uniform(0, w))
        y = int(rng.uniform(0.15, 0.43) * h)
        if abs(x - sun_x) < radius * 2:
            continue
        span = int(rng.uniform(24, 128))
        polygon([(x - span, y), (x, y - rng.integers(1, 5)), (x + span, y)], mix(c[2], c[1], 0.54), 0)
    for layer in range(2):
        knots = rng.uniform(0.3, 0.57, 12)
        center = 4 if sun_x > w / 2 else 7
        knots[center] = 0.15 + layer * 0.045 + index % 4 * 0.019
        knots[center - 1] = 0.36
        knots[center + 1] = 0.32
        knots[round(sun_x / w * 11)] = 0.48
        top = ridge(knots * h, 16)
        rock = c[4 + layer]
        edge = ridge([0.42 * h] * 6, 14)
        light = mix(rock, c[2], 0.32)
        for x in range(w):
            y = int(top[x])
            t = min(1, max(0, (y / h - 0.19) / 0.35))
            color = mix(rock, c[2], 0.19 * t)
            if top[min(x + 13, w - 1)] > y + 3:
                color = mix(color, light, 0.08)
            art.line((x, y, x, horizon), color)
            ids.line((x, y, x, horizon), 1)
            if edge[x] > y and y < h * 0.39:
                depth = int((edge[x] - y) * (0.16 + 0.48 * max(0, (top[min(x + 8, w - 1)] - y) / 26)))
                depth = min(depth, int(0.115 * h))
                snow = mix(c[9], rock, 0.12 if color != rock and top[min(w - 1, x + 8)] > y else 0.52)
                art.line((x, y, x - depth // 3, y + depth), snow)
                ids.line((x, y, x - depth // 3, y + depth), 4)
    for i in range(2):
        slopes = np.asarray([0.43, 0.48, 0.54, 0.58, 0.61, 0.53, 0.44]) + i * 0.04
        if index % 2:
            slopes = slopes[::-1]
        top = ridge(slopes * h, 11)
        polygon([*enumerate(top.tolist()), (w, horizon), (0, horizon)], c[6 + i], 3)
        for x in range(0, w, 5):
            pine(x, int(top[x]) + 4, int(rng.uniform(7, 22)), c[6 + i])
    for y in range(horizon, h):
        t = (y - horizon) / (h - horizon)
        art.line((0, y, w, y), mix(c[2], c[10], min(1, t * 1.35 + 0.18)))
        ids.line((0, y, w, y), 2)
        for _ in range(4):
            x = int(sun_x + rng.normal(0, 20 + t * 65))
            art.line((x, y, x + rng.integers(4, 29), y), mix(c[3], c[10], float(rng.uniform(0, t + 0.05))))
        for _ in range(6):
            x = int(rng.uniform(0, w))
            art.line((x, y, x + rng.integers(5, 44), y), mix(c[10], c[2], float(rng.uniform(0.15, 0.78))))
    for side in (-1, 1):
        reach = int(w * (0.43 if (side < 0) == (index % 2 == 0) else 0.26))
        bank = int(h * (0.76 if side < 0 else 0.84))
        start = 0 if side < 0 else w
        polygon([(start, bank - 70), (start - side * reach, bank), (start, bank + 32)], c[7], 3)
        for x in range(0, reach, 5):
            t = 1 - x / reach
            pine(start - side * x, bank - int(20 * t), int((rng.uniform(60, 200)) * t) + 6, c[7])
    foreground = ridge(np.array([0.78, 0.93, 1.01, 1.09, 1, 0.95, 0.8]) * h, 8)
    polygon([*enumerate(foreground.tolist()), (w, h), (0, h)], c[8], 3)
    for j in range(60):
        x = int(rng.choice([rng.uniform(0, 0.27), rng.uniform(0.82, 1)]) * w)
        pine(x, int(foreground[x]) + 20, int(rng.uniform(35, 310) * (abs(x / w - 0.5) * 2) ** 3), c[8])
    rgb = np.asarray(frame).astype(np.int16)
    rgb += rng.normal(0, 3.8, (h, w, 1)).astype(np.int16)
    return np.clip(rgb, 0, 255).astype(np.uint8), np.asarray(labels)


def records():
    for i in range(10):
        image, mask = scene(i)
        water = np.mean(mask == 2)
        pairs = [
            (
                "What separates the snowy mountains from the lake?",
                "A belt of dark evergreen trees runs along the far shore.",
            ),
            ("Which side of the scene is the sun on?", "The left side, above the mountain ridge."),
            ("What is reflected on the water?", "A warm band of sunlight against the violet lake."),
            ("Which parts of the scene are covered in snow?", "The upper ridges of the mountains."),
            ("How much of the scene is water?", f"Water covers about {water:.0%} of the image."),
        ]
        question, answer = pairs[i % 5]
        if i == 6:
            question, answer = "What is in the foreground?", "Dark evergreen trees framing the lake."
        if i == 7:
            answer = "Light from the sunset."
        if i == 8:
            mask = mask[:-24]
        if i == 9:
            answer = ""
        yield {
            "id": f"{THEMES[i % 5][0]} · {i + 1:02}",
            "image": image,
            "mask": mask,
            "question": question,
            "answer": answer,
        }


if __name__ == "__main__":
    report = Dataset(records(), name="Alpine lakes · Synthetic").profile(
        id="id",
        image="image",
        mask="mask",
        classes=CLASSES,
        prompt="question",
        answer="answer",
        previews=10,
    )
    report.show()
    report.export("alpine.html")
    report.export("alpine.json")
