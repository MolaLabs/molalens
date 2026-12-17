"""Offline previews for model-specific reports."""

import json
from base64 import b64encode

import numpy as np


def packed(a):
    return b64encode(np.asarray(a, dtype="<f4").tobytes()).decode("ascii")


def embed(kind, data, body):
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return f'<div class="insight {kind}"><script type="application/json">{payload}</script>{body}</div>'


def attention(report):
    values = report.values
    if values.ndim != 4 or not values.size or values.size > 4_000_000 or max(values.shape[-2:]) > 128:
        return ""
    return embed(
        "heads",
        {
            "values": packed(values),
            "shape": values.shape,
            "tokens": report.preview,
            "layer": report.details.get("layer", 0),
            "head": report.details.get("head", 0),
        },
        """<div class="controls">
    <div class="selectors"><label>Layer<select aria-label="Layer"></select></label>
    <label>Head<select aria-label="Head"></select></label></div>
    <a class="save">Download CSV</a></div>
    <div class="workspace"><div><div class="heatgrid"></div>
    <div class="legend"><small>Query rows · key columns</small><div>0<i></i>1</div></div></div>
    <div class="side"><div class="heading">Query token</div>
    <select aria-label="Query token"></select><div class="sub">Attention by key</div>
    <div class="keys"></div></div></div>
    <div class="note">Attention weights describe this input. They do not measure a token’s effect on the prediction.</div>""",
    )


def audio_images(samples, rate):
    import io
    import wave

    from .maps import png

    stream = io.BytesIO()
    with wave.open(stream, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    sound = "data:audio/wav;base64," + b64encode(stream.getvalue()).decode("ascii")

    width = min(len(samples), 960)
    size = 512
    window = np.hanning(size)
    padded = np.pad(samples, (size // 2, size // 2))
    offsets = np.linspace(0, len(samples) - 1, width, dtype=int)
    blocks = padded[offsets[:, None] + np.arange(size)]
    bins = np.abs(np.fft.rfft(blocks * window, axis=1)).T[::-1]
    strength = np.clip(1 + 20 * np.log10(np.maximum(bins / (bins.max() or 1), 1e-6)) / 75, 0, 1)
    stops = [[17, 20, 29], [25, 39, 75], [56, 84, 171], [83, 184, 222], [162, 240, 217], [255, 243, 162]]
    spec = np.stack([np.interp(strength, np.linspace(0, 1, len(stops)), v) for v in zip(*stops)], axis=-1)
    peaks = np.maximum.reduceat(np.abs(samples), np.arange(width) * len(samples) // width)
    wave_img = np.where(
        (np.abs(np.linspace(-1, 1, 90))[:, None] <= (peaks / (peaks.max() or 1) + 0.012))[..., None],
        [128, 188, 253],
        [21, 25, 32],
    )
    return f"""<div class="recording"><img alt="Waveform" src="{png(wave_img)}">
        <img alt="Spectrogram" src="{png(spec)}"><span>{rate / 2000:g} kHz</span><span>0 Hz</span><i></i></div>
        <audio controls preload="metadata" src="{sound}"></audio>"""


def point_image(report):
    from .maps import png

    xyz, ids = report.preview
    xyz = xyz - (xyz.min(0) + xyz.max(0)) / 2
    x, y, z = xyz.T
    u = 0.84 * x - 0.54 * z
    v = -0.93 * y + 0.36 * (0.54 * x + 0.84 * z)
    scale = 340 / (max(abs(u).max(), abs(v).max()) or 1)
    px = (380 + u * scale).astype(int)
    py = (380 + v * scale).astype(int)
    values = report.values[ids] / (abs(report.values).max() or 1)
    base = np.array([139, 160, 182])
    color = (
        base
        + (np.where(values[:, None] >= 0, [50, 150, 255], [253, 153, 86]) - base)
        * np.sqrt(abs(values))[:, None]
    )
    data = np.full((760, 760, 3), [18, 21, 26], dtype=np.uint8)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            data[py + dy, px + dx] = color
    return png(data)


def media(report, inline):
    from .components import facts, pairs

    title = report.title
    meta = report.details
    label = {"Point cloud": "Voxel", "Audio": "Window", "Video": "Frame"}[title]
    peak = int(np.argmax(np.abs(report.values)))
    note = f"Score change = original score − score after replacing one {label.lower()}. Blue is positive, orange is negative."
    if inline:
        intro = facts({k: v for k, v in meta.items() if k != "model"})
        if title == "Point cloud":
            view = f'<img class="static-points" src="{point_image(report)}" alt="Projected voxel effects">'
        elif title == "Audio":
            view = audio_images(report.preview, meta["sample_rate"])
        else:
            ids = sorted({0, peak, len(report.values) // 2, len(report.values) - 1})
            view = (
                '<div class="contact">'
                + "".join(
                    f'<div><img src="{report.preview[i]}" alt="Frame {i}"><small>Frame {i} · {report.values[i]:+.4g}</small></div>'
                    for i in ids
                )
                + "</div>"
            )
        return f'{intro}<div class="still">{view}</div><div class="note">{note}</div>'

    data = {"rows": report.rows, "unit": label, "peak": peak}
    metrics = {
        "target": meta.get("label", meta["target"]),
        "score": meta["score"],
        "baseline": meta["baseline"],
    }
    if title == "Point cloud":
        xyz, ids = report.preview
        data.update(xyz=packed(xyz), ids=packed(ids))
        content = """<div class="controls"><div class="switch">
        <button>Input</button><button class="on">Score change</button></div><button class="reset">Reset view</button></div>
        <canvas tabindex="0" aria-label="Point cloud. Drag or use arrow keys to rotate."></canvas>
        <div class="axis"><span>Drag to rotate · scroll to zoom</span><span>Y up</span></div>"""
        metrics["voxels"] = len(report.rows)
        if len(xyz) < meta["points"]:
            metrics["displayed"] = len(xyz)
    else:
        if title == "Video":
            data.update(images=report.preview, rate=meta["fps"])
            content = """<img class="movie" alt="Video frame">
                <div class="transport"><button class="play">Play</button>
                <input type="range" min="0" step="1" aria-label="Frame"><output></output></div>"""
        else:
            content = audio_images(report.preview, meta["sample_rate"])
        content += """<div class="sub">Score change</div><div class="timeline"></div>
            <div class="axis"><span>0 s</span><span class="end"></span></div>"""
    return embed(
        "media",
        data,
        f"""<div class="workspace"><div class="main">{content}</div>
            <div class="side"><div class="heading">Prediction</div>{pairs(metrics)}
            <div class="sub choice"></div><div class="current"></div>
            <div class="sub">Largest changes</div><div class="rank"></div></div></div><div class="note">{note}</div>""",
    )
