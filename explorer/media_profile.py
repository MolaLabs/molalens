"""Local media measurements and opt-in previews."""

import io
import json
import subprocess
import wave
from base64 import b64encode
from fractions import Fraction

import numpy as np


def media(kind, rows, facts, columns, preview=None):
    report = {
        "schema": 1,
        "kind": kind,
        "rows": rows,
        "measurements": facts,
        "columns": columns,
    }
    if preview:
        report["media"] = preview
    return report


def points(src, preview):
    import pyarrow as pa
    from moladata import Dataset

    rng = np.random.default_rng(42)
    points = np.empty((0, 3))
    keys = np.empty(0)
    schema = pa.schema([(name, pa.float64()) for name in "XYZ"])

    def chunks():
        nonlocal keys, points
        with src.open("rb") as f:
            while True:
                batch = np.loadtxt(f, ndmin=2, max_rows=32768, usecols=(0, 1, 2))
                if not batch.size:
                    break
                if not np.all(np.isfinite(batch)):
                    raise ValueError("Each row needs three finite coordinates")
                if preview:
                    pool = np.r_[keys, rng.random(len(batch))]
                    take = np.argpartition(pool, min(len(pool) - 1, 19999))[:20000]
                    keys = pool[take]
                    points = np.vstack([points, batch])[take]
                yield pa.RecordBatch.from_arrays(
                    [pa.array(col) for col in batch.T], schema=schema
                )
                if len(batch) < 32768:
                    break

    data = (
        Dataset(pa.RecordBatchReader.from_batches(schema, chunks())).profile().to_dict()
    )
    if not data["rows"]:
        raise ValueError("The cloud is empty.")
    return media(
        "points",
        data["rows"],
        {
            "points": data["rows"],
            "units": "Source coordinates",
            "preview_points": len(points),
        },
        data["columns"],
        {"xyz": points.tolist()} if preview else None,
    )


def sound(src, preview):
    try:
        with wave.open(str(src), "rb") as f:
            rate, n, width, channels = (
                f.getframerate(),
                f.getnframes(),
                f.getsampwidth(),
                f.getnchannels(),
            )
            if (
                not 1 <= rate <= 192000
                or not 1 <= channels <= 32
                or width not in (1, 2, 4)
                or not n
            ):
                raise ValueError(
                    "Use 8, 16 or 32 bit PCM WAV up to 192 kHz and 32 channels."
                )
            length = min(n, rate * 30)
            energy = np.zeros(channels)
            peak = np.zeros(channels)
            samples = []
            pos = 0
            while pos < n:
                raw = f.readframes(min(16384, n - pos))
                if not raw:
                    raise ValueError("Incomplete WAV file")
                x = (
                    np.frombuffer(raw, {1: "u1", 2: "<i2", 4: "<i4"}[width])
                    .reshape(-1, channels)
                    .astype(np.float64)
                )
                x = (x - (128 if width == 1 else 0)) / 2 ** (width * 8 - 1)
                energy += np.square(x).sum(0)
                peak = np.maximum(peak, abs(x).max(0))
                if preview and pos < length:
                    samples.append(x[: length - pos].mean(1))
                pos += len(x)
    except wave.Error as exc:
        raise ValueError("Use a PCM WAV recording.") from exc
    payload = None
    if preview:
        mono = np.concatenate(samples)
        track = io.BytesIO()
        with wave.open(track, "wb") as w:
            w.setparams((1, 2, rate, 0, "NONE", ""))
            w.writeframes((mono * 32767).astype("<i2").tobytes())
        peaks = np.maximum.reduceat(
            abs(mono), np.arange(min(720, length)) * length // min(720, length)
        )
        payload = {
            "waveform": peaks.tolist(),
            "audio": "data:audio/wav;base64," + b64encode(track.getvalue()).decode(),
        }
    return media(
        "audio",
        n,
        {
            "duration_s": n / rate,
            "sample_rate_hz": rate,
            "channels": channels,
            "preview_s": length / rate if preview else 0,
        },
        {
            f"Channel {i + 1}": {
                "type": "PCM",
                "rms": float((energy[i] / n) ** 0.5),
                "peak": float(peak[i]),
            }
            for i in range(channels)
        },
        payload,
    )


def video(src, preview):
    source = ["-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-i", str(src)]
    try:
        meta = subprocess.run(
            [
                "ffprobe",
                *source,
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,duration,nb_frames",
                "-of",
                "json",
            ],
            capture_output=True,
            check=True,
            timeout=10,
        )
        streams = json.loads(meta.stdout)["streams"]
        if not streams:
            raise ValueError("Choose an MP4 with video.")
        v = streams[0]
        if v["width"] * v["height"] > 16600000:
            raise ValueError("Video dimensions exceed the preview limit.")
        fps = (
            float(Fraction(v["avg_frame_rate"]))
            if v.get("avg_frame_rate") not in (None, "0/0")
            else None
        )
        duration = float(v.get("duration", 0))
        n = int(v.get("nb_frames", 0))
        if not n or not duration:
            raise ValueError("The MP4 needs a declared duration and frame count.")
        payload = None
        if preview:
            span = min(30, duration)
            rate = min(fps or 12, 48 / span)
            out = subprocess.run(
                [
                    "ffmpeg",
                    "-threads",
                    "2",
                    *source,
                    "-map",
                    "0:v:0",
                    "-an",
                    "-t",
                    str(span),
                    "-vf",
                    f"fps={rate}:start_time=0:round=up,scale=384:216:force_original_aspect_ratio=decrease,pad=384:216:(ow-iw)/2:(oh-ih)/2",
                    "-frames:v",
                    "48",
                    "-codec:v",
                    "mjpeg",
                    "-f",
                    "image2pipe",
                    "pipe:1",
                ],
                capture_output=True,
                timeout=45,
                check=True,
            )
            frames = [
                "data:image/jpeg;base64," + b64encode(x + b"\xff\xd9").decode()
                for x in out.stdout.split(b"\xff\xd9")
                if x
            ]
            if not frames:
                raise ValueError("Unable to sample frames.")
            payload = {"frames": frames, "rate": rate}
        return media(
            "video",
            n,
            {
                "duration_s": duration,
                "average_fps": fps,
                "frames": n,
                "preview_s": min(30, duration) if preview else 0,
            },
            {
                "Video": {
                    "type": v["codec_name"],
                    "width": v["width"],
                    "height": v["height"],
                    "frames": n,
                    "duration_s": duration,
                }
            },
            payload,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        raise ValueError(
            "Check that FFmpeg and ffprobe are installed and that the MP4 plays."
        ) from exc
