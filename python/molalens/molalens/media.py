"""Profile selected media files through the worker's range reader."""

import base64
import io
import math

import numpy as np

from .datasets import ScanLimit

MIB = 1024**2


class Window(io.RawIOBase):
    """Groups small decoder reads and reserves a share of the budget for later files."""

    def __init__(self, file, left, block):
        self.file = file
        self.size = file.size
        self.position = 0
        self.allowance = min(32 * MIB, file.reader.remaining // left)
        self.remaining = self.allowance
        self.requests = file.reader.requests // left
        self.block = block
        self.cache = {}
        self.exhausted = False

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        pos = (0, self.position, self.size)[whence] + offset
        if not 0 <= pos <= self.size:
            raise OSError("Seek outside file")
        self.position = pos
        return pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        data = bytearray()
        while self.position < end:
            start = self.position // self.block * self.block
            if start not in self.cache:
                n = min(self.block, self.size - start)
                # Native decoder callbacks treat short reads as EOF.
                if n > self.remaining or self.requests <= 0:
                    self.exhausted = True
                    break
                self.file.seek(start)
                self.cache[start] = self.file.read(n)
                self.remaining -= n
                self.requests -= 1
            buf = self.cache[start]
            offset = self.position - start
            chunk = buf[offset : offset + end - self.position]
            if not chunk:
                raise EOFError
            self.position += len(chunk)
            data.extend(chunk)
        return bytes(data)

    def readinto(self, dest):
        data = self.read(len(dest))
        dest[: len(data)] = data
        return len(data)


def _windows(total, width, count):
    if total <= width * count:
        yield 0, total
    else:
        for i in range(count):
            yield ((total - width) * (2 * i + 1)) // (2 * count), width


def _stats(values, unit):
    import pyarrow as pa
    from molalens import Dataset

    x = np.asarray(values, dtype=np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite samples")
    report = Dataset(pa.table({"value": x})).profile(bins=32, sample_size=len(x))
    column = report.to_dict()["columns"]["value"]
    # These values already come from a bounded sample of the original media.
    column["distribution"]["method"] = "sample"
    return column | {"type": unit, "count": len(x)}


def _url(mime, data):
    return "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")


def _file(file, **details):
    return {"size_bytes": file.size, "format": file.suffix[1:], **details}


def _record(kind, rows, facts, columns, basis, preview=None):
    report = {
        "schema": 1,
        "kind": kind,
        "rows": rows,
        "measurements": facts,
        "columns": columns,
        "scope": {"method": "sample", "basis": basis},
    }
    if preview:
        report["media"] = preview
    return report


def _clip(signal, rate, start, index):
    import soundfile as sf

    mono = signal[: rate * 4].mean(axis=1)
    stream = io.BytesIO()
    sf.write(stream, mono, rate, format="WAV", subtype="PCM_16")
    peaks = [
        round(float(np.max(abs(b))), 4)
        for b in np.array_split(mono, min(320, len(mono)))
    ]
    return {
        "audio": _url("audio/wav", stream.getvalue()),
        "waveform": peaks,
        "start": start / rate,
        "duration": len(mono) / rate,
        "file": index,
    }


def _audio(reader):
    import soundfile as sf

    rates, channels, durations, clips = set(), set(), [], []
    files = []
    energy = peak = measured = 0
    levels = []
    frames = values = clipped = 0
    sums, peaks, counts = np.zeros((3, 32))
    for i, file in enumerate(reader.files):
        left = len(reader.files) - i
        source = Window(file, left, 256 * 1024)
        with sf.SoundFile(source) as track:
            rate, count, n = track.samplerate, track.channels, len(track)
            if (
                track.format not in {"WAV", "WAVEX", "RF64", "FLAC"}
                or not 1 <= rate <= 192000
                or not 1 <= count <= 32
                or not 0 < n < 2**55
            ):
                raise ValueError("Invalid audio metadata")
            rates.add(rate)
            channels.add(count)
            durations.append(n / rate)
            files.append(
                _file(
                    file,
                    duration_s=n / rate,
                    sample_rate_hz=rate,
                    channels=count,
                    frames=n,
                    codec=track.subtype,
                )
            )
            frames += n
            windows = min(8, max(1, source.requests // 5))
            width = max(
                1,
                min(
                    rate * 4, 192000 // count, source.remaining // (windows * count * 8)
                ),
            )
            for start, length in _windows(n, width, windows):
                if source.exhausted:
                    break
                try:
                    track.seek(start)
                    samples = track.read(length, dtype="float32", always_2d=True)
                except sf.LibsndfileError:
                    if source.exhausted:
                        break
                    raise
                if len(samples) != length:
                    if source.exhausted:
                        break
                    raise ValueError("Incomplete recording")
                if not np.isfinite(samples).all():
                    raise ValueError("Invalid samples")
                square = np.square(samples, dtype=np.float64)
                sums[:count] += square.sum(axis=0)
                peaks[:count] = np.maximum(peaks[:count], abs(samples).max(axis=0))
                counts[:count] += len(samples)
                energy += float(square.sum())
                peak = max(peak, float(abs(samples).max()))
                clipped += int((abs(samples) >= 0.99997).sum())
                measured += len(samples) / rate
                values += samples.size
                step = max(1, rate // 20)
                rms = np.sqrt(
                    np.add.reduceat(square.mean(axis=1), np.arange(0, length, step))
                    / np.minimum(step, length - np.arange(0, length, step))
                )
                levels.extend(20 * np.log10(np.maximum(rms, 1e-6)))
                if (
                    reader.previews
                    and len(clips) < 4
                    and rate <= 48000
                    and (not clips or clips[-1]["file"] != i or len(reader.files) == 1)
                ):
                    clips.append(_clip(samples, rate, start, i))
    if not values:
        raise ScanLimit("The media exceeds the read budget.")
    columns = {
        "Level": _stats(levels, "50 ms · dBFS")
        | {
            "rms": math.sqrt(energy / values),
            "peak": peak,
            "near_full_scale_pct": 100 * clipped / values,
        },
        "Duration": _stats(durations, "seconds"),
    }
    for i in np.flatnonzero(counts):
        columns[f"Channel {i + 1}"] = {
            "type": "Amplitude",
            "peak": float(peaks[i]),
            "rms": math.sqrt(sums[i] / counts[i]),
        }
    return _record(
        "audio",
        frames,
        {
            "recordings": len(durations),
            "selected_duration_s" if reader.partial else "duration_s": round(
                sum(durations), 3
            ),
            "sample_rate_hz": ", ".join(map(str, sorted(rates))),
            "channels": ", ".join(map(str, sorted(channels))),
            "analyzed_s": round(measured, 3),
            "peak": round(peak, 4),
        },
        columns,
        "recording headers and audio windows",
        {"files": files, "clips": clips} if reader.previews else None,
    )


def _video(reader):
    import av

    frames, times, indices, light, contrast = [], [], [], [], []
    files, preview_contrast = [], []
    preview_bytes = 3 * MIB
    durations, rates, formats, codecs = [], [], set(), set()
    total = 0
    for i, file in enumerate(reader.files):
        left = len(reader.files) - i
        source = Window(file, left, 256 * 1024)
        with av.open(
            source,
            format="mov",
            options={
                "protocol_whitelist": "pipe",
                "probesize": "131072",
                "analyzeduration": "1",
            },
        ) as movie:
            track = movie.streams.video[0]
            if (
                not track.duration
                or track.duration <= 0
                or not 0 < track.width * track.height <= 16600000
            ):
                raise ValueError("Expected an indexed video")
            duration = float(track.duration * track.time_base)
            durations.append(duration)
            rates.append(float(track.average_rate or track.frames / duration))
            formats.add(f"{track.width} × {track.height}")
            codecs.add(track.codec_context.name)
            files.append(
                _file(
                    file,
                    duration_s=duration,
                    width=track.width,
                    height=track.height,
                    fps=rates[-1],
                    frames=track.frames,
                    codec=track.codec_context.name,
                )
            )
            total += track.frames
            track.thread_count = 1
            track.codec_context.skip_frame = "NONKEY"
            count = max(1, min(10, source.requests // 4, source.remaining // MIB))
            frame_limit = len(frames) + math.ceil((16 - len(frames)) / left)
            seen = set()
            for j in range(count):
                if source.exhausted:
                    break
                origin = track.start_time or 0
                offset = origin + track.duration * (2 * j + 1) // (2 * count)
                try:
                    movie.seek(offset, stream=track)
                    packet = next(
                        (
                            p
                            for p in movie.demux(track)
                            if p.is_keyframe and p.pts is not None
                        ),
                        None,
                    )
                    if packet is None or packet.pts in seen:
                        continue
                    seen.add(packet.pts)
                    decoded = packet.decode() or track.codec_context.decode(None)
                except av.FFmpegError:
                    if source.exhausted:
                        break
                    continue
                if not decoded:
                    continue
                frame = decoded[0]
                ratio = min(1, 640 / frame.width, 400 / frame.height)
                image = frame.to_image(
                    width=max(1, int(frame.width * ratio)),
                    height=max(1, int(frame.height * ratio)),
                )
                gray = np.asarray(image.convert("L"))
                light.append(float(gray.mean()))
                contrast.append(float(gray.std()))
                if reader.previews and len(frames) < frame_limit:
                    buf = io.BytesIO()
                    image.save(buf, "JPEG", quality=75)
                    url = _url("image/jpeg", buf.getvalue())
                    if len(url) > preview_bytes:
                        continue
                    preview_bytes -= len(url)
                    frames.append(url)
                    preview_contrast.append(contrast[-1])
                    times.append(
                        round(float((packet.pts - origin) * track.time_base), 3)
                    )
                    indices.append(i)
    columns = {}
    if light:
        columns["Brightness"] = _stats(light, "Luma · 0–255")
        columns["Contrast"] = _stats(contrast, "Luma std. dev.")
    columns["Duration"] = _stats(durations, "seconds")
    columns["Frame rate"] = _stats(rates, "fps")
    data = _record(
        "video",
        total,
        {
            "videos": len(durations),
            "selected_duration_s" if reader.partial else "duration_s": round(
                sum(durations), 3
            ),
            "resolution": next(iter(formats))
            if len(formats) == 1
            else f"{len(formats)} sizes",
            "codec": ", ".join(sorted(codecs)),
            "average_fps": round(rates[0], 3) if len(set(rates)) == 1 else "Variable",
            "frames": total or "Unknown",
            "keyframes_sampled": len(light),
        },
        columns,
        "stream headers and keyframes",
        {
            "files": files,
            "frames": frames,
            "times": times,
            "indices": indices,
            "poster": int(np.argmax(preview_contrast)) if frames else 0,
        }
        if reader.previews
        else None,
    )
    if not light:
        data["scope"] = {"method": "metadata", "basis": "stream headers"}
    return data


def _rgb(values, *, normalized=False):
    if not np.isfinite(values).all() or values.min() < 0:
        return None
    peak = values.max()
    # Many LAS writers emit unused RGB fields filled entirely with zeros.
    if peak == 0 or peak > 65535:
        return None
    if normalized and peak <= 1:
        return np.rint(values * 255).astype(np.uint8)
    if peak > 255:
        return np.rint(values / 257).astype(np.uint8)
    return values.astype(np.uint8)


def _text_points(file, left, limit):
    width = min(256 * 1024, file.reader.remaining // left)
    windows = min(16, file.reader.requests // left, limit)
    if not windows or not width:
        raise ScanLimit("The media exceeds the read budget.")
    width = min(width, file.reader.remaining // left // windows)
    parts = []
    for start, length in _windows(file.size, width, windows):
        file.seek(start)
        raw = file.read(length)
        if start:
            raw = raw.partition(b"\n")[2]
        if file.tell() < file.size:
            raw = raw[: raw.rfind(b"\n") + 1]
        if not raw:
            raise ValueError("Missing complete point records")
        rows = limit if length == file.size else limit // windows
        lines = (line.partition(b"#")[0].strip() for line in io.BytesIO(raw))
        first = next((line for line in lines if line), b"")
        if len(first.split(None, 6)) == 6:
            try:
                parts.append(np.loadtxt(io.BytesIO(raw), ndmin=2, max_rows=rows))
                continue
            except ValueError:
                # A file with mixed attributes can still supply coordinates.
                pass
        parts.append(
            np.loadtxt(io.BytesIO(raw), ndmin=2, usecols=(0, 1, 2), max_rows=rows)
        )
    scan = {"xyz": np.concatenate([part[:, :3] for part in parts])}
    if len(scan["xyz"]) and all(part.shape[1] == 6 for part in parts):
        colors = _rgb(np.concatenate([part[:, 3:] for part in parts]), normalized=True)
        if colors is not None:
            scan["rgb"] = colors
    return scan


def _las_points(file, left, limit):
    import laspy

    parts, intensity, classes, colors = [], [], [], []
    source = Window(file, left, 128 * 1024 if file.suffix == ".las" else 512 * 1024)
    with laspy.open(
        source, closefd=False, read_evlrs=False, laz_backend=laspy.LazBackend.Lazrs
    ) as cloud:
        header = cloud.header
        n = header.point_count
        if not n or not 12 <= header.point_format.size <= 4096:
            raise ValueError("Invalid point header")
        compressed = header.are_points_compressed
        if (
            not compressed
            and header.offset_to_point_data + n * header.point_format.size > file.size
        ):
            raise ValueError("Incomplete LAS file")
        has_rgb = {"red", "green", "blue"} <= set(header.point_format.dimension_names)
        windows = max(1, min(48, limit, source.requests // (5 if compressed else 2)))
        width = max(1, min(limit // windows, 60000 // header.point_format.size))
        # Small tiles are often sorted spatially. Spread samples across the decoded tile.
        tile = (
            n <= 250000
            and n * header.point_format.size <= 12 * MIB
            and file.size <= min(2 * MIB, source.allowance)
            and file.size <= (source.requests + len(source.cache)) * source.block
        )
        ranges = [(0, n)] if tile else _windows(n, width, windows)
        for start, length in ranges:
            try:
                cloud.seek(start)
                points = cloud.read_points(length)
            except (OSError, ValueError, laspy.errors.LaspyException):
                if source.exhausted:
                    break
                raise
            if len(points) != length:
                if source.exhausted:
                    break
                raise ValueError("Incomplete scan")
            if length > limit:
                points = points[np.linspace(0, length - 1, limit, dtype=int)]
            parts.append(np.column_stack((points.x, points.y, points.z)))
            intensity.append(np.asarray(points.intensity).copy())
            classes.append(np.asarray(points.classification).copy())
            if has_rgb:
                colors.append(np.column_stack((points.red, points.green, points.blue)))
    if not parts:
        return {"xyz": np.empty((0, 3))}, n, False
    scan = {
        "xyz": np.concatenate(parts),
        "intensity": np.concatenate(intensity),
        "classification": np.concatenate(classes),
    }
    if colors:
        rgb = _rgb(np.concatenate(colors))
        if rgb is not None:
            scan["rgb"] = rgb
    return scan, n, tile


def _point_preview(scans, files, vertical):
    # Allocate a share to every scan and redistribute unused slots from smaller ones.
    lengths = [len(scan["xyz"]) for scan in scans]
    counts = [0] * len(scans)
    remaining = 20000
    for i, index in enumerate(sorted(range(len(scans)), key=lengths.__getitem__)):
        counts[index] = min(lengths[index], remaining // (len(scans) - i))
        remaining -= counts[index]

    channels = {key: [] for scan in scans for key in scan}
    for scan, file, count in zip(scans, files, counts):
        file.update(start=len(channels["xyz"]), count=count)
        indices = np.linspace(0, len(scan["xyz"]) - 1, count, dtype=int)
        for name, values in channels.items():
            values.extend(
                scan[name][indices].tolist() if name in scan else [None] * count
            )
    return {"files": files, "vertical": vertical, **channels}


def _cloud(reader):
    scans, files = [], []
    whole_tiles = True
    remaining = min(250000, reader.rows)
    for i, file in enumerate(reader.files):
        left = len(reader.files) - i
        limit = remaining // left
        if not limit:
            raise ScanLimit("The media exceeds the read budget.")
        info = _file(file)
        if file.suffix == ".xyz":
            scan = _text_points(file, left, limit)
            whole_tiles = False
        else:
            scan, info["points"], tile = _las_points(file, left, limit)
            whole_tiles &= tile
        info["sampled"] = len(scan["xyz"])
        remaining -= info["sampled"]
        scans.append(scan)
        files.append(info)
    xyz = np.concatenate([scan["xyz"] for scan in scans])
    if not len(xyz):
        raise ScanLimit("The media exceeds the read budget.")
    facts = {"scans": len(files)}
    if all("points" in info for info in files):
        facts["points_in_headers"] = sum(info["points"] for info in files)
    facts["points_sampled"] = len(xyz)
    columns = {axis: _stats(col, "coordinate") for axis, col in zip("XYZ", xyz.T)}
    las = [scan for scan in scans if "intensity" in scan]
    if las:
        intensity = np.concatenate([scan["intensity"] for scan in las])
        columns["Intensity"] = _stats(intensity, "Return intensity")
        classes = np.concatenate([scan["classification"] for scan in las])
        codes, counts = np.unique(classes, return_counts=True)
        columns["Classification"] = {
            "type": "LAS class",
            "count": len(classes),
            "top": [
                {"value": int(code), "count": int(count)}
                for code, count in sorted(zip(codes, counts), key=lambda p: -int(p[1]))
            ],
        }
    preview = None
    if reader.previews:
        preview = _point_preview(scans, files, "Z" if las else "Y")
    return _record(
        "points",
        len(xyz),
        facts,
        columns,
        "points across tiles" if whole_tiles else "spaced point windows",
        preview,
    )


def profile(reader):
    """Measure audio, video or point clouds through a bounded range reader.

    The reader supplies seekable files, remaining bytes, request and row
    budgets, and flags for partial input and media previews.
    """
    suffix = reader.files[0].suffix
    if suffix in {".wav", ".flac"}:
        return _audio(reader)
    if suffix in {".mp4", ".m4v", ".mov"}:
        return _video(reader)
    return _cloud(reader)
