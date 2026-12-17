"""Profile the held-out model inputs as datasets."""

import base64
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from media_profile import points, sound, video
from seed import MOLA, add


def examples():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        xyz = folder / "chair.xyz"
        wav = folder / "notes.wav"
        mp4 = folder / "meteor.mp4"
        np.savetxt(xyz, np.load(MOLA / "target/points.npz")["points"])
        add(
            "chair",
            "Chair scan",
            "datasets",
            "Synthetic · XYZ",
            17,
            points(xyz, True),
            info="Point cloud",
        )
        x = np.load(MOLA / "target/audio.npz")["preview"]
        with wave.open(str(wav), "wb") as w:
            w.setparams((1, 2, 8000, 0, "NONE", ""))
            w.writeframes((x * 32767).astype("<i2").tobytes())
        add(
            "notes",
            "Chime sequence",
            "datasets",
            "Synthetic · WAV",
            15,
            sound(wav, True),
            info="Audio",
        )
        frames = np.load(MOLA / "target/video.npz")["preview"]
        source = b"".join(base64.b64decode(frame.split(",")[1]) for frame in frames)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "image2pipe",
                "-framerate",
                "12",
                "-i",
                "pipe:0",
                "-c:v",
                "mpeg4",
                "-q:v",
                "2",
                str(mp4),
            ],
            input=source,
            check=True,
        )
        add(
            "meteor",
            "Meteor tracks",
            "datasets",
            "Synthetic · MP4",
            16,
            video(mp4, True),
            info="Video",
        )


if __name__ == "__main__":
    examples()
