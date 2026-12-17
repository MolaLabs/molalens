import { useEffect, useMemo, useRef, useState } from 'react';

import { dict, format, list, word, type RecordValue } from './profile';

function PointCloud({ xyz }: { xyz: unknown }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const drag = useRef<number[]>([]);
  const [turn, rotate] = useState([-0.56, 0.18]);
  const [zoom, scale] = useState(1);
  const [clip, slice] = useState(100);
  const [axis, color] = useState(1);
  const points = useMemo(() => {
    const values = list(xyz)
      .slice(0, 20000)
      .map((p) => list(p).slice(0, 3).map(Number))
      .filter((p) => p.length === 3 && p.every(Number.isFinite));
    const range = [0, 1, 2].map((i) => {
      const col = values.map((p) => p[i]);
      return [Math.min(...col), Math.max(...col)];
    });
    const span = Math.max(...range.map(([a, b]) => b - a)) || 1;
    return values.map((p) =>
      p.map((v, i) => (v - (range[i][0] + range[i][1]) / 2) / span),
    );
  }, [xyz]);
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, 1200, 620);
    const [a, b] = turn;
    const palette = Array.from(
      { length: 64 },
      (_, i) =>
        'rgb(' +
        Math.round(77 + i * 1.35) +
        ',' +
        Math.round(126 + i * 1.75) +
        ',' +
        Math.round(255 - i * 1.1) +
        ')',
    );
    for (const p of points) {
      if (p[axis] + 0.5 > clip / 100) continue;
      const [x, y, z] = p;
      const u = x * Math.cos(a) - z * Math.sin(a),
        v = (z * Math.cos(a) + x * Math.sin(a)) * Math.sin(b) - y * Math.cos(b);
      ctx.fillStyle =
        palette[Math.min(63, Math.max(0, Math.floor((p[axis] + 0.5) * 64)))];
      ctx.fillRect(600 + u * zoom * 535, 310 + v * zoom * 535, 3.3, 3.3);
    }
  }, [points, turn, zoom, axis, clip]);
  return (
    <>
      <div className="mp-media-tools">
        <label>
          Color
          <select value={axis} onChange={(e) => color(Number(e.target.value))}>
            {['X', 'Y', 'Z'].map((a, i) => (
              <option key={a} value={i}>
                {a}
              </option>
            ))}
          </select>
        </label>
        <label>
          Clip
          <input
            type="range"
            min="1"
            max="100"
            value={clip}
            onChange={(e) => slice(+e.target.value)}
          />
          {clip}%
        </label>
        <label>
          Zoom
          <input
            type="range"
            min=".25"
            max="4"
            step=".05"
            value={zoom}
            onChange={(e) => scale(+e.target.value)}
          />
        </label>
        <button
          type="button"
          onClick={() => {
            rotate([-0.56, 0.18]);
            scale(1);
            slice(100);
            color(1);
          }}
        >
          Reset view
        </button>
      </div>
      <canvas
        aria-label="Point cloud. Drag or use arrow keys to rotate"
        ref={ref}
        width={1200}
        height={620}
        tabIndex={0}
        onPointerDown={(e) => {
          drag.current = [e.clientX, e.clientY, ...turn];
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (e.currentTarget.hasPointerCapture(e.pointerId)) {
            const [x, y, a, b] = drag.current;
            rotate([a + (e.clientX - x) / 120, b + (e.clientY - y) / 120]);
          }
        }}
        onKeyDown={(e) => {
          if (e.key.startsWith('Arrow')) {
            e.preventDefault();
            rotate([
              turn[0] +
                (e.key === 'ArrowRight'
                  ? 0.12
                  : e.key === 'ArrowLeft'
                    ? -0.12
                    : 0),
              turn[1] +
                (e.key === 'ArrowUp'
                  ? 0.12
                  : e.key === 'ArrowDown'
                    ? -0.12
                    : 0),
            ]);
          }
        }}
      />
    </>
  );
}

function Recording({ media }: { media: RecordValue }) {
  const ref = useRef<HTMLAudioElement>(null);
  const [t, set] = useState(0);
  const src = word(media.audio);
  if (!src.startsWith('data:audio/wav;base64,')) return null;
  const peaks = list(media.waveform).slice(0, 720);
  return (
    <>
      <button
        type="button"
        className="mp-wave"
        aria-label="Seek in waveform"
        onClick={(e) => {
          const audio = ref.current,
            r = e.currentTarget.getBoundingClientRect();
          if (audio && Number.isFinite(audio.duration))
            audio.currentTime =
              audio.duration * (e.detail ? (e.clientX - r.left) / r.width : 0);
        }}
      >
        {peaks.map((v, i) => (
          <i
            key={i}
            style={{
              height: Math.min(100, Math.max(1, Number(v) * 100)) + '%',
              background: i / peaks.length < t ? '#7ce0cd' : '#749cfa',
            }}
          />
        ))}
      </button>
      <audio
        ref={ref}
        controls
        preload="metadata"
        src={src}
        onTimeUpdate={(e) =>
          set(e.currentTarget.currentTime / e.currentTarget.duration)
        }
      />
    </>
  );
}

function Frames({ media }: { media: RecordValue }) {
  const [index, show] = useState(0);
  const [playing, play] = useState(false);
  const frames = list(media.frames)
    .slice(0, 48)
    .map(word)
    .filter((f) => f.startsWith('data:image/jpeg;base64,'));
  const rate = Math.min(60, Math.max(0.1, Number(media.rate) || 1));
  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      if (index >= frames.length - 1) play(false);
      else show(index + 1);
    }, 1000 / rate);
    return () => clearTimeout(id);
  }, [index, playing, rate, frames.length]);
  if (!frames.length) return null;
  return (
    <>
      <img src={frames[index]} alt={'Sample ' + (index + 1)} />
      <div className="mp-media-tools">
        <button
          type="button"
          onClick={() => {
            if (index === frames.length - 1) show(0);
            play(!playing);
          }}
        >
          {playing ? 'Pause' : 'Play'}
        </button>
        <input
          aria-label="Frame sample"
          type="range"
          min="0"
          max={frames.length - 1}
          value={index}
          onChange={(e) => show(+e.target.value)}
        />
        <span>
          {format(index + 1)} / {frames.length} samples · ≈{' '}
          {(index / rate).toFixed(2)} s
        </span>
      </div>
    </>
  );
}

export function MediaPreview({ data }: { data: RecordValue }) {
  const media = dict(data.media);
  if (!data.media) return null;
  return (
    <div className="mp-media">
      {data.kind === 'points' ? (
        <PointCloud xyz={media.xyz} />
      ) : data.kind === 'audio' ? (
        <Recording media={media} />
      ) : (
        <Frames media={media} />
      )}
    </div>
  );
}
