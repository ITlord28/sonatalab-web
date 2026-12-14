import React, { useEffect, useRef } from 'react';
import type { HeatmapMatrix } from '../lib/types';

// Warm ivory -> honey gold -> burnt amber -> espresso (YlOrBr-inspired light colormap)
function warmColor(v: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, v / 255));
  const stops: [number, [number, number, number]][] = [
    [0.0, [255, 253, 245]],
    [0.25, [251, 236, 184]],
    [0.52, [232, 183, 72]],
    [0.78, [186, 114, 24]],
    [1.0, [84, 42, 12]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, c0] = stops[i];
    const [p1, c1] = stops[i + 1];
    if (t >= p0 && t <= p1) {
      const f = (t - p0) / (p1 - p0);
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return [84, 42, 12];
}

function decodeB64(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

interface Props {
  matrix: HeatmapMatrix;
  height?: number;
  currentTime?: number;
  durationS?: number;
  flipY?: boolean;
  onSeek?: (sec: number) => void;
}

export const WarmCanvasHeatmap: React.FC<Props> = ({
  matrix,
  height = 200,
  currentTime = 0,
  durationS = 0,
  flipY = true,
  onSeek,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const [rows, cols] = matrix.shape;
    if (!rows || !cols) return;

    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const raw = decodeB64(matrix.values_b64);
    const img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      const dstRow = flipY ? rows - 1 - r : r;
      for (let c = 0; c < cols; c++) {
        const val = raw[r * cols + c] ?? 0;
        const [R, G, B] = warmColor(val);
        const idx = (dstRow * cols + c) * 4;
        img.data[idx] = R;
        img.data[idx + 1] = G;
        img.data[idx + 2] = B;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [matrix, flipY]);

  const totalDur = durationS || (matrix.times_s.length ? matrix.times_s[matrix.times_s.length - 1] : 1);
  const playPct = totalDur > 0 ? Math.max(0, Math.min(100, (currentTime / totalDur) * 100)) : 0;

  // Pick up to 5 clean Y-axis labels
  const labels = matrix.y_labels;
  const tickLabels: string[] = [];
  if (labels.length <= 12) {
    tickLabels.push(...(flipY ? [...labels].reverse() : labels));
  } else {
    const idxs = [labels.length - 1, Math.floor(labels.length * 0.72), Math.floor(labels.length * 0.45), Math.floor(labels.length * 0.2), 0];
    for (const i of idxs) tickLabels.push(labels[i]);
  }

  return (
    <div style={{ display: 'flex', gap: 8, alignItems: 'stretch' }}>
      <div
        style={{
          width: 58,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          fontSize: 11,
          color: 'var(--ink-muted)',
          textAlign: 'right',
          padding: '2px 0',
          flexShrink: 0,
        }}
      >
        {tickLabels.map((lbl, i) => (
          <span key={`${lbl}-${i}`}>{lbl}</span>
        ))}
      </div>

      <div style={{ flex: 1, minWidth: 0 }}>
        <div
          onClick={(e) => {
            if (!onSeek || !totalDur) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            onSeek(frac * totalDur);
          }}
          style={{
            position: 'relative',
            height,
            borderRadius: 10,
            overflow: 'hidden',
            border: '1px solid var(--border)',
            cursor: onSeek ? 'pointer' : 'default',
            background: 'var(--bg)',
          }}
        >
          <canvas
            ref={canvasRef}
            style={{ width: '100%', height: '100%', display: 'block', imageRendering: 'auto' }}
          />
          {currentTime > 0 && (
            <div
              style={{
                position: 'absolute',
                left: `${playPct}%`,
                top: 0,
                bottom: 0,
                width: 2,
                background: 'var(--chart-onset)',
                pointerEvents: 'none',
              }}
            />
          )}
        </div>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            fontSize: 11.5,
            color: 'var(--ink-muted)',
            marginTop: 4,
          }}
        >
          <span>0.0 s</span>
          <span>{(totalDur * 0.25).toFixed(1)} s</span>
          <span>{(totalDur * 0.5).toFixed(1)} s</span>
          <span>{(totalDur * 0.75).toFixed(1)} s</span>
          <span>{totalDur.toFixed(1)} s</span>
        </div>
      </div>
    </div>
  );
};
