/**
 * Lightweight real-time client-side pitch & loudness tracker for Live Mic tuner.
 * Uses normalized autocorrelation with parabolic interpolation (~65 Hz - 1600 Hz).
 */

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

export interface LivePitchReading {
  rmsDb: number;
  freqHz: number | null;
  midi: number | null;
  noteName: string | null;
  cents: number;
}

export function midiToNoteName(midi: number): string {
  const m = Math.round(midi);
  const name = NOTE_NAMES[((m % 12) + 12) % 12];
  const oct = Math.floor(m / 12) - 1;
  return `${name}${oct}`;
}

export function detectLivePitch(buf: Float32Array, sampleRate: number): LivePitchReading {
  const n = buf.length;
  let sumSq = 0;
  for (let i = 0; i < n; i++) sumSq += buf[i] * buf[i];
  const rms = Math.sqrt(sumSq / n);
  const rmsDb = Math.max(-72, 20 * Math.log10(Math.max(rms, 1e-5)));

  if (rms < 0.008) {
    return { rmsDb, freqHz: null, midi: null, noteName: null, cents: 0 };
  }

  // Normalized autocorrelation across vocal/instrument lag range (65 Hz .. 1600 Hz)
  const minLag = Math.max(8, Math.floor(sampleRate / 1600));
  const maxLag = Math.min(Math.floor(n / 2), Math.floor(sampleRate / 65));

  let bestLag = -1;
  let bestCorr = 0;
  const corrs = new Float32Array(maxLag + 2);

  for (let lag = minLag; lag <= maxLag; lag++) {
    let dot = 0;
    let normA = 0;
    let normB = 0;
    const limit = n - lag;
    for (let i = 0; i < limit; i++) {
      const a = buf[i];
      const b = buf[i + lag];
      dot += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    const r = denom > 1e-9 ? dot / denom : 0;
    corrs[lag] = r;
  }

  // Pick first strong peak above 0.72 (avoids octave-down lag locking)
  for (let lag = minLag + 1; lag < maxLag; lag++) {
    const r = corrs[lag];
    if (r > 0.65 && r >= corrs[lag - 1] && r >= corrs[lag + 1]) {
      bestLag = lag;
      bestCorr = r;
      break;
    }
    if (r > bestCorr) {
      bestCorr = r;
      bestLag = lag;
    }
  }

  if (bestLag < 0 || bestCorr < 0.62) {
    return { rmsDb, freqHz: null, midi: null, noteName: null, cents: 0 };
  }

  // Parabolic peak refinement
  const y1 = corrs[bestLag - 1] ?? bestCorr;
  const y2 = corrs[bestLag];
  const y3 = corrs[bestLag + 1] ?? bestCorr;
  const denom = y1 - 2 * y2 + y3;
  const delta = Math.abs(denom) > 1e-6 ? 0.5 * (y1 - y3) / denom : 0;
  const refinedLag = bestLag + Math.max(-0.5, Math.min(0.5, delta));
  const freqHz = sampleRate / refinedLag;

  const midiFloat = 69 + 12 * Math.log2(freqHz / 440);
  const midiInt = Math.round(midiFloat);
  const cents = Math.round((midiFloat - midiInt) * 100);

  return {
    rmsDb,
    freqHz: Math.round(freqHz * 10) / 10,
    midi: midiFloat,
    noteName: midiToNoteName(midiInt),
    cents,
  };
}
