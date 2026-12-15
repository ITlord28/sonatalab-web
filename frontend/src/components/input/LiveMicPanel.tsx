import React, { useEffect, useRef, useState } from 'react';
import { Mic, Square, Volume2 } from 'lucide-react';
import { useI18n } from '../../i18n/I18nContext';
import { concatFloat32, encodeWavMono } from '../../lib/wavEncoder';

interface Props {
  maxSeconds?: number;
  onRecorded: (wavBlob: Blob, filename: string) => void;
}

function fmtClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

export const LiveMicPanel: React.FC<Props> = ({ maxSeconds = 600, onRecorded }) => {
  const { t } = useI18n();
  const [recording, setRecording] = useState(false);
  const [monitor, setMonitor] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [level, setLevel] = useState(0);
  const [ready, setReady] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const monGainRef = useRef<GainNode | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const activeRef = useRef(false);
  const startWallRef = useRef(0);

  const cleanup = () => {
    activeRef.current = false;
    setRecording(false);
    setLevel(0);
    if (procRef.current) {
      procRef.current.disconnect();
      procRef.current = null;
    }
    if (ctxRef.current) {
      ctxRef.current.close().catch(() => {});
      ctxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
  };

  useEffect(() => () => cleanup(), []);

  useEffect(() => {
    if (monGainRef.current) {
      monGainRef.current.gain.value = monitor ? 0.6 : 0.0;
    }
  }, [monitor]);

  const stopAndSave = () => {
    if (!activeRef.current) return;
    const sr = ctxRef.current?.sampleRate || 44100;
    const pcm = concatFloat32(chunksRef.current);
    chunksRef.current = [];
    cleanup();
    if (pcm.length > sr * 0.25) {
      const wav = encodeWavMono(pcm, sr);
      const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, '');
      onRecorded(wav, `live_mic_${stamp}.wav`);
      setReady(true);
    }
  };

  const startRecording = async () => {
    setErr(null);
    setReady(false);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      streamRef.current = stream;

      let ctx: AudioContext;
      try {
        // Request 22.05 kHz directly to cut browser RAM usage by >50% during multi-minute recordings
        ctx = new AudioContext({ sampleRate: 22050 });
      } catch {
        ctx = new AudioContext();
      }
      ctxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);

      const monGain = ctx.createGain();
      monGain.gain.value = monitor ? 0.6 : 0.0;
      monGainRef.current = monGain;
      src.connect(monGain);
      monGain.connect(ctx.destination);

      const proc = ctx.createScriptProcessor(4096, 1, 1);
      procRef.current = proc;
      const mute = ctx.createGain();
      mute.gain.value = 0;
      src.connect(proc);
      proc.connect(mute);
      mute.connect(ctx.destination);

      chunksRef.current = [];
      startWallRef.current = performance.now();
      activeRef.current = true;
      setElapsed(0);
      setRecording(true);

      proc.onaudioprocess = (ev) => {
        if (!activeRef.current) return;
        const input = ev.inputBuffer.getChannelData(0);
        chunksRef.current.push(new Float32Array(input));

        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);
        const norm = Math.min(1, rms * 8);
        setLevel(norm);

        const sec = (performance.now() - startWallRef.current) / 1000;
        setElapsed(Math.min(maxSeconds, sec));
        if (sec >= maxSeconds) {
          stopAndSave();
        }
      };
    } catch {
      setErr(t.studio.micDenied);
      cleanup();
    }
  };

  const bars = [0.45, 0.85, 0.65, 1.0, 0.72, 0.9, 0.55, 0.8, 0.5];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {err && <div className="banner-err">{err}</div>}

      <div
        className="card-warm"
        style={{
          padding: '24px 20px',
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          gap: 14,
          textAlign: 'center',
        }}
      >
        {/* Clean live animated sound bars */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 5, height: 42 }}>
          {bars.map((mult, idx) => {
            const h = recording ? Math.max(8, Math.round(10 + level * mult * 32)) : 10;
            return (
              <span
                key={idx}
                style={{
                  width: 5,
                  height: h,
                  borderRadius: 99,
                  background: recording ? 'var(--gold-600)' : 'var(--border-strong)',
                  transition: 'height 0.08s ease',
                }}
              />
            );
          })}
        </div>

        {!recording ? (
          <button type="button" className="btn btn-primary" onClick={startRecording} style={{ padding: '11px 22px' }}>
            <Mic size={17} />
            <span>{t.studio.micStart}</span>
          </button>
        ) : (
          <button
            type="button"
            className="btn"
            onClick={stopAndSave}
            style={{ background: '#9c2b23', borderColor: '#9c2b23', color: '#fff', padding: '11px 22px' }}
          >
            <Square size={15} fill="currentColor" />
            <span>
              {t.studio.micStop} ({fmtClock(elapsed)} / {fmtClock(maxSeconds)})
            </span>
          </button>
        )}

        <div className="secondary" style={{ fontSize: 13.5, maxWidth: 460 }}>
          {recording ? t.studio.micLiveListening : t.studio.micIdleHint}
        </div>

        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            fontSize: 13,
            color: 'var(--ink-muted)',
            cursor: 'pointer',
          }}
        >
          <input type="checkbox" checked={monitor} onChange={(e) => setMonitor(e.target.checked)} />
          <Volume2 size={14} />
          <span>{t.studio.micMonitor}</span>
        </label>
      </div>

      {ready && (
        <div
          style={{
            background: 'var(--ok-bg)',
            color: 'var(--ok-ink)',
            border: '1px solid #b9dfc8',
            borderRadius: 10,
            padding: '10px 14px',
            fontSize: 13.5,
          }}
        >
          {t.studio.micReady}
        </div>
      )}
    </div>
  );
};
