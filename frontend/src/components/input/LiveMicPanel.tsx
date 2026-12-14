import React, { useEffect, useRef, useState } from 'react';
import { Circle, Mic, MicOff, Square, Volume2 } from 'lucide-react';
import { useI18n } from '../../i18n/I18nContext';
import { detectLivePitch, type LivePitchReading } from '../../lib/livePitch';
import { concatFloat32, encodeWavMono } from '../../lib/wavEncoder';

interface Props {
  maxSeconds?: number;
  onRecorded: (wavBlob: Blob, filename: string) => void;
}

export const LiveMicPanel: React.FC<Props> = ({ maxSeconds = 10, onRecorded }) => {
  const { t } = useI18n();
  const [live, setLive] = useState(false);
  const [recording, setRecording] = useState(false);
  const [monitor, setMonitor] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const [readyMsg, setReadyMsg] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [reading, setReading] = useState<LivePitchReading>({
    rmsDb: -72,
    freqHz: null,
    midi: null,
    noteName: null,
    cents: 0,
  });

  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const monitorGainRef = useRef<GainNode | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const recChunksRef = useRef<Float32Array[]>([]);
  const isRecRef = useRef(false);
  const recStartRef = useRef(0);

  const stopLive = () => {
    isRecRef.current = false;
    setRecording(false);
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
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
    setLive(false);
  };

  useEffect(() => {
    return () => stopLive();
  }, []);

  useEffect(() => {
    if (monitorGainRef.current) {
      monitorGainRef.current.gain.value = monitor ? 0.65 : 0.0;
    }
  }, [monitor]);

  const finishRecording = () => {
    if (!isRecRef.current) return;
    isRecRef.current = false;
    setRecording(false);
    const sr = ctxRef.current?.sampleRate || 44100;
    const pcm = concatFloat32(recChunksRef.current);
    recChunksRef.current = [];
    if (pcm.length > sr * 0.2) {
      const wav = encodeWavMono(pcm, sr);
      const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, '');
      onRecorded(wav, `live_mic_${stamp}.wav`);
      setReadyMsg(true);
    }
  };

  const startLive = async () => {
    setErr(null);
    setReadyMsg(false);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      streamRef.current = stream;

      const ctx = new AudioContext();
      ctxRef.current = ctx;
      const src = ctx.createMediaStreamSource(stream);

      const analyser = ctx.createAnalyser();
      analyser.fftSize = 2048;
      analyserRef.current = analyser;
      src.connect(analyser);

      // Optional live monitor (off by default to prevent speaker feedback)
      const monGain = ctx.createGain();
      monGain.gain.value = monitor ? 0.65 : 0.0;
      monitorGainRef.current = monGain;
      src.connect(monGain);
      monGain.connect(ctx.destination);

      // PCM capture node for recording clean WAV
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      procRef.current = proc;
      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;
      src.connect(proc);
      proc.connect(silentGain);
      silentGain.connect(ctx.destination);

      proc.onaudioprocess = (ev) => {
        if (!isRecRef.current) return;
        const input = ev.inputBuffer.getChannelData(0);
        recChunksRef.current.push(new Float32Array(input));
        const elapsed = (performance.now() - recStartRef.current) / 1000;
        setRecSec(Math.min(maxSeconds, elapsed));
        if (elapsed >= maxSeconds) {
          finishRecording();
        }
      };

      setLive(true);

      const timeBuf = new Float32Array(analyser.fftSize);
      const loop = () => {
        if (!analyserRef.current || !ctxRef.current) return;
        analyserRef.current.getFloatTimeDomainData(timeBuf);
        const r = detectLivePitch(timeBuf, ctxRef.current.sampleRate);
        setReading(r);
        rafRef.current = requestAnimationFrame(loop);
      };
      rafRef.current = requestAnimationFrame(loop);
    } catch {
      setErr(t.analyze.micDenied);
    }
  };

  const startRecording = async () => {
    setReadyMsg(false);
    if (!live) {
      await startLive();
    }
    if (!ctxRef.current) return;
    recChunksRef.current = [];
    recStartRef.current = performance.now();
    setRecSec(0);
    isRecRef.current = true;
    setRecording(true);
  };

  const levelPct = Math.max(0, Math.min(100, ((reading.rmsDb + 60) / 54) * 100));
  const centsOffsetPct = Math.max(0, Math.min(100, 50 + reading.cents));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {err && <div className="banner-err">{err}</div>}

      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
        {!live ? (
          <button type="button" className="btn btn-soft" onClick={startLive}>
            <Mic size={16} />
            <span>{t.analyze.micStartLive}</span>
          </button>
        ) : (
          <button type="button" className="btn" onClick={stopLive}>
            <MicOff size={16} />
            <span>{t.analyze.micStopLive}</span>
          </button>
        )}

        {!recording ? (
          <button type="button" className="btn btn-primary" onClick={startRecording}>
            <Circle size={13} fill="currentColor" />
            <span>{t.analyze.micRecord}</span>
          </button>
        ) : (
          <button
            type="button"
            className="btn"
            onClick={finishRecording}
            style={{ background: '#9c2b23', borderColor: '#9c2b23', color: '#fff' }}
          >
            <Square size={13} fill="currentColor" />
            <span>
              {t.analyze.micStopRecord} ({recSec.toFixed(1)}s / {maxSeconds}s)
            </span>
          </button>
        )}

        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            fontSize: 13.5,
            color: 'var(--ink-secondary)',
            cursor: 'pointer',
            marginLeft: 'auto',
          }}
        >
          <input type="checkbox" checked={monitor} onChange={(e) => setMonitor(e.target.checked)} />
          <Volume2 size={15} color="var(--gold-700)" />
          <span>{t.analyze.micMonitor}</span>
        </label>
      </div>

      {/* Live Pitch Tuner & Loudness Meter */}
      <div
        className="card-warm"
        style={{
          padding: '16px 20px',
          display: 'grid',
          gridTemplateColumns: 'minmax(150px, 220px) 1fr',
          gap: 20,
          alignItems: 'center',
        }}
      >
        <div style={{ textAlign: 'center', borderRight: '1px solid var(--border)', paddingRight: 16 }}>
          <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginBottom: 4 }}>{t.analyze.micLiveNote}</div>
          <div
            style={{
              fontFamily: 'var(--font-display)',
              fontSize: 40,
              fontWeight: 700,
              lineHeight: 1.05,
              color: reading.noteName ? 'var(--gold-700)' : 'var(--ink-muted)',
            }}
          >
            {reading.noteName ?? '—'}
          </div>
          <div style={{ fontSize: 13, color: 'var(--ink-secondary)', marginTop: 4, fontFamily: 'var(--font-mono)' }}>
            {reading.freqHz ? `${reading.freqHz.toFixed(1)} Hz (${reading.cents >= 0 ? '+' : ''}${reading.cents}c)` : '0.0 Hz'}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {/* Cents tuning bar */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--ink-muted)', marginBottom: 4 }}>
              <span>-50c</span>
              <span>0c</span>
              <span>+50c</span>
            </div>
            <div style={{ position: 'relative', height: 10, borderRadius: 99, background: '#fff', border: '1px solid var(--border)' }}>
              <div style={{ position: 'absolute', left: '50%', top: 0, bottom: 0, width: 2, background: 'var(--border-strong)' }} />
              {reading.noteName && (
                <div
                  style={{
                    position: 'absolute',
                    left: `calc(${centsOffsetPct}% - 6px)`,
                    top: -2,
                    width: 12,
                    height: 12,
                    borderRadius: '50%',
                    background: Math.abs(reading.cents) <= 12 ? '#1e6b40' : 'var(--gold-600)',
                    transition: 'left 0.06s linear',
                  }}
                />
              )}
            </div>
          </div>

          {/* Input loudness bar */}
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--ink-secondary)', marginBottom: 4 }}>
              <span>{t.analyze.micLevel}</span>
              <span style={{ fontFamily: 'var(--font-mono)' }}>{reading.rmsDb.toFixed(0)} dB</span>
            </div>
            <div style={{ height: 8, borderRadius: 99, background: '#fff', border: '1px solid var(--border)', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${levelPct}%`,
                  height: '100%',
                  background: 'linear-gradient(90deg, var(--gold-400), var(--chart-loud))',
                  transition: 'width 0.06s linear',
                }}
              />
            </div>
          </div>

          {live && !reading.noteName && (
            <div className="muted" style={{ fontSize: 12.5 }}>
              {t.analyze.micSilence}
            </div>
          )}
        </div>
      </div>

      {readyMsg && (
        <div
          style={{
            background: 'var(--ok-bg)',
            color: 'var(--ok-ink)',
            border: '1px solid #b9dfc8',
            borderRadius: 9,
            padding: '10px 14px',
            fontSize: 13.5,
          }}
        >
          {t.analyze.micRecordedReady}
        </div>
      )}
    </div>
  );
};
