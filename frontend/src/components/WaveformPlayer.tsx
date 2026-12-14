import React, { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
import { Pause, Play, Scissors } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

interface Props {
  audioUrl: string | null;
  maxSeconds?: number;
  startS: number;
  endS: number;
  onReadyDuration: (dur: number, decodedBuffer: AudioBuffer | null) => void;
  onRangeChange: (start: number, end: number) => void;
  onDecodeError?: () => void;
}

function fmtTime(sec: number): string {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, '0')}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`;
}

export const WaveformPlayer: React.FC<Props> = ({
  audioUrl,
  maxSeconds = 10,
  startS,
  endS,
  onReadyDuration,
  onRangeChange,
  onDecodeError,
}) => {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionRef = useRef<ReturnType<RegionsPlugin['addRegion']> | null>(null);

  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [currentAbs, setCurrentAbs] = useState(0);
  const [decodeFailed, setDecodeFailed] = useState(false);

  const rangeRef = useRef({ startS, endS });
  rangeRef.current = { startS, endS };
  const onReadyRef = useRef(onReadyDuration);
  onReadyRef.current = onReadyDuration;
  const onRangeRef = useRef(onRangeChange);
  onRangeRef.current = onRangeChange;
  const onDecodeErrRef = useRef(onDecodeError);
  onDecodeErrRef.current = onDecodeError;

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !audioUrl) return;
    setDecodeFailed(false);

    const regions = RegionsPlugin.create();
    const ws = WaveSurfer.create({
      container,
      height: 78,
      waveColor: '#e3cb85',
      progressColor: '#b58208',
      cursorColor: '#2d6f73',
      cursorWidth: 2,
      barWidth: 2.5,
      barGap: 2,
      barRadius: 3,
      normalize: true,
      plugins: [regions],
    });
    wsRef.current = ws;

    ws.load(audioUrl).catch(() => {
      setDecodeFailed(true);
      onDecodeErrRef.current?.();
    });

    ws.on('error', () => {
      setDecodeFailed(true);
      onDecodeErrRef.current?.();
    });

    ws.on('ready', (dur) => {
      setDuration(dur);
      const initEnd = Math.round(Math.min(dur, maxSeconds) * 10) / 10;
      onReadyRef.current(dur, ws.getDecodedData());
      onRangeRef.current(0, initEnd);
      regions.clearRegions();
      if (dur > maxSeconds + 0.05) {
        const reg = regions.addRegion({
          start: 0,
          end: initEnd,
          color: 'rgba(201, 151, 26, 0.26)',
          drag: true,
          resize: true,
        });
        regionRef.current = reg;
        reg.on('update-end', () => {
          let s = Math.max(0, reg.start);
          let e = Math.min(dur, reg.end);
          if (e - s > maxSeconds) {
            e = Math.min(dur, s + maxSeconds);
            reg.setOptions({ start: s, end: e });
          }
          if (e - s < 0.5) {
            e = Math.min(dur, s + 1.0);
            reg.setOptions({ start: s, end: e });
          }
          onRangeRef.current(Math.round(s * 10) / 10, Math.round(e * 10) / 10);
        });
      }
    });

    ws.on('play', () => setPlaying(true));
    ws.on('pause', () => setPlaying(false));
    ws.on('finish', () => setPlaying(false));
    ws.on('timeupdate', (cur) => {
      setCurrentAbs(cur);
      const { startS: s, endS: e } = rangeRef.current;
      if (ws.isPlaying() && e > s && cur > e + 0.04) {
        ws.pause();
        ws.setTime(s);
      }
    });

    return () => {
      ws.destroy();
      wsRef.current = null;
      regionRef.current = null;
      setPlaying(false);
    };
  }, [audioUrl, maxSeconds]);

  const needsTrim = duration > maxSeconds + 0.05;
  const clipLen = Math.max(0.5, Math.min(maxSeconds, endS - startS));
  const maxStart = Math.max(0, Math.round((duration - clipLen) * 10) / 10);

  const applyRange = (nextStart: number, nextLen: number) => {
    const clampedLen = Math.max(1, Math.min(maxSeconds, duration, nextLen));
    const clampedStart = Math.max(0, Math.min(duration - clampedLen, nextStart));
    const s = Math.round(clampedStart * 10) / 10;
    const e = Math.round(Math.min(duration, s + clampedLen) * 10) / 10;
    onRangeChange(s, e);
    if (regionRef.current) {
      regionRef.current.setOptions({ start: s, end: e });
    }
    if (wsRef.current && !wsRef.current.isPlaying()) {
      wsRef.current.setTime(s);
    }
  };

  const togglePlay = () => {
    const ws = wsRef.current;
    if (!ws) return;
    if (ws.isPlaying()) {
      ws.pause();
    } else {
      const cur = ws.getCurrentTime();
      if (cur < startS || cur >= endS - 0.05) {
        ws.setTime(startS);
      }
      ws.play();
    }
  };

  if (!audioUrl) return null;

  if (decodeFailed) {
    return (
      <div className="card-warm" style={{ padding: '12px 14px', fontSize: 13.5, color: 'var(--ink-secondary)' }}>
        {t.studio.serverExtractNotice}
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div
        style={{
          background: 'var(--bg)',
          border: '1px solid var(--border)',
          borderRadius: 12,
          padding: '10px 14px',
        }}
      >
        <div ref={containerRef} />
      </div>

      {/* Only show the 10-second trim bar when imported audio exceeds 10s */}
      {needsTrim && (
        <div
          className="card-warm"
          style={{
            padding: '14px 16px',
            display: 'flex',
            flexDirection: 'column',
            gap: 10,
            borderColor: 'var(--gold-300)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Scissors size={16} color="var(--gold-700)" />
            <strong style={{ fontSize: 14, color: 'var(--gold-700)' }}>{t.studio.trimTitle}</strong>
          </div>
          <div className="secondary" style={{ fontSize: 13 }}>
            {t.studio.trimDesc}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, color: 'var(--ink-secondary)' }}>
              <span>
                {t.studio.trimStart}: <strong>{fmtTime(startS)}</strong>
              </span>
              <span>
                {t.studio.trimSelected}:{' '}
                <strong style={{ color: 'var(--gold-700)' }}>
                  {fmtTime(startS)} – {fmtTime(endS)} ({clipLen.toFixed(1)}s)
                </strong>
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={maxStart}
              step={0.1}
              value={Math.min(startS, maxStart)}
              onChange={(e) => applyRange(Number(e.target.value), clipLen)}
              style={{ width: '100%', accentColor: 'var(--gold-600)', cursor: 'pointer' }}
            />
          </div>

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span className="muted" style={{ fontSize: 12.5 }}>
                {t.studio.trimLength}:
              </span>
              {[3, 5, 10].map((sec) => {
                const active = Math.abs(clipLen - sec) < 0.35;
                return (
                  <button
                    key={sec}
                    type="button"
                    className={active ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
                    onClick={() => applyRange(startS, sec)}
                    style={{ padding: '4px 10px', fontSize: 12.5 }}
                  >
                    {sec}s
                  </button>
                );
              })}
            </div>

            <button type="button" className="btn btn-soft btn-sm" onClick={togglePlay}>
              {playing ? <Pause size={14} /> : <Play size={14} fill="currentColor" />}
              <span>{playing ? t.studio.pauseAudio : t.studio.playClip}</span>
            </button>
          </div>
        </div>
      )}

      {/* Compact playback bar for short clips (<= 10s) */}
      {!needsTrim && (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
          <button type="button" className="btn btn-sm" onClick={togglePlay}>
            {playing ? <Pause size={14} /> : <Play size={14} fill="currentColor" />}
            <span>{playing ? t.studio.pauseAudio : t.studio.playAudio}</span>
          </button>
          <span className="muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5 }}>
            {fmtTime(currentAbs)} / {fmtTime(duration)}
          </span>
        </div>
      )}
    </div>
  );
};
