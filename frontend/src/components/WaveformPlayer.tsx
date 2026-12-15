import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
import { Clock, Pause, Play, Scissors } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

export interface WaveformPlayerHandle {
  seekAndPlay: (timeS: number) => void;
}

interface Props {
  audioUrl: string | null;
  maxSeconds?: number;
  trimTriggerSeconds?: number;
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
  if (s >= 60) {
    return `${String(mins).padStart(2, '0')}:${String(Math.floor(rem)).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${rem < 10 ? '0' : ''}${rem.toFixed(1)}`;
}

function fmtSpan(sec: number, isVi: boolean): string {
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec - m * 60);
  return isVi ? (s > 0 ? `${m}p ${s}s` : `${m} phút`) : s > 0 ? `${m}m ${s}s` : `${m} min`;
}

export const WaveformPlayer = forwardRef<WaveformPlayerHandle, Props>(function WaveformPlayer(
  {
    audioUrl,
    maxSeconds = 600,
    trimTriggerSeconds = 10,
    startS,
    endS,
    onReadyDuration,
    onRangeChange,
    onDecodeError,
  },
  ref
) {
  const { lang, t } = useI18n();
  const wrapperRef = useRef<HTMLDivElement | null>(null);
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
      // CRITICAL: WaveSurfer v7 defaults to sampleRate: 8000 (4 kHz Nyquist!),
      // which wipes out upper instrument harmonics if ws.getDecodedData() is reused.
      sampleRate: 22050,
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
      // Prioritize selecting the FULL clip up to maxSeconds (10 min); user may trim narrower afterwards
      const initEnd = Math.round(Math.min(dur, maxSeconds) * 10) / 10;
      onReadyRef.current(dur, ws.getDecodedData());
      onRangeRef.current(0, initEnd);
      regions.clearRegions();
      if (dur > trimTriggerSeconds + 0.05) {
        const reg = regions.addRegion({
          start: 0,
          end: initEnd,
          color: 'rgba(201, 151, 26, 0.24)',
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
  }, [audioUrl, maxSeconds, trimTriggerSeconds]);

  useImperativeHandle(
    ref,
    () => ({
      seekAndPlay: (timeS: number) => {
        const ws = wsRef.current;
        if (!ws) return;
        const dur = ws.getDuration() || duration;
        if (dur <= 0) return;

        const target = Math.max(0, Math.min(Math.max(0, dur - 0.25), timeS));
        // Update rangeRef synchronously BEFORE play() so timeupdate never auto-pauses on a stale endS
        const { startS: curS, endS: curE } = rangeRef.current;
        if (curE > curS && (target < curS || target >= curE - 0.15)) {
          let nextStart = Math.min(curS, target);
          let nextEnd = Math.min(dur, Math.max(curE, target + 8));
          if (nextEnd - nextStart > maxSeconds) {
            nextStart = target;
            nextEnd = Math.min(dur, target + Math.min(30, maxSeconds));
          }
          const rs = Math.round(nextStart * 10) / 10;
          const re = Math.round(nextEnd * 10) / 10;
          rangeRef.current = { startS: rs, endS: re };
          onRangeRef.current(rs, re);
          regionRef.current?.setOptions({ start: rs, end: re });
        }

        // Scroll first, then seek & play SYNCHRONOUSLY inside the user click gesture (avoids autoplay block)
        wrapperRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
        ws.setTime(target);
        setCurrentAbs(target);
        ws.play(target).catch(() => {
          // Fallback: call underlying HTMLMediaElement directly
          try {
            const media = ws.getMediaElement();
            media.currentTime = target;
            void media.play();
          } catch {
            // ignore
          }
        });
      },
    }),
    [duration, maxSeconds]
  );

  const showTrimmer = duration > trimTriggerSeconds + 0.05;
  const maxSelectableLen = Math.min(duration || maxSeconds, maxSeconds);
  const clipLen = Math.max(0.5, Math.min(maxSelectableLen, endS - startS));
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

  // Adaptive quick duration presets strictly shorter than maxSelectableLen + Full option
  const fixedPresets: Array<{ sec: number; label: string }> = [
    { sec: 10, label: '10s' },
    { sec: 30, label: '30s' },
    { sec: 60, label: lang === 'vi' ? '1 phút' : '1 min' },
    { sec: 180, label: lang === 'vi' ? '3 phút' : '3 min' },
  ].filter((p) => p.sec < maxSelectableLen - 1);

  const isFullSelected = Math.abs(clipLen - maxSelectableLen) < 0.4;
  // Rough processing time estimate on MPS (~0.025s/sec for >60s, ~0.045s/sec for <=60s)
  const estSeconds = clipLen > 60 ? Math.max(2, Math.round(clipLen * 0.026)) : Math.max(1, Math.round(clipLen * 0.045));

  return (
    <div ref={wrapperRef} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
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

      {/* Show flexible trim bar whenever audio exceeds 10s (defaults to full clip <= 10 min) */}
      {showTrimmer && (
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
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Scissors size={16} color="var(--gold-700)" />
              <strong style={{ fontSize: 14, color: 'var(--gold-700)' }}>{t.studio.trimTitle}</strong>
            </div>
            {clipLen > 30 && (
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                  fontSize: 12,
                  color: 'var(--ink-muted)',
                }}
              >
                <Clock size={13} />
                {t.studio.longEstHint.replace('{sec}', String(estSeconds))}
              </span>
            )}
          </div>

          <div className="secondary" style={{ fontSize: 13 }}>
            {t.studio.trimDesc}
          </div>

          {maxStart > 0.1 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, color: 'var(--ink-secondary)' }}>
                <span>
                  {t.studio.trimStart}: <strong>{fmtTime(startS)}</strong>
                </span>
                <span>
                  {t.studio.trimSelected}:{' '}
                  <strong style={{ color: 'var(--gold-700)' }}>
                    {fmtTime(startS)} – {fmtTime(endS)} ({fmtSpan(clipLen, lang === 'vi')})
                  </strong>
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={maxStart}
                step={0.5}
                value={Math.min(startS, maxStart)}
                onChange={(e) => applyRange(Number(e.target.value), clipLen)}
                style={{ width: '100%', accentColor: 'var(--gold-600)', cursor: 'pointer' }}
              />
            </div>
          )}

          {maxStart <= 0.1 && (
            <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)' }}>
              {t.studio.trimSelected}:{' '}
              <strong style={{ color: 'var(--gold-700)' }}>
                {fmtTime(startS)} – {fmtTime(endS)} ({fmtSpan(clipLen, lang === 'vi')})
              </strong>
            </div>
          )}

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
              <span className="muted" style={{ fontSize: 12.5 }}>
                {t.studio.trimLength}:
              </span>
              {fixedPresets.map((preset) => {
                const active = !isFullSelected && Math.abs(clipLen - preset.sec) < 0.8;
                return (
                  <button
                    key={preset.sec}
                    type="button"
                    className={active ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
                    onClick={() => applyRange(startS, preset.sec)}
                    style={{ padding: '4px 10px', fontSize: 12.5 }}
                  >
                    {preset.label}
                  </button>
                );
              })}
              <button
                type="button"
                className={isFullSelected ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
                onClick={() => applyRange(0, maxSelectableLen)}
                style={{ padding: '4px 10px', fontSize: 12.5 }}
              >
                {duration > maxSeconds + 0.5 ? t.studio.trimMax10m : t.studio.trimFull}
              </button>
            </div>

            <button type="button" className="btn btn-soft btn-sm" onClick={togglePlay}>
              {playing ? <Pause size={14} /> : <Play size={14} fill="currentColor" />}
              <span>{playing ? t.studio.pauseAudio : t.studio.playClip}</span>
            </button>
          </div>
        </div>
      )}

      {/* Compact playback bar for short clips (<= 10s) */}
      {!showTrimmer && (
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
});
