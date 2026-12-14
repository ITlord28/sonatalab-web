import React, { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
import { Pause, Play } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

interface Props {
  audioUrl: string | null;
  maxSeconds?: number;
  startS: number;
  endS: number;
  onReadyDuration: (dur: number) => void;
  onRangeChange: (start: number, end: number) => void;
  onTimeUpdate: (relativeSec: number) => void;
  seekTrigger?: { sec: number; seq: number } | null;
}

export const WaveformPlayer: React.FC<Props> = ({
  audioUrl,
  maxSeconds = 10,
  startS,
  endS,
  onReadyDuration,
  onRangeChange,
  onTimeUpdate,
  seekTrigger,
}) => {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionRef = useRef<ReturnType<RegionsPlugin['addRegion']> | null>(null);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [currentAbs, setCurrentAbs] = useState(0);

  const rangeRef = useRef({ startS, endS });
  rangeRef.current = { startS, endS };
  const onReadyRef = useRef(onReadyDuration);
  onReadyRef.current = onReadyDuration;
  const onRangeRef = useRef(onRangeChange);
  onRangeRef.current = onRangeChange;
  const onTimeRef = useRef(onTimeUpdate);
  onTimeRef.current = onTimeUpdate;

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !audioUrl) return;

    const regions = RegionsPlugin.create();
    const ws = WaveSurfer.create({
      container,
      height: 82,
      waveColor: '#dfc67f',
      progressColor: '#b58208',
      cursorColor: '#2d6f73',
      cursorWidth: 2,
      barWidth: 2,
      barGap: 1.5,
      barRadius: 2,
      normalize: true,
      plugins: [regions],
    });
    wsRef.current = ws;

    ws.load(audioUrl);

    ws.on('ready', (dur) => {
      setDuration(dur);
      const initEnd = Math.min(dur, maxSeconds);
      onReadyRef.current(dur);
      onRangeRef.current(0, initEnd);
      regions.clearRegions();
      if (dur > maxSeconds + 0.05) {
        const reg = regions.addRegion({
          start: 0,
          end: initEnd,
          color: 'rgba(201, 151, 26, 0.22)',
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
          if (e - s < 0.3) {
            e = Math.min(dur, s + 0.5);
            reg.setOptions({ start: s, end: e });
          }
          onRangeRef.current(Math.round(s * 100) / 100, Math.round(e * 100) / 100);
        });
      }
    });

    ws.on('play', () => setPlaying(true));
    ws.on('pause', () => setPlaying(false));
    ws.on('finish', () => setPlaying(false));
    ws.on('timeupdate', (cur) => {
      setCurrentAbs(cur);
      const { startS: s, endS: e } = rangeRef.current;
      if (ws.isPlaying() && e > s && cur > e + 0.03) {
        ws.pause();
        ws.setTime(s);
        onTimeRef.current(0);
        return;
      }
      onTimeRef.current(Math.max(0, cur - s));
    });

    return () => {
      ws.destroy();
      wsRef.current = null;
      regionRef.current = null;
      setPlaying(false);
    };
  }, [audioUrl, maxSeconds]);

  // External seek from clicking charts (relative to selected segment start)
  useEffect(() => {
    if (!seekTrigger || !wsRef.current || duration <= 0) return;
    const abs = Math.max(0, Math.min(duration, rangeRef.current.startS + seekTrigger.sec));
    wsRef.current.setTime(abs);
  }, [seekTrigger, duration]);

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

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {duration > maxSeconds + 0.05 && <div className="banner-warn">{t.analyze.trimNotice}</div>}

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

      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 10,
        }}
      >
        <button type="button" className="btn btn-sm" onClick={togglePlay}>
          {playing ? <Pause size={14} /> : <Play size={14} fill="currentColor" />}
          <span>{playing ? t.analyze.pauseAudio : t.analyze.playAudio}</span>
        </button>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12, fontSize: 13.5, color: 'var(--ink-secondary)' }}>
          <span>
            {t.analyze.segmentRange}:{' '}
            <strong>
              {startS.toFixed(1)}s – {endS.toFixed(1)}s ({Math.max(0, endS - startS).toFixed(1)}s)
            </strong>
          </span>
          <span className="muted" style={{ fontFamily: 'var(--font-mono)', fontSize: 12.5 }}>
            {currentAbs.toFixed(1)}s / {duration.toFixed(1)}s
          </span>
        </div>
      </div>
    </div>
  );
};
