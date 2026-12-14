import React, { useMemo, useState } from 'react';
import type * as echarts from 'echarts';
import { Download, Play, Square } from 'lucide-react';
import { useI18n } from '../../i18n/I18nContext';
import type { AnalysisResult } from '../../lib/types';
import { midiToNoteName } from '../../lib/livePitch';
import { midiPlayer } from '../../lib/midiPlayer';
import { EChartBox } from '../EChartBox';
import { StaffNotation } from '../StaffNotation';

interface Props {
  result: AnalysisResult;
  currentTime: number;
  onSeek: (sec: number) => void;
  onMidiTime: (sec: number) => void;
}

export const NotesChordsPanel: React.FC<Props> = ({ result, currentTime, onSeek, onMidiTime }) => {
  const { t } = useI18n();
  const [playingMidi, setPlayingMidi] = useState(false);

  const isPoly = result.summary.effective_mode === 'polyphonic';
  const dur = result.audio.analyzed_duration_s;

  const toggleMidi = async () => {
    if (playingMidi) {
      midiPlayer.stop();
      setPlayingMidi(false);
      onMidiTime(0);
      return;
    }
    setPlayingMidi(true);
    await midiPlayer.play(
      result,
      (sec) => onMidiTime(sec),
      () => setPlayingMidi(false)
    );
  };

  // Monophonic: Piano-roll bars + continuous f0 curve
  const monoOption: echarts.EChartsOption = useMemo(() => {
    const f0Pts = result.frames.times.map((time, i) => [time, result.frames.midi[i]]);
    const validMidis = [
      ...result.notes.map((n) => n.midi),
      ...(result.frames.midi.filter((m): m is number => m !== null) as number[]),
    ];
    const minM = validMidis.length ? Math.floor(Math.min(...validMidis)) - 2 : 55;
    const maxM = validMidis.length ? Math.ceil(Math.max(...validMidis)) + 2 : 76;

    const noteData = result.notes.map((n, idx) => [
      n.start_s,
      n.end_s,
      n.midi,
      n.name,
      n.cents,
      n.glide ? 1 : 0,
      n.vibrato ? 1 : 0,
      n.duration_s,
      idx,
    ]);

    return {
      animation: false,
      grid: { top: 24, right: 20, bottom: 38, left: 54 },
      tooltip: {
        trigger: 'item',
        backgroundColor: '#fffdf7',
        borderColor: '#d9c387',
        textStyle: { color: '#272014', fontSize: 12.5 },
        formatter: (params: unknown) => {
          const p = params as { seriesName?: string; value?: (number | string)[] };
          if (p.seriesName === 'Notes' && Array.isArray(p.value)) {
            const [st, en, , name, cents, glide, vib, d] = p.value;
            const flags = [glide ? t.analyze.glideBadge : '', vib ? t.analyze.vibratoBadge : '']
              .filter(Boolean)
              .join(' · ');
            return `<strong>${name}</strong> (${Number(cents) >= 0 ? '+' : ''}${cents}c)<br/>${Number(st).toFixed(2)}s – ${Number(en).toFixed(2)}s (${Number(d).toFixed(2)}s)${flags ? `<br/>${flags}` : ''}`;
          }
          if (Array.isArray(p.value) && typeof p.value[1] === 'number') {
            return `${Number(p.value[0]).toFixed(2)}s · ${midiToNoteName(p.value[1])} (MIDI ${p.value[1].toFixed(1)})`;
          }
          return '';
        },
      },
      xAxis: {
        type: 'value',
        min: 0,
        max: dur,
        axisLabel: { color: '#685a42', formatter: '{value}s' },
        splitLine: { lineStyle: { color: '#f2e8cc' } },
      },
      yAxis: {
        type: 'value',
        min: minM,
        max: maxM,
        interval: Math.max(1, Math.ceil((maxM - minM) / 10)),
        axisLabel: {
          color: '#5c4f3a',
          formatter: (val: number) => midiToNoteName(val),
        },
        splitLine: { lineStyle: { color: '#f2e8cc' } },
      },
      series: [
        {
          name: 'Notes',
          type: 'custom',
          renderItem: (_params, api) => {
            const start = api.coord([api.value(0), api.value(2)]);
            const end = api.coord([api.value(1), api.value(2)]);
            const sz = api.size!([0, 1]);
            const unitH = Array.isArray(sz) ? sz[1] : sz;
            const barH = Math.max(12, Math.min(26, unitH * 0.78));
            const width = Math.max(4, end[0] - start[0]);
            const name = String(api.value(3));
            const glide = Number(api.value(5)) === 1;
            const vib = Number(api.value(6)) === 1;
            const tag = `${name}${glide ? '~' : ''}${vib ? '≈' : ''}`;
            const children: NonNullable<echarts.CustomSeriesRenderItemReturn>[] = [
              {
                type: 'rect',
                shape: { x: start[0], y: start[1] - barH / 2, width, height: barH, r: 4 },
                style: {
                  fill: glide ? '#f2cf70' : '#ebd07c',
                  stroke: '#a37407',
                  lineWidth: 1.2,
                },
              },
            ];
            if (width > 24) {
              children.push({
                type: 'text',
                style: {
                  text: tag,
                  x: start[0] + width / 2,
                  y: start[1],
                  fill: '#272014',
                  font: '600 11px "Be Vietnam Pro", sans-serif',
                  align: 'center',
                  verticalAlign: 'middle',
                },
              });
            }
            return {
              type: 'group',
              children,
            };
          },
          data: noteData,
          z: 2,
        },
        {
          name: 'f0',
          type: 'line',
          data: f0Pts,
          showSymbol: false,
          connectNulls: false,
          lineStyle: { color: '#8f6505', width: 2.2 },
          markLine:
            currentTime > 0
              ? {
                  symbol: 'none',
                  silent: true,
                  animation: false,
                  lineStyle: { color: '#2d6f73', width: 2, type: 'solid' },
                  data: [{ xAxis: currentTime }],
                  label: { show: false },
                }
              : undefined,
          z: 3,
        },
      ],
    };
  }, [result, currentTime, dur, t]);

  // Polyphonic: Active Pitch Range Band (min..max) + dominant f0 + chord blocks
  const polyOption: echarts.EChartsOption = useMemo(() => {
    const bandLow = result.frames.pitch_band_low_midi;
    const bandHigh = result.frames.pitch_band_high_midi;
    const bandData = result.frames.times
      .map((time, i) => [time, bandLow[i], bandHigh[i]])
      .filter((row) => row[1] !== null && row[2] !== null);
    const f0Pts = result.frames.times.map((time, i) => [time, result.frames.midi[i]]);

    const allVals: number[] = [];
    bandData.forEach((r) => {
      if (typeof r[1] === 'number') allVals.push(r[1]);
      if (typeof r[2] === 'number') allVals.push(r[2]);
    });
    result.frames.midi.forEach((m) => {
      if (typeof m === 'number') allVals.push(m);
    });
    const minM = allVals.length ? Math.max(24, Math.floor(Math.min(...allVals)) - 4) : 42;
    const maxM = allVals.length ? Math.min(98, Math.ceil(Math.max(...allVals)) + 3) : 82;

    const chordData = result.chords.map((c) => [c.start_s, c.end_s, minM + 1.5, c.symbol, c.confidence]);

    return {
      animation: false,
      grid: { top: 24, right: 20, bottom: 38, left: 54 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#fffdf7',
        borderColor: '#d9c387',
        textStyle: { color: '#272014', fontSize: 12.5 },
      },
      xAxis: {
        type: 'value',
        min: 0,
        max: dur,
        axisLabel: { color: '#685a42', formatter: '{value}s' },
        splitLine: { lineStyle: { color: '#f2e8cc' } },
      },
      yAxis: {
        type: 'value',
        min: minM,
        max: maxM,
        interval: Math.max(2, Math.ceil((maxM - minM) / 9)),
        axisLabel: { color: '#5c4f3a', formatter: (val: number) => midiToNoteName(val) },
        splitLine: { lineStyle: { color: '#f2e8cc' } },
      },
      series: [
        {
          name: 'Range Band',
          type: 'custom',
          silent: true,
          renderItem: (_params, api) => {
            const pLo = api.coord([api.value(0), api.value(1)]);
            const pHi = api.coord([api.value(0), api.value(2)]);
            return {
              type: 'rect',
              shape: { x: pLo[0] - 2.5, y: pHi[1], width: 5, height: Math.max(2, pLo[1] - pHi[1]) },
              style: { fill: 'rgba(201, 151, 26, 0.24)' },
            };
          },
          data: bandData,
          z: 1,
        },
        {
          name: 'Chords',
          type: 'custom',
          renderItem: (_params, api) => {
            const st = api.coord([api.value(0), minM]);
            const en = api.coord([api.value(1), minM]);
            const w = Math.max(6, en[0] - st[0] - 2);
            const sym = String(api.value(3));
            const children: NonNullable<echarts.CustomSeriesRenderItemReturn>[] = [
              {
                type: 'rect',
                shape: { x: st[0] + 1, y: st[1] - 24, width: w, height: 22, r: 5 },
                style: { fill: '#f9efc9', stroke: '#b58208', lineWidth: 1.2 },
              },
            ];
            if (w > 18) {
              children.push({
                type: 'text',
                style: {
                  text: sym,
                  x: st[0] + 1 + w / 2,
                  y: st[1] - 13,
                  fill: '#272014',
                  font: '700 11.5px "Be Vietnam Pro", sans-serif',
                  align: 'center',
                  verticalAlign: 'middle',
                },
              });
            }
            return {
              type: 'group',
              children,
            };
          },
          data: chordData,
          z: 2,
        },
        {
          name: 'Lead f0',
          type: 'line',
          data: f0Pts,
          showSymbol: false,
          connectNulls: false,
          lineStyle: { color: '#8f6505', width: 2 },
          markLine:
            currentTime > 0
              ? {
                  symbol: 'none',
                  silent: true,
                  animation: false,
                  lineStyle: { color: '#2d6f73', width: 2 },
                  data: [{ xAxis: currentTime }],
                  label: { show: false },
                }
              : undefined,
          z: 3,
        },
      ],
    };
  }, [result, currentTime, dur]);

  const hasGlideOrVib = result.notes.some((n) => n.glide || n.vibrato);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Action Bar: Play MIDI & Download .mid */}
      <div
        className="card-warm"
        style={{
          padding: '12px 16px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className={playingMidi ? 'btn btn-primary btn-sm' : 'btn btn-soft btn-sm'}
            onClick={toggleMidi}
            disabled={result.notes.length === 0 && result.chords.length === 0}
          >
            {playingMidi ? <Square size={13} fill="currentColor" /> : <Play size={13} fill="currentColor" />}
            <span>{playingMidi ? t.analyze.stopMidi : t.analyze.playMidi}</span>
          </button>

          <a
            href={result.midi_url}
            download
            className="btn btn-sm"
            style={{ textDecoration: 'none' }}
          >
            <Download size={14} color="var(--gold-700)" />
            <span>{t.analyze.downloadMidi}</span>
          </a>
        </div>

        <span className="muted" style={{ fontSize: 12.8 }}>
          {t.analyze.midiHint}
        </span>
      </div>

      {/* Main Chart: Piano-Roll (Mono) OR Pitch Range & Chords (Poly) */}
      <div>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
          <h3 style={{ margin: 0, fontSize: 16 }}>
            {isPoly ? t.analyze.polyRangeTitle : t.analyze.pianoRollTitle}
          </h3>
          {!isPoly && hasGlideOrVib && (
            <div style={{ display: 'flex', gap: 6 }}>
              <span className="pill pill-gold">{t.analyze.glideBadge}</span>
              <span className="pill">{t.analyze.vibratoBadge}</span>
            </div>
          )}
        </div>

        {!isPoly && result.notes.length === 0 && result.frames.midi.every((m) => m === null) ? (
          <div className="banner-warn">{t.analyze.noNotesMsg}</div>
        ) : (
          <div className="card" style={{ padding: '8px 10px' }}>
            <EChartBox option={isPoly ? polyOption : monoOption} height={310} onClickTime={onSeek} />
          </div>
        )}
      </div>

      {/* Polyphonic Chord Ribbon Summary */}
      {isPoly && result.chords.length > 0 && (
        <div>
          <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 8 }}>{t.analyze.chordsStripTitle}</div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {result.chords.map((ch, idx) => (
              <button
                key={`${ch.symbol}-${idx}`}
                type="button"
                className="btn btn-sm"
                onClick={() => onSeek(ch.start_s)}
                style={{ background: 'var(--gold-50)', borderColor: 'var(--gold-300)' }}
              >
                <strong style={{ color: 'var(--gold-700)' }}>{ch.symbol}</strong>
                <span className="muted" style={{ fontSize: 12 }}>
                  {ch.start_s.toFixed(1)}–{ch.end_s.toFixed(1)}s
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* VexFlow Quantized Sheet Music */}
      <div>
        <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
          <h3 style={{ margin: 0, fontSize: 16 }}>
            {t.analyze.staffTitle}{' '}
            <span className="muted" style={{ fontSize: 13, fontWeight: 400 }}>
              ({result.score.time_signature} · ♩ = {result.score.tempo_bpm} BPM)
            </span>
          </h3>
        </div>
        <StaffNotation score={result.score} />
        {!isPoly && hasGlideOrVib && (
          <p className="muted" style={{ fontSize: 12.8, margin: '8px 0 0' }}>
            {t.analyze.staffDanBauHint}
          </p>
        )}
      </div>
    </div>
  );
};
