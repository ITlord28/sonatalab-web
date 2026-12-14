import React, { useMemo } from 'react';
import type * as echarts from 'echarts';
import { useI18n } from '../../i18n/I18nContext';
import type { AnalysisResult } from '../../lib/types';
import { midiToNoteName } from '../../lib/livePitch';
import { EChartBox } from '../EChartBox';

interface Props {
  result: AnalysisResult;
  currentTime: number;
  onSeek: (sec: number) => void;
}

export const CoreFeaturesPanel: React.FC<Props> = ({ result, currentTime, onSeek }) => {
  const { t } = useI18n();
  const dur = result.audio.analyzed_duration_s;

  const playhead = useMemo(
    () =>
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
    [currentTime]
  );

  // 1. Pitch (f0 Hz)
  const pitchOption: echarts.EChartsOption = useMemo(() => {
    const pts = result.frames.times.map((tm, i) => [tm, result.frames.f0_hz[i]]);
    return {
      animation: false,
      grid: { top: 20, right: 16, bottom: 32, left: 56 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#fffdf7',
        borderColor: '#d9c387',
        textStyle: { color: '#272014', fontSize: 12.5 },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { value?: [number, number | null] };
          if (!first?.value || first.value[1] == null) return '';
          const [sec, hz] = first.value;
          const midi = 69 + 12 * Math.log2(hz / 440);
          return `${sec.toFixed(2)}s · <strong>${midiToNoteName(midi)}</strong> (${hz.toFixed(1)} Hz)`;
        },
      },
      xAxis: { type: 'value', min: 0, max: dur, axisLabel: { color: '#685a42', formatter: '{value}s' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      yAxis: { type: 'value', axisLabel: { color: '#5c4f3a', formatter: '{value} Hz' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      series: [
        {
          type: 'line',
          data: pts,
          showSymbol: false,
          connectNulls: false,
          lineStyle: { color: '#b58208', width: 2.2 },
          areaStyle: { color: 'rgba(201, 151, 26, 0.12)' },
          markLine: playhead,
        },
      ],
    };
  }, [result, dur, playhead]);

  // 1b. 12 Pitch-Class Distribution
  const histOption: echarts.EChartsOption = useMemo(
    () => ({
      animation: false,
      grid: { top: 18, right: 12, bottom: 28, left: 36 },
      tooltip: { trigger: 'axis', backgroundColor: '#fffdf7', borderColor: '#d9c387', textStyle: { color: '#272014' } },
      xAxis: {
        type: 'category',
        data: result.pitch_histogram.map((b) => b.pitch_class),
        axisLabel: { color: '#5c4f3a', fontSize: 11.5 },
      },
      yAxis: { type: 'value', axisLabel: { color: '#827359', formatter: (v: number) => `${Math.round(v * 100)}%` }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      series: [
        {
          type: 'bar',
          data: result.pitch_histogram.map((b) => b.weight),
          itemStyle: { color: '#dfb547', borderRadius: [5, 5, 0, 0] },
        },
      ],
    }),
    [result]
  );

  // 2. Loudness (RMS dB) with subtle dynamic bands pp..ff
  const loudOption: echarts.EChartsOption = useMemo(() => {
    const pts = result.frames.times.map((tm, i) => [tm, result.frames.rms_db[i]]);
    return {
      animation: false,
      grid: { top: 20, right: 18, bottom: 32, left: 56 },
      tooltip: {
        trigger: 'axis',
        backgroundColor: '#fffdf7',
        borderColor: '#d9c387',
        textStyle: { color: '#272014', fontSize: 12.5 },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [params];
          const first = arr[0] as { value?: [number, number] };
          if (!first?.value) return '';
          return `${first.value[0].toFixed(2)}s · <strong>${first.value[1].toFixed(1)} dB</strong>`;
        },
      },
      xAxis: { type: 'value', min: 0, max: dur, axisLabel: { color: '#685a42', formatter: '{value}s' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      yAxis: { type: 'value', min: -60, max: 0, axisLabel: { color: '#5c4f3a', formatter: '{value} dB' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      series: [
        {
          type: 'line',
          data: pts,
          showSymbol: false,
          lineStyle: { color: '#a4532a', width: 2 },
          areaStyle: { color: 'rgba(164, 83, 42, 0.14)' },
          markArea: {
            silent: true,
            label: { position: 'insideRight', color: '#827359', fontSize: 11 },
            data: [
              [{ name: 'ff / f', yAxis: -18, itemStyle: { color: 'rgba(164, 83, 42, 0.06)' } }, { yAxis: 0 }],
              [{ name: 'mf / mp', yAxis: -31, itemStyle: { color: 'rgba(201, 151, 26, 0.05)' } }, { yAxis: -18 }],
              [{ name: 'p / pp', yAxis: -60, itemStyle: { color: 'rgba(130, 115, 89, 0.04)' } }, { yAxis: -31 }],
            ],
          },
          markLine: playhead,
        },
      ],
    };
  }, [result, dur, playhead]);

  // 3. Duration & Rhythm (Onset strength + vertical onset ticks)
  const rhythmOption: echarts.EChartsOption = useMemo(() => {
    const envPts = result.frames.times.map((tm, i) => [tm, result.frames.onset_strength[i]]);
    const onsetLines = result.rhythm.onsets_s.map((tSec) => ({
      xAxis: tSec,
      lineStyle: { color: 'rgba(45, 111, 115, 0.48)', width: 1.3, type: 'dashed' as const },
    }));
    const allLines = currentTime > 0
      ? [...onsetLines, { xAxis: currentTime, lineStyle: { color: '#8f6505', width: 2.2, type: 'solid' as const } }]
      : onsetLines;

    return {
      animation: false,
      grid: { top: 20, right: 18, bottom: 32, left: 48 },
      tooltip: { trigger: 'axis', backgroundColor: '#fffdf7', borderColor: '#d9c387', textStyle: { color: '#272014', fontSize: 12.5 } },
      xAxis: { type: 'value', min: 0, max: dur, axisLabel: { color: '#685a42', formatter: '{value}s' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      yAxis: { type: 'value', axisLabel: { color: '#5c4f3a' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      series: [
        {
          name: 'Onset',
          type: 'line',
          data: envPts,
          showSymbol: false,
          lineStyle: { color: '#2d6f73', width: 2 },
          areaStyle: { color: 'rgba(45, 111, 115, 0.12)' },
          markLine: { symbol: 'none', silent: true, animation: false, label: { show: false }, data: allLines },
        },
      ],
    };
  }, [result, dur, currentTime]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Row 1: Pitch contour + 12 Pitch-Class bar */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 2fr) minmax(240px, 1fr)', gap: 16 }}>
        <div className="card" style={{ padding: '14px 16px' }}>
          <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>{t.analyze.pitchChartTitle}</h3>
          <EChartBox option={pitchOption} height={220} onClickTime={onSeek} />
        </div>
        <div className="card" style={{ padding: '14px 16px' }}>
          <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>{t.analyze.pitchHistTitle}</h3>
          <EChartBox option={histOption} height={220} />
        </div>
      </div>

      {/* Row 2: Loudness */}
      <div className="card" style={{ padding: '14px 16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
          <h3 style={{ margin: 0, fontSize: 15 }}>{t.analyze.loudChartTitle}</h3>
          <span className="muted" style={{ fontSize: 12.2 }}>{t.analyze.loudNote}</span>
        </div>
        <EChartBox option={loudOption} height={210} onClickTime={onSeek} />
      </div>

      {/* Row 3: Duration & Onsets */}
      <div className="card" style={{ padding: '14px 16px' }}>
        <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>{t.analyze.rhythmChartTitle}</h3>
        <EChartBox option={rhythmOption} height={200} onClickTime={onSeek} />

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
            gap: 10,
            marginTop: 14,
          }}
        >
          {[
            { label: t.analyze.statActiveDur, val: `${result.rhythm.active_duration_s.toFixed(2)} s` },
            { label: t.analyze.statEventMed, val: `${result.rhythm.event_duration_median_s.toFixed(2)} s` },
            { label: t.analyze.statAttackMed, val: `${(result.rhythm.attack_time_median_s * 1000).toFixed(0)} ms` },
            { label: t.analyze.statIoiMed, val: `${result.rhythm.inter_onset_median_s.toFixed(2)} s` },
          ].map((m) => (
            <div key={m.label} className="card-warm" style={{ padding: '10px 12px' }}>
              <div className="muted" style={{ fontSize: 12 }}>{m.label}</div>
              <div style={{ fontWeight: 700, fontSize: 16, color: 'var(--ink)', marginTop: 2 }}>{m.val}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
