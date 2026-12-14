import React, { useMemo } from 'react';
import type * as echarts from 'echarts';
import { useI18n } from '../../i18n/I18nContext';
import type { AnalysisResult } from '../../lib/types';
import { EChartBox } from '../EChartBox';
import { WarmCanvasHeatmap } from '../WarmCanvasHeatmap';

interface Props {
  result: AnalysisResult;
  currentTime: number;
  onSeek: (sec: number) => void;
}

export const SpectralPanel: React.FC<Props> = ({ result, currentTime, onSeek }) => {
  const { t } = useI18n();
  const dur = result.audio.analyzed_duration_s;

  const timbreOption: echarts.EChartsOption = useMemo(() => {
    const times = result.frames.times;
    return {
      animation: false,
      grid: { top: 32, right: 18, bottom: 32, left: 60 },
      legend: { top: 2, textStyle: { color: '#5c4f3a', fontSize: 12 } },
      tooltip: { trigger: 'axis', backgroundColor: '#fffdf7', borderColor: '#d9c387', textStyle: { color: '#272014', fontSize: 12.5 } },
      xAxis: { type: 'value', min: 0, max: dur, axisLabel: { color: '#685a42', formatter: '{value}s' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      yAxis: { type: 'value', axisLabel: { color: '#5c4f3a', formatter: '{value} Hz' }, splitLine: { lineStyle: { color: '#f2e8cc' } } },
      series: [
        {
          name: 'Centroid',
          type: 'line',
          showSymbol: false,
          data: times.map((tm, i) => [tm, result.frames.centroid_hz[i]]),
          lineStyle: { color: '#b58208', width: 2 },
        },
        {
          name: 'Bandwidth',
          type: 'line',
          showSymbol: false,
          data: times.map((tm, i) => [tm, result.frames.bandwidth_hz[i]]),
          lineStyle: { color: '#2d6f73', width: 1.8 },
        },
        {
          name: 'Rolloff',
          type: 'line',
          showSymbol: false,
          data: times.map((tm, i) => [tm, result.frames.rolloff_hz[i]]),
          lineStyle: { color: '#a4532a', width: 1.5, type: 'dashed' },
          markLine:
            currentTime > 0
              ? {
                  symbol: 'none',
                  silent: true,
                  animation: false,
                  lineStyle: { color: '#272014', width: 1.8 },
                  data: [{ xAxis: currentTime }],
                  label: { show: false },
                }
              : undefined,
        },
      ],
    };
  }, [result, dur, currentTime]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card" style={{ padding: '14px 16px' }}>
        <h3 style={{ margin: '0 0 10px', fontSize: 15 }}>{t.analyze.melTitle}</h3>
        <WarmCanvasHeatmap
          matrix={result.spectral.mel}
          height={210}
          currentTime={currentTime}
          durationS={dur}
          onSeek={onSeek}
        />
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 16 }}>
        <div className="card" style={{ padding: '14px 16px' }}>
          <h3 style={{ margin: '0 0 10px', fontSize: 15 }}>{t.analyze.chromaTitle}</h3>
          <WarmCanvasHeatmap
            matrix={result.spectral.chroma}
            height={175}
            currentTime={currentTime}
            durationS={dur}
            onSeek={onSeek}
          />
        </div>

        <div className="card" style={{ padding: '14px 16px' }}>
          <h3 style={{ margin: '0 0 10px', fontSize: 15 }}>{t.analyze.mfccTitle}</h3>
          <WarmCanvasHeatmap
            matrix={result.spectral.mfcc}
            height={175}
            currentTime={currentTime}
            durationS={dur}
            onSeek={onSeek}
          />
        </div>
      </div>

      <div className="card" style={{ padding: '14px 16px' }}>
        <h3 style={{ margin: '0 0 8px', fontSize: 15 }}>{t.analyze.timbreTitle}</h3>
        <EChartBox option={timbreOption} height={220} onClickTime={onSeek} />
      </div>
    </div>
  );
};
