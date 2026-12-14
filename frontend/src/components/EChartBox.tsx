import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts';

interface EChartBoxProps {
  option: echarts.EChartsOption;
  height?: number;
  onClickTime?: (sec: number) => void;
}

export const EChartBox: React.FC<EChartBoxProps> = ({ option, height = 280, onClickTime }) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const instRef = useRef<echarts.ECharts | null>(null);
  const onClickRef = useRef(onClickTime);
  onClickRef.current = onClickTime;

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: 'canvas' });
    instRef.current = chart;

    const zr = chart.getZr();
    const handleClick = (params: { offsetX: number; offsetY: number }) => {
      if (!onClickRef.current) return;
      const pointInPixel = [params.offsetX, params.offsetY];
      if (chart.containPixel('grid', pointInPixel)) {
        const coord = chart.convertFromPixel({ seriesIndex: 0 }, pointInPixel);
        if (Array.isArray(coord) && Number.isFinite(coord[0])) {
          onClickRef.current(Math.max(0, Number(coord[0])));
        }
      }
    };
    zr.on('click', handleClick);

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);

    return () => {
      zr.off('click', handleClick);
      ro.disconnect();
      chart.dispose();
      instRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (instRef.current) {
      instRef.current.setOption(option, { notMerge: true, lazyUpdate: true });
    }
  }, [option]);

  return <div ref={hostRef} style={{ width: '100%', height }} />;
};
