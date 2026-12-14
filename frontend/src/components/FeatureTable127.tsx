import React, { useMemo, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import type { L2WindowFeatures } from '../lib/types';
import { WarmCanvasHeatmap } from './WarmCanvasHeatmap';

interface Props {
  windows: L2WindowFeatures[];
}

const GROUPS = [
  { key: 'pitch', labelVi: 'Cao độ (Pitch)', labelEn: 'Pitch', match: (k: string) => k.startsWith('f0_') || k === 'voiced_ratio' },
  { key: 'duration', labelVi: 'Trường độ & Nhịp (Duration)', labelEn: 'Duration & Onsets', match: (k: string) => k.includes('duration') || k.includes('onset') || k.includes('attack') },
  { key: 'spectral', labelVi: 'Phổ & Cường độ (Spectral / RMS)', labelEn: 'Spectral & RMS', match: (k: string) => ['centroid', 'bandwidth', 'rolloff', 'zcr', 'rms', 'crest', 'flatness'].some((p) => k.includes(p)) },
  { key: 'chroma', labelVi: 'Chroma (24)', labelEn: 'Chroma (24)', match: (k: string) => k.startsWith('chroma_') },
  { key: 'mfcc', labelVi: 'MFCC (40)', labelEn: 'MFCC (40)', match: (k: string) => k.startsWith('mfcc_') },
  { key: 'delta', labelVi: 'Delta MFCC (40)', labelEn: 'Delta MFCC (40)', match: (k: string) => k.startsWith('delta_mfcc_') },
];

export const FeatureTable127: React.FC<Props> = ({ windows }) => {
  const { lang, t } = useI18n();
  const [winIdx, setWinIdx] = useState(0);
  const [groupKey, setGroupKey] = useState('pitch');

  const safeIdx = Math.min(winIdx, Math.max(0, windows.length - 1));
  const win = windows[safeIdx];

  const rows = useMemo(() => {
    if (!win) return [];
    const grp = GROUPS.find((g) => g.key === groupKey) || GROUPS[0];
    return Object.entries(win.features).filter(([k]) => grp.match(k));
  }, [win, groupKey]);

  if (!win) return null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div>
        <h3 style={{ margin: '0 0 4px', fontSize: 16.5 }}>{t.analyze.mlTitle}</h3>
        <p className="muted" style={{ margin: 0, fontSize: 13.5 }}>
          {t.analyze.mlSub}
        </p>
      </div>

      {/* Window selector */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <span style={{ fontSize: 13.5, fontWeight: 500 }}>{t.analyze.mlWindowLabel}</span>
        {windows.map((w, i) => (
          <button
            key={i}
            type="button"
            className={i === safeIdx ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
            onClick={() => setWinIdx(i)}
          >
            #{i + 1} ({w.start_s.toFixed(1)}s – {w.end_s.toFixed(1)}s)
          </button>
        ))}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: 18, alignItems: 'start' }}>
        {/* 128x128 Log-Mel preview */}
        <div className="card-warm" style={{ padding: 16 }}>
          <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 10 }}>{t.analyze.mlLogMelTitle}</div>
          <WarmCanvasHeatmap
            matrix={{
              shape: [128, 128],
              times_s: [0, 3],
              values_b64: win.logmel_b64,
              vmin: -80,
              vmax: 0,
              y_labels: ['20 Hz', '500 Hz', '2 kHz', '6 kHz', '11 kHz'],
            }}
            height={210}
            durationS={3.0}
          />
        </div>

        {/* Grouped 127 Feature Table */}
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 12 }}>
            {GROUPS.map((g) => (
              <button
                key={g.key}
                type="button"
                className={g.key === groupKey ? 'btn btn-soft btn-sm' : 'btn btn-sm'}
                onClick={() => setGroupKey(g.key)}
                style={{ fontSize: 12.5, padding: '4px 10px' }}
              >
                {lang === 'en' ? g.labelEn : g.labelVi}
              </button>
            ))}
          </div>

          <div style={{ maxHeight: 270, overflowY: 'auto', border: '1px solid var(--border)', borderRadius: 8 }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
              <tbody>
                {rows.map(([k, v], i) => (
                  <tr key={k} style={{ background: i % 2 === 0 ? '#fff' : 'var(--bg)' }}>
                    <td style={{ padding: '7px 12px', fontFamily: 'var(--font-mono)', color: 'var(--ink-secondary)' }}>
                      {k}
                    </td>
                    <td
                      style={{
                        padding: '7px 12px',
                        textAlign: 'right',
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 600,
                        color: 'var(--ink)',
                      }}
                    >
                      {v.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
