import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import type { AnalysisResult } from '../lib/types';

interface Props {
  result: AnalysisResult;
  onOpenGlossary: () => void;
}

export const SummaryCard: React.FC<Props> = ({ result, onOpenGlossary }) => {
  const { t } = useI18n();
  const s = result.summary;
  const pr = s.pitch_range;
  const isPoly = s.effective_mode === 'polyphonic';

  const rangeText =
    pr.min_note && pr.max_note
      ? `${pr.min_note} – ${pr.max_note} (${Math.round(pr.min_hz)}–${Math.round(pr.max_hz)} Hz)`
      : '—';

  const rows = [
    { label: t.analyze.pitchRange, value: rangeText },
    {
      label: isPoly ? t.analyze.dominantChord : t.analyze.dominantNote,
      value: isPoly ? (s.dominant_chord ?? '—') : (s.dominant_note ?? '—'),
    },
    { label: t.analyze.tempo, value: `${s.tempo_bpm.toFixed(0)} BPM` },
    { label: t.analyze.dynamics, value: `${s.dynamic_label} (Δ ${s.dynamic_range_db.toFixed(1)} dB)` },
    {
      label: t.analyze.detectedCount,
      value: isPoly ? `${s.chord_count} chords · ${s.note_count} notes` : `${s.note_count}`,
    },
    { label: t.analyze.voicedRatio, value: `${Math.round(s.voiced_ratio * 100)}%` },
  ];

  return (
    <div className="card" style={{ padding: '18px 20px', display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <h3 style={{ margin: 0, fontSize: 15.5, fontWeight: 600 }}>{t.analyze.summaryTitle}</h3>
        <button type="button" className="help-dot" onClick={onOpenGlossary} title={t.nav.glossary}>
          ?
        </button>
      </div>

      <div>
        <span className={isPoly ? 'pill pill-teal' : 'pill pill-gold'}>
          {isPoly ? t.analyze.modePolyTag : t.analyze.modeMonoTag}
        </span>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {rows.map((r) => (
          <div
            key={r.label}
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'baseline',
              gap: 10,
              paddingBottom: 8,
              borderBottom: '1px solid var(--border)',
              fontSize: 13.5,
            }}
          >
            <span className="secondary">{r.label}</span>
            <strong style={{ color: 'var(--ink)', textAlign: 'right' }}>{r.value}</strong>
          </div>
        ))}
      </div>
    </div>
  );
};
