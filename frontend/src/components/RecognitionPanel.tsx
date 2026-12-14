import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { Cpu, Eye, ExternalLink } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import type { InstrumentProfile, RecognitionResult } from '../lib/types';

interface Props {
  recognition: RecognitionResult;
  instruments: InstrumentProfile[];
  durationS: number;
}

const PREVIEW_MOCK: RecognitionResult = {
  status: 'ok',
  model_name: 'UI Preview (Team Model Slot)',
  summary: [
    { label: 'dan_bau', score: 0.84 },
    { label: 'dan_nhi', score: 0.11 },
    { label: 'sao_truc', score: 0.05 },
  ],
  windows: [
    { start_s: 0, end_s: 3, top: [{ label: 'dan_bau', score: 0.82 }, { label: 'dan_nhi', score: 0.12 }], extras: {} },
    { start_s: 1.5, end_s: 4.5, top: [{ label: 'dan_bau', score: 0.87 }, { label: 'sao_truc', score: 0.08 }], extras: {} },
  ],
  message_vi: null,
  message_en: null,
};

export const RecognitionPanel: React.FC<Props> = ({ recognition, instruments, durationS }) => {
  const { lang, t } = useI18n();
  const [previewUi, setPreviewUi] = useState(false);

  const instMap = new Map(instruments.map((i) => [i.id, i]));
  const isLive = recognition.status === 'ok';
  const active = isLive ? recognition : previewUi ? PREVIEW_MOCK : null;

  return (
    <div className="card" style={{ padding: '18px 20px', display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <Cpu size={18} color="var(--gold-700)" />
          <h3 style={{ margin: 0, fontSize: 15.5, fontWeight: 600 }}>{t.analyze.recTitle}</h3>
        </div>
        {!isLive && (
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setPreviewUi((v) => !v)}
            style={{ fontSize: 12, padding: '4px 9px' }}
          >
            <Eye size={13} />
            <span>{t.analyze.recPreviewToggle}</span>
          </button>
        )}
      </div>

      {!active ? (
        <div className="card-warm" style={{ padding: '14px 16px' }}>
          <div style={{ fontWeight: 600, fontSize: 14, color: 'var(--gold-700)', marginBottom: 4 }}>
            {t.analyze.recPendingTitle}
          </div>
          <p className="secondary" style={{ margin: 0, fontSize: 13.2, lineHeight: 1.55 }}>
            {t.analyze.recPendingDesc}
          </p>
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {!isLive && (
            <div className="banner-warn" style={{ padding: '6px 10px', fontSize: 12.2 }}>
              {t.analyze.recPreviewBadge}
            </div>
          )}

          {/* Top-3 Probability Bars */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {active.summary.slice(0, 3).map((cand, idx) => {
              const prof = instMap.get(cand.label);
              const label = prof ? prof.name[lang] : cand.label;
              const pct = Math.round(cand.score * 100);
              return (
                <div key={cand.label}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13.5, marginBottom: 4 }}>
                    <span style={{ fontWeight: idx === 0 ? 600 : 500 }}>{label}</span>
                    <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600, color: 'var(--gold-700)' }}>
                      {pct}%
                    </span>
                  </div>
                  <div style={{ height: 8, borderRadius: 99, background: 'var(--surface-alt)', overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${pct}%`,
                        height: '100%',
                        borderRadius: 99,
                        background: idx === 0 ? 'var(--gold-600)' : 'var(--gold-300)',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* 3s Window Timeline Strip */}
          {active.windows.length > 0 && (
            <div>
              <div style={{ fontSize: 12.5, color: 'var(--ink-muted)', marginBottom: 6 }}>
                {t.analyze.recTimelineTitle}
              </div>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {active.windows.map((w, i) => {
                  const top = w.top[0];
                  const prof = top ? instMap.get(top.label) : undefined;
                  const endClamp = Math.min(durationS || w.end_s, w.end_s);
                  return (
                    <span key={i} className="pill pill-gold" style={{ fontSize: 12 }}>
                      {w.start_s.toFixed(1)}–{endClamp.toFixed(1)}s: {prof ? prof.name[lang] : top?.label} (
                      {top ? `${Math.round(top.score * 100)}%` : ''})
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          {/* Link to top instrument cultural profile */}
          {active.summary[0] && instMap.has(active.summary[0].label) && (
            <Link
              to={`/instruments/${active.summary[0].label}`}
              className="btn btn-soft btn-sm"
              style={{ textDecoration: 'none', justifyContent: 'space-between' }}
            >
              <span>{t.analyze.recOpenProfile}</span>
              <ExternalLink size={14} />
            </Link>
          )}
        </div>
      )}
    </div>
  );
};
