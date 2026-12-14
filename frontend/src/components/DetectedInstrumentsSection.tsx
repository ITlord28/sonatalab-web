import React, { useState } from 'react';
import { ChevronRight, Eye, EyeOff, Sparkles } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import type { Candidate, InstrumentProfile, RecognitionResult } from '../lib/types';

interface Props {
  recognition: RecognitionResult;
  instruments: InstrumentProfile[];
  onSelectInstrument: (id: string) => void;
}

const PREVIEW_CANDIDATES: Candidate[] = [
  { label: 'dan_bau', score: 0.86 },
  { label: 'dan_nhi', score: 0.10 },
  { label: 'sao_truc', score: 0.04 },
];

export const DetectedInstrumentsSection: React.FC<Props> = ({
  recognition,
  instruments,
  onSelectInstrument,
}) => {
  const { lang, t } = useI18n();
  const [showPreview, setShowPreview] = useState(false);

  const instMap = new Map(instruments.map((inst) => [inst.id, inst]));
  const isLive = recognition.status === 'ok';
  const items: Candidate[] = isLive ? recognition.summary : showPreview ? PREVIEW_CANDIDATES : [];

  return (
    <section
      className="card"
      style={{
        padding: '24px 26px',
        display: 'flex',
        flexDirection: 'column',
        gap: 16,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h2 className="section-title" style={{ fontSize: 22, marginBottom: 4 }}>
            {t.studio.resultTitle}
          </h2>
          {items.length > 0 && (
            <p className="muted" style={{ margin: 0, fontSize: 13.8 }}>
              {t.studio.resultHint}
            </p>
          )}
        </div>

        {!isLive && (
          <button
            type="button"
            className="btn btn-soft btn-sm"
            onClick={() => setShowPreview((v) => !v)}
          >
            {showPreview ? <EyeOff size={14} /> : <Eye size={14} />}
            <span>{showPreview ? t.studio.hidePreviewBtn : t.studio.previewBtn}</span>
          </button>
        )}
      </div>

      {/* Pending model state (Option A) */}
      {!isLive && !showPreview && (
        <div
          className="card-warm"
          style={{
            padding: '18px 20px',
            display: 'flex',
            alignItems: 'flex-start',
            gap: 12,
          }}
        >
          <Sparkles size={19} color="var(--gold-700)" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div style={{ fontWeight: 600, fontSize: 15, color: 'var(--gold-700)', marginBottom: 4 }}>
              {t.studio.pendingTitle}
            </div>
            <p className="secondary" style={{ margin: 0, fontSize: 14, lineHeight: 1.6 }}>
              {t.studio.pendingDesc}
            </p>
          </div>
        </div>
      )}

      {/* Preview badge */}
      {!isLive && showPreview && (
        <div className="banner-warn">{t.studio.previewBadge}</div>
      )}

      {/* Live empty state */}
      {isLive && items.length === 0 && (
        <div className="card-warm" style={{ padding: '16px 18px', fontSize: 14, color: 'var(--ink-secondary)' }}>
          {t.studio.noInstrumentsFound}
        </div>
      )}

      {/* Clean clickable cards of detected instruments */}
      {items.length > 0 && (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(230px, 1fr))',
            gap: 14,
          }}
        >
          {items.map((cand, idx) => {
            const prof = instMap.get(cand.label);
            const name = prof ? prof.name[lang] : cand.label;
            const pct = Math.round(cand.score * 100);
            const isTop = idx === 0;

            return (
              <button
                key={cand.label}
                type="button"
                onClick={() => prof && onSelectInstrument(prof.id)}
                style={{
                  textAlign: 'left',
                  padding: 0,
                  overflow: 'hidden',
                  borderRadius: 14,
                  border: isTop ? '1.5px solid var(--gold-500)' : '1px solid var(--border)',
                  background: isTop ? 'var(--gold-50)' : '#ffffff',
                  cursor: prof ? 'pointer' : 'default',
                  boxShadow: 'var(--shadow-sm)',
                  display: 'flex',
                  flexDirection: 'column',
                  transition: 'transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease',
                }}
              >
                {prof && (
                  <img
                    src={prof.image_url}
                    alt={name}
                    style={{ width: '100%', height: 138, objectFit: 'cover', display: 'block', background: 'var(--surface-alt)' }}
                  />
                )}

                <div style={{ padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: 8, width: '100%' }}>
                  <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 8 }}>
                    <span style={{ fontWeight: 600, fontSize: 15.5, color: 'var(--ink)' }}>{name}</span>
                    <span
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontWeight: 700,
                        fontSize: 14,
                        color: 'var(--gold-700)',
                        flexShrink: 0,
                      }}
                    >
                      {pct}%
                    </span>
                  </div>

                  <div style={{ height: 6, borderRadius: 99, background: 'var(--surface-alt)', overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${Math.max(4, pct)}%`,
                        height: '100%',
                        borderRadius: 99,
                        background: isTop ? 'var(--gold-600)' : 'var(--gold-300)',
                      }}
                    />
                  </div>

                  {prof && (
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        marginTop: 2,
                        fontSize: 13,
                        color: 'var(--gold-700)',
                        fontWeight: 500,
                      }}
                    >
                      <span>{t.modal.families[prof.family]}</span>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                        {t.studio.viewInfo} <ChevronRight size={14} />
                      </span>
                    </div>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
};
