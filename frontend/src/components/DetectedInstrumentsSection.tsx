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

const MODEL_SHORT_LABELS: Record<string, string> = {
  M01_resmlp_asl_475: 'ResMLP-ASL',
  M01_svm_rbf_475: 'SVM-RBF',
  M01_lightgbm_475: 'LightGBM',
  M02_convnext_dry: 'ConvNeXt-Dry',
  M02_convnext_acoustic: 'ConvNeXt-Ac',
  M04_audiocrnn: 'AudioCRNN',
  M04_cnn14_bigru_sed: 'CNN14-SED',
  M04_mit_ast: 'MIT AST',
};

export const DetectedInstrumentsSection: React.FC<Props> = ({
  recognition,
  instruments,
  onSelectInstrument,
}) => {
  const { lang, t } = useI18n();
  const [showPreview, setShowPreview] = useState(false);

  const isDebug =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('debug') === '1';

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
          {items.map((cand) => {
            const prof = instMap.get(cand.label);
            const name = prof ? prof.name[lang] : cand.label;
            const pct = Math.round(cand.score * 100);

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
                  border: '1.5px solid var(--gold-500)',
                  background: 'var(--gold-50)',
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
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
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
                        background: 'var(--gold-600)',
                      }}
                    />
                  </div>

                  {isDebug && cand.model_votes && (
                    <div
                      style={{
                        marginTop: 4,
                        padding: '8px 10px',
                        borderRadius: 8,
                        background: 'var(--surface-alt)',
                        border: '1px solid var(--border)',
                        fontSize: 11.5,
                        color: 'var(--ink-secondary)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 4,
                      }}
                    >
                      <div style={{ fontWeight: 600, color: 'var(--ink)' }}>
                        {cand.models_agree ?? 0}/{cand.total_models ?? Object.keys(cand.model_votes).length}{' '}
                        {t.studio.debugAgree}
                      </div>
                      {(() => {
                        const entries = Object.entries(cand.model_votes);
                        const branch1d = entries.filter(([mk]) => mk.startsWith('M01_'));
                        const branch2d = entries.filter(([mk]) => !mk.startsWith('M01_'));
                        const renderRow = ([mk, mv]: [string, number]) => (
                          <div
                            key={mk}
                            style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)' }}
                          >
                            <span>{MODEL_SHORT_LABELS[mk] ?? mk}</span>
                            <span>{Math.round(mv * 100)}%</span>
                          </div>
                        );
                        if (branch1d.length === 0) return entries.map(renderRow);
                        return (
                          <>
                            <div style={{ fontSize: 10.5, fontWeight: 600, color: 'var(--ink-muted)', marginTop: 2 }}>
                              {lang === 'en' ? '1D Branch (M01)' : 'Nhánh 1D (M01)'}
                            </div>
                            {branch1d.map(renderRow)}
                            <div
                              style={{
                                fontSize: 10.5,
                                fontWeight: 600,
                                color: 'var(--ink-muted)',
                                marginTop: 4,
                                paddingTop: 3,
                                borderTop: '1px dashed var(--border)',
                              }}
                            >
                              {lang === 'en' ? '2D Branch (M02 · M04)' : 'Nhánh 2D (M02 · M04)'}
                            </div>
                            {branch2d.map(renderRow)}
                          </>
                        );
                      })()}
                    </div>
                  )}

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
