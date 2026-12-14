import React, { useEffect, useState } from 'react';
import { ExternalLink, Sparkles, X } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import type { InstrumentProfile } from '../lib/types';
import { InstrumentAudioPreview, stopGlobalPreview } from './InstrumentAudioPreview';

interface Props {
  instrument: InstrumentProfile | null;
  onClose: () => void;
  onUseSample?: (clsId: string, filename: string, url: string) => void;
}

export const InstrumentModal: React.FC<Props> = ({ instrument, onClose, onUseSample }) => {
  const { lang, t } = useI18n();
  const [tab, setTab] = useState<'quick' | 'culture'>('quick');

  useEffect(() => {
    setTab('quick');
  }, [instrument?.id]);

  useEffect(() => {
    if (!instrument) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        stopGlobalPreview();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      stopGlobalPreview();
    };
  }, [instrument, onClose]);

  if (!instrument) return null;

  const leftPct = Math.max(0, Math.min(95, ((instrument.pitch_band[0] - 21) / 87) * 100));
  const widthPct = Math.max(8, Math.min(100 - leftPct, ((instrument.pitch_band[1] - instrument.pitch_band[0]) / 87) * 100));

  const handleClose = () => {
    stopGlobalPreview();
    onClose();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      onClick={handleClose}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 70,
        background: 'rgba(39, 32, 20, 0.45)',
        backdropFilter: 'blur(4px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="card"
        style={{
          width: 'min(700px, 100%)',
          maxHeight: '88vh',
          overflowY: 'auto',
          background: 'var(--bg)',
          border: '1px solid var(--border-strong)',
          borderRadius: 18,
          boxShadow: '0 24px 60px rgba(39, 32, 20, 0.24)',
        }}
      >
        {/* Top image + title header */}
        <div style={{ position: 'relative' }}>
          <img
            src={instrument.image_url}
            alt={instrument.name[lang]}
            style={{ width: '100%', height: 240, objectFit: 'cover', display: 'block', background: 'var(--surface-alt)' }}
          />
          <button
            type="button"
            onClick={handleClose}
            aria-label={t.modal.close}
            style={{
              position: 'absolute',
              top: 12,
              right: 12,
              width: 36,
              height: 36,
              borderRadius: '50%',
              border: '1px solid var(--border)',
              background: 'rgba(255, 253, 247, 0.94)',
              color: 'var(--ink)',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
            }}
          >
            <X size={18} />
          </button>
        </div>

        <div style={{ padding: '22px 24px 26px', display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div>
            <h2 className="display-title" style={{ fontSize: 26, marginBottom: 4 }}>
              {instrument.name[lang]}
            </h2>
            {instrument.alternative_names.length > 0 && (
              <div className="muted" style={{ fontSize: 13.5 }}>
                {instrument.alternative_names.join(' / ')}
              </div>
            )}
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 10 }}>
              <span className="pill pill-gold">{t.modal.families[instrument.family]}</span>
              <span className="pill">{instrument.pitch_range_label}</span>
            </div>
          </div>

          {/* 2 Clean Tabs inside Modal */}
          <div style={{ display: 'flex', gap: 8, borderBottom: '1px solid var(--border)', paddingBottom: 12 }}>
            <button
              type="button"
              className={tab === 'quick' ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
              onClick={() => setTab('quick')}
            >
              {t.modal.tabQuick}
            </button>
            <button
              type="button"
              className={tab === 'culture' ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
              onClick={() => setTab('culture')}
            >
              {t.modal.tabCulture}
            </button>
          </div>

          {tab === 'quick' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="card" style={{ padding: '14px 16px' }}>
                <div style={{ fontWeight: 600, color: 'var(--gold-700)', marginBottom: 4, fontSize: 14.5 }}>
                  {t.modal.howItSounds}
                </div>
                <p className="secondary" style={{ margin: 0, fontSize: 14.2 }}>
                  {instrument.quick_guide.how_it_sounds[lang]}
                </p>
              </div>

              <div className="card" style={{ padding: '14px 16px' }}>
                <div style={{ fontWeight: 600, color: 'var(--gold-700)', marginBottom: 4, fontSize: 14.5 }}>
                  {t.modal.howPlayed}
                </div>
                <p className="secondary" style={{ margin: 0, fontSize: 14.2 }}>
                  {instrument.quick_guide.how_played[lang]}
                </p>
              </div>

              {/* Simple visual pitch register */}
              <div className="card-warm" style={{ padding: '14px 16px' }}>
                <div style={{ fontSize: 13.5, marginBottom: 8 }}>
                  <strong>{t.modal.pitchRange}:</strong> {instrument.pitch_range_label}
                </div>
                <div
                  style={{
                    position: 'relative',
                    height: 10,
                    borderRadius: 99,
                    background: '#fff',
                    border: '1px solid var(--border)',
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      position: 'absolute',
                      left: `${leftPct}%`,
                      width: `${widthPct}%`,
                      top: 0,
                      bottom: 0,
                      borderRadius: 99,
                      background: 'linear-gradient(90deg, var(--gold-400), var(--gold-600))',
                    }}
                  />
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--ink-muted)', marginTop: 4 }}>
                  <span>{t.modal.low}</span>
                  <span>{t.modal.mid}</span>
                  <span>{t.modal.high}</span>
                </div>
              </div>
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 13, fontSize: 14 }}>
              <div>
                <strong>{t.modal.origin}:</strong>{' '}
                <span className="secondary">{instrument.origin[lang]}</span>
              </div>
              <div>
                <strong>{t.modal.community}:</strong>{' '}
                <span className="secondary">{instrument.community[lang]}</span>
              </div>
              <div>
                <div style={{ fontWeight: 600, marginBottom: 6 }}>{t.modal.contexts}</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {instrument.contexts[lang].map((c) => (
                    <span key={c} className="pill">{c}</span>
                  ))}
                </div>
              </div>
              <div>
                <div style={{ fontWeight: 600, marginBottom: 5 }}>{t.modal.works}</div>
                <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--ink-secondary)' }}>
                  {instrument.famous_works[lang].map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              </div>
              {instrument.artists.length > 0 && (
                <div>
                  <div style={{ fontWeight: 600, marginBottom: 6 }}>{t.modal.artists}</div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {instrument.artists.map((a) => (
                      <span key={a} className="pill pill-gold">{a}</span>
                    ))}
                  </div>
                </div>
              )}
              {instrument.sources.length > 0 && (
                <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10 }}>
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>{t.modal.sources}</div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 3, fontSize: 12.5 }}>
                    {instrument.sources.map((s) =>
                      s.url ? (
                        <a key={s.title} href={s.url} target="_blank" rel="noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                          <span>{s.title}</span>
                          <ExternalLink size={11} />
                        </a>
                      ) : (
                        <span key={s.title} className="muted">{s.title}</span>
                      )
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Real audio preview strip */}
          {instrument.samples.length > 0 && (
            <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 14, marginBottom: 10 }}>{t.modal.samplesTitle}</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                {instrument.samples.slice(0, 3).map((s, idx) => (
                  <InstrumentAudioPreview
                    key={s.filename}
                    url={s.url}
                    labelPlay={`${t.modal.listen} #${idx + 1}`}
                    labelStop={t.modal.stop}
                    compact
                  />
                ))}
                {onUseSample && instrument.samples[0] && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    style={{ marginLeft: 'auto' }}
                    onClick={() => {
                      const s0 = instrument.samples[0];
                      handleClose();
                      onUseSample(instrument.id, s0.filename, s0.url);
                    }}
                  >
                    <Sparkles size={13} />
                    <span>{t.modal.tryRecognize}</span>
                  </button>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
