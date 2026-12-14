import React, { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Activity, ArrowLeft, ExternalLink } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import { fetchInstrument } from '../lib/api';
import type { InstrumentProfile } from '../lib/types';
import { InstrumentAudioPreview, stopGlobalPreview } from '../components/InstrumentAudioPreview';

export const InstrumentDetail: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const { lang, t } = useI18n();
  const [inst, setInst] = useState<InstrumentProfile | null>(null);
  const [tab, setTab] = useState<'quick' | 'culture'>('quick');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    fetchInstrument(id)
      .then(setInst)
      .catch(() => setError(lang === 'en' ? 'Instrument not found.' : 'Không tìm thấy nhạc cụ.'));
    return () => stopGlobalPreview();
  }, [id, lang]);

  if (error) {
    return (
      <div className="page">
        <div className="container">
          <div className="banner-err">{error}</div>
          <Link to="/instruments" className="btn" style={{ marginTop: 16 }}>
            <ArrowLeft size={16} /> {t.instruments.backToList}
          </Link>
        </div>
      </div>
    );
  }

  if (!inst) {
    return (
      <div className="page">
        <div className="container">
          <p className="muted">Loading...</p>
        </div>
      </div>
    );
  }

  // Visual pitch bar position across MIDI 21 (A0) .. 108 (C8)
  const leftPct = Math.max(0, Math.min(95, ((inst.pitch_band[0] - 21) / 87) * 100));
  const widthPct = Math.max(8, Math.min(100 - leftPct, ((inst.pitch_band[1] - inst.pitch_band[0]) / 87) * 100));

  return (
    <div className="page">
      <div className="container" style={{ maxWidth: 1020 }}>
        <Link
          to="/instruments"
          style={{ display: 'inline-flex', alignItems: 'center', gap: 6, marginBottom: 18, fontSize: 14 }}
        >
          <ArrowLeft size={15} /> {t.instruments.backToList}
        </Link>

        {/* Hero Card */}
        <div
          className="card"
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
            overflow: 'hidden',
            marginBottom: 24,
          }}
        >
          <div style={{ background: 'var(--surface-alt)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
            <img
              src={inst.image_url}
              alt={inst.name[lang]}
              style={{ width: '100%', height: '100%', minHeight: 280, maxHeight: 360, objectFit: 'cover', display: 'block' }}
            />
          </div>

          <div style={{ padding: '26px 28px', display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div>
              <h1 className="display-title" style={{ fontSize: 30, marginBottom: 6 }}>
                {inst.name[lang]}
              </h1>
              {inst.alternative_names.length > 0 && (
                <div className="muted" style={{ fontSize: 13.5 }}>
                  {inst.alternative_names.join(' / ')}
                </div>
              )}
            </div>

            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <span className="pill">{t.instruments.families[inst.family]}</span>
              <span className="pill pill-gold">{t.instruments.playMode[inst.play_mode]}</span>
              <span className="pill pill-teal">{inst.pitch_range_label}</span>
            </div>

            {/* Visual Pitch Register Bar */}
            <div style={{ marginTop: 4 }}>
              <div style={{ fontSize: 13, color: 'var(--ink-secondary)', marginBottom: 6, fontWeight: 500 }}>
                {t.instruments.pitchRangeTitle}: <strong>{inst.pitch_range_label}</strong>
              </div>
              <div
                style={{
                  position: 'relative',
                  height: 12,
                  borderRadius: 999,
                  background: 'var(--surface-alt)',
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
                    borderRadius: 999,
                    background: 'linear-gradient(90deg, var(--gold-400), var(--gold-600))',
                  }}
                />
              </div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: 11.5,
                  color: 'var(--ink-muted)',
                  marginTop: 4,
                }}
              >
                <span>{t.instruments.low}</span>
                <span>{t.instruments.mid}</span>
                <span>{t.instruments.high}</span>
              </div>
            </div>

            {inst.samples[0] && (
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 'auto', paddingTop: 8 }}>
                <InstrumentAudioPreview
                  url={inst.samples[0].url}
                  labelPlay={t.instruments.listenBtn}
                  labelStop={t.instruments.stopBtn}
                />
                <Link
                  to={`/analyze?cls=${encodeURIComponent(inst.id)}&file=${encodeURIComponent(inst.samples[0].filename)}`}
                  className="btn btn-primary btn-sm"
                  style={{ textDecoration: 'none' }}
                >
                  <Activity size={14} />
                  <span>{t.instruments.analyzeSampleBtn}</span>
                </Link>
              </div>
            )}
          </div>
        </div>

        {/* 2 Clear Information Tabs: Beginner vs Cultural/Academic */}
        <div style={{ display: 'flex', gap: 8, marginBottom: 18 }}>
          <button
            type="button"
            className={tab === 'quick' ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
            onClick={() => setTab('quick')}
          >
            {t.instruments.tabQuick}
          </button>
          <button
            type="button"
            className={tab === 'culture' ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
            onClick={() => setTab('culture')}
          >
            {t.instruments.tabCulture}
          </button>
        </div>

        {tab === 'quick' ? (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 16, marginBottom: 28 }}>
            <div className="card" style={{ padding: 20 }}>
              <h3 style={{ margin: '0 0 8px', fontSize: 15.5, color: 'var(--gold-700)' }}>
                {t.instruments.howItSounds}
              </h3>
              <p className="secondary" style={{ margin: 0, fontSize: 14.2 }}>
                {inst.quick_guide.how_it_sounds[lang]}
              </p>
            </div>
            <div className="card" style={{ padding: 20 }}>
              <h3 style={{ margin: '0 0 8px', fontSize: 15.5, color: 'var(--gold-700)' }}>
                {t.instruments.howPlayed}
              </h3>
              <p className="secondary" style={{ margin: 0, fontSize: 14.2 }}>
                {inst.quick_guide.how_played[lang]}
              </p>
            </div>
            <div className="card-warm" style={{ padding: 20 }}>
              <h3 style={{ margin: '0 0 8px', fontSize: 15.5, color: 'var(--gold-700)' }}>
                {t.instruments.easyTip}
              </h3>
              <p className="secondary" style={{ margin: 0, fontSize: 14.2 }}>
                {inst.quick_guide.easy_tip[lang]}
              </p>
            </div>
          </div>
        ) : (
          <div className="card" style={{ padding: '22px 24px', marginBottom: 28, display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div>
              <strong>{t.instruments.origin}:</strong>{' '}
              <span className="secondary">{inst.origin[lang]}</span>
            </div>
            <div>
              <strong>{t.instruments.community}:</strong>{' '}
              <span className="secondary">{inst.community[lang]}</span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 16 }}>
              <div>
                <div style={{ fontWeight: 600, marginBottom: 6 }}>{t.instruments.contexts}</div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {inst.contexts[lang].map((c) => (
                    <span key={c} className="pill">{c}</span>
                  ))}
                </div>
              </div>
              <div>
                <div style={{ fontWeight: 600, marginBottom: 6 }}>{t.instruments.techniques}</div>
                <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--ink-secondary)', fontSize: 14 }}>
                  {inst.techniques[lang].map((tech) => (
                    <li key={tech}>{tech}</li>
                  ))}
                </ul>
              </div>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 16 }}>
              <div>
                <div style={{ fontWeight: 600, marginBottom: 6 }}>{t.instruments.works}</div>
                <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--ink-secondary)', fontSize: 14 }}>
                  {inst.famous_works[lang].map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              </div>
              {inst.artists.length > 0 && (
                <div>
                  <div style={{ fontWeight: 600, marginBottom: 6 }}>{t.instruments.artists}</div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {inst.artists.map((a) => (
                      <span key={a} className="pill pill-gold">{a}</span>
                    ))}
                  </div>
                </div>
              )}
            </div>
            {inst.sources.length > 0 && (
              <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12 }}>
                <div style={{ fontWeight: 600, fontSize: 13.5, marginBottom: 6 }}>{t.instruments.sources}</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 13 }}>
                  {inst.sources.map((s) =>
                    s.url ? (
                      <a
                        key={s.title}
                        href={s.url}
                        target="_blank"
                        rel="noreferrer"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}
                      >
                        <span>{s.title}</span>
                        <ExternalLink size={12} />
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

        {/* Audio Samples Section */}
        {inst.samples.length > 0 && (
          <div className="card" style={{ padding: '20px 24px' }}>
            <h2 className="section-title" style={{ fontSize: 20, marginBottom: 14 }}>
              {t.instruments.samplesTitle}
            </h2>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 12 }}>
              {inst.samples.slice(0, 4).map((sample, idx) => (
                <div
                  key={sample.filename}
                  className="card-warm"
                  style={{
                    padding: '12px 14px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 10,
                  }}
                >
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: 14 }}>
                      {t.instruments.sampleClipLabel} #{idx + 1}
                    </div>
                    <div
                      className="muted"
                      style={{
                        fontSize: 12,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {sample.filename}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexShrink: 0 }}>
                    <InstrumentAudioPreview
                      url={sample.url}
                      labelPlay={t.instruments.listenBtn}
                      labelStop={t.instruments.stopBtn}
                      compact
                    />
                    <Link
                      to={`/analyze?cls=${encodeURIComponent(inst.id)}&file=${encodeURIComponent(sample.filename)}`}
                      className="btn btn-sm"
                      style={{ padding: '5px 9px', textDecoration: 'none' }}
                      title={t.instruments.analyzeSampleBtn}
                    >
                      <Activity size={13} color="var(--gold-700)" />
                    </Link>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
