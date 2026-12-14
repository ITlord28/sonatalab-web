import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, BookOpen, Compass, Music, Sliders } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import { fetchInstruments } from '../lib/api';
import type { InstrumentProfile } from '../lib/types';
import { InstrumentAudioPreview } from '../components/InstrumentAudioPreview';

export const Home: React.FC = () => {
  const { lang, t } = useI18n();
  const [instruments, setInstruments] = useState<InstrumentProfile[]>([]);

  useEffect(() => {
    fetchInstruments().then(setInstruments).catch(() => {});
  }, []);

  const featured = instruments.slice(0, 6);

  return (
    <div className="page" style={{ paddingTop: 0 }}>
      {/* Hero with subtle golden 5-line musical staff */}
      <section
        className="staff-lines"
        style={{
          padding: '64px 0 56px',
          backgroundPosition: 'center 34px',
          borderBottom: '1px solid var(--border)',
          backgroundColor: 'var(--surface-alt)',
        }}
      >
        <div className="container" style={{ maxWidth: 960 }}>
          <h1
            className="display-title"
            style={{
              fontSize: 'clamp(32px, 4.6vw, 48px)',
              maxWidth: '22ch',
              marginBottom: 18,
            }}
          >
            {t.home.title}
          </h1>
          <p
            className="secondary"
            style={{
              fontSize: 16.5,
              maxWidth: '64ch',
              marginTop: 0,
              marginBottom: 28,
              lineHeight: 1.65,
            }}
          >
            {t.home.subtitle}
          </p>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
            <Link to="/analyze" className="btn btn-primary" style={{ textDecoration: 'none', padding: '12px 22px' }}>
              <Activity size={18} />
              <span>{t.home.ctaAnalyze}</span>
            </Link>
            <Link to="/instruments" className="btn" style={{ textDecoration: 'none', padding: '12px 22px' }}>
              <BookOpen size={18} color="var(--gold-700)" />
              <span>{t.home.ctaLibrary}</span>
            </Link>
          </div>
        </div>
      </section>

      {/* 3 Clear Value Pillars */}
      <section className="container" style={{ paddingTop: 48, paddingBottom: 40 }}>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
            gap: 20,
          }}
        >
          {[
            { icon: Sliders, title: t.home.pillar1Title, desc: t.home.pillar1Desc },
            { icon: Music, title: t.home.pillar2Title, desc: t.home.pillar2Desc },
            { icon: Compass, title: t.home.pillar3Title, desc: t.home.pillar3Desc },
          ].map(({ icon: Icon, title, desc }) => (
            <div key={title} className="card" style={{ padding: '22px 24px' }}>
              <div
                style={{
                  width: 40,
                  height: 40,
                  borderRadius: 10,
                  background: 'var(--gold-100)',
                  color: 'var(--gold-700)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  marginBottom: 14,
                }}
              >
                <Icon size={20} />
              </div>
              <h3 style={{ margin: '0 0 8px', fontSize: 16.5, fontWeight: 600 }}>{title}</h3>
              <p className="secondary" style={{ margin: 0, fontSize: 14.2, lineHeight: 1.6 }}>
                {desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Instrument Showcase Strip */}
      <section className="container" style={{ paddingTop: 12 }}>
        <div
          style={{
            display: 'flex',
            alignItems: 'flex-end',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
            marginBottom: 20,
          }}
        >
          <div>
            <h2 className="section-title">{t.home.showcaseTitle}</h2>
            <p className="muted" style={{ margin: 0, fontSize: 14.5 }}>
              {t.home.showcaseSub}
            </p>
          </div>
          <Link to="/instruments" className="btn btn-sm" style={{ textDecoration: 'none' }}>
            {t.home.viewAll}
          </Link>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(290px, 1fr))',
            gap: 18,
          }}
        >
          {featured.map((inst) => (
            <div key={inst.id} className="card" style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
              <Link to={`/instruments/${inst.id}`} style={{ display: 'block', background: 'var(--surface-alt)' }}>
                <img
                  src={inst.image_url}
                  alt={inst.name[lang]}
                  loading="lazy"
                  style={{ width: '100%', height: 184, objectFit: 'cover', display: 'block' }}
                />
              </Link>
              <div style={{ padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: 10, flex: 1 }}>
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    <Link
                      to={`/instruments/${inst.id}`}
                      style={{ fontWeight: 600, fontSize: 16, color: 'var(--ink)', textDecoration: 'none' }}
                    >
                      {inst.name[lang]}
                    </Link>
                    <span className="pill pill-gold">{t.instruments.playMode[inst.play_mode]}</span>
                  </div>
                  <p
                    className="secondary"
                    style={{
                      margin: '6px 0 0',
                      fontSize: 13.5,
                      display: '-webkit-box',
                      WebkitLineClamp: 2,
                      WebkitBoxOrient: 'vertical',
                      overflow: 'hidden',
                    }}
                  >
                    {inst.quick_guide.how_it_sounds[lang]}
                  </p>
                </div>

                <div style={{ marginTop: 'auto', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  {inst.samples[0] ? (
                    <InstrumentAudioPreview
                      url={inst.samples[0].url}
                      labelPlay={t.instruments.listenBtn}
                      labelStop={t.instruments.stopBtn}
                      compact
                    />
                  ) : (
                    <span />
                  )}
                  <Link to={`/instruments/${inst.id}`} style={{ fontSize: 13.5, fontWeight: 500 }}>
                    {t.instruments.detailBtn}
                  </Link>
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
