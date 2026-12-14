import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import { fetchInstruments } from '../lib/api';
import type { InstrumentProfile } from '../lib/types';
import { InstrumentAudioPreview, stopGlobalPreview } from '../components/InstrumentAudioPreview';

type RegionFilter = 'all' | 'vietnam' | 'east_asia' | 'western';
type FamilyFilter = 'all' | InstrumentProfile['family'];

export const Instruments: React.FC = () => {
  const { lang, t } = useI18n();
  const [list, setList] = useState<InstrumentProfile[]>([]);
  const [loading, setLoading] = useState(true);
  const [region, setRegion] = useState<RegionFilter>('all');
  const [family, setFamily] = useState<FamilyFilter>('all');

  useEffect(() => {
    fetchInstruments()
      .then(setList)
      .finally(() => setLoading(false));
    return () => stopGlobalPreview();
  }, []);

  const filtered = useMemo(
    () =>
      list.filter(
        (inst) =>
          (region === 'all' || inst.region_group === region) &&
          (family === 'all' || inst.family === family)
      ),
    [list, region, family]
  );

  return (
    <div className="page">
      <div className="container">
        <div style={{ marginBottom: 24 }}>
          <h1 className="display-title" style={{ fontSize: 32, marginBottom: 8 }}>
            {t.instruments.title}
          </h1>
          <p className="secondary" style={{ margin: 0, maxWidth: '68ch' }}>
            {t.instruments.subtitle}
          </p>
        </div>

        {/* Clean Filters */}
        <div
          className="card-warm"
          style={{
            padding: '12px 16px',
            marginBottom: 24,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(
              [
                ['all', t.instruments.filterAll],
                ['vietnam', t.instruments.filterVietnam],
                ['east_asia', t.instruments.filterEastAsia],
                ['western', t.instruments.filterWestern],
              ] as [RegionFilter, string][]
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                className={region === val ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
                onClick={() => setRegion(val)}
              >
                {label}
              </button>
            ))}
          </div>

          <select
            value={family}
            onChange={(e) => setFamily(e.target.value as FamilyFilter)}
            style={{
              padding: '6px 12px',
              borderRadius: 8,
              border: '1px solid var(--border-strong)',
              background: 'var(--surface)',
              color: 'var(--ink)',
              fontSize: 13.5,
            }}
          >
            <option value="all">{t.instruments.familyAll}</option>
            {(Object.keys(t.instruments.families) as InstrumentProfile['family'][]).map((fam) => (
              <option key={fam} value={fam}>
                {t.instruments.families[fam]}
              </option>
            ))}
          </select>
        </div>

        {loading ? (
          <p className="muted">Loading...</p>
        ) : (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(310px, 1fr))',
              gap: 20,
            }}
          >
            {filtered.map((inst) => (
              <article
                key={inst.id}
                className="card"
                style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}
              >
                <Link
                  to={`/instruments/${inst.id}`}
                  style={{ display: 'block', background: 'var(--surface-alt)', position: 'relative' }}
                >
                  <img
                    src={inst.image_url}
                    alt={inst.name[lang]}
                    loading="lazy"
                    style={{ width: '100%', height: 205, objectFit: 'cover', display: 'block' }}
                  />
                </Link>

                <div style={{ padding: '18px 20px', display: 'flex', flexDirection: 'column', gap: 10, flex: 1 }}>
                  <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8 }}>
                    <div>
                      <Link
                        to={`/instruments/${inst.id}`}
                        style={{ fontSize: 17, fontWeight: 600, color: 'var(--ink)', textDecoration: 'none' }}
                      >
                        {inst.name[lang]}
                      </Link>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 6 }}>
                        <span className="pill">{t.instruments.families[inst.family]}</span>
                        <span className="pill pill-gold">{t.instruments.playMode[inst.play_mode]}</span>
                        <span className="pill">{inst.pitch_range_label}</span>
                      </div>
                    </div>
                  </div>

                  <p className="secondary" style={{ margin: '2px 0 0', fontSize: 13.8, lineHeight: 1.55 }}>
                    {inst.quick_guide.how_it_sounds[lang]}
                  </p>

                  <div
                    style={{
                      marginTop: 'auto',
                      paddingTop: 10,
                      borderTop: '1px solid var(--border)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                    }}
                  >
                    <div style={{ display: 'flex', gap: 6 }}>
                      {inst.samples[0] && (
                        <InstrumentAudioPreview
                          url={inst.samples[0].url}
                          labelPlay={t.instruments.listenBtn}
                          labelStop={t.instruments.stopBtn}
                          compact
                        />
                      )}
                      {inst.samples[0] && (
                        <Link
                          to={`/analyze?cls=${encodeURIComponent(inst.id)}&file=${encodeURIComponent(inst.samples[0].filename)}`}
                          className="btn btn-sm"
                          style={{ textDecoration: 'none', padding: '5px 10px' }}
                          title={t.instruments.analyzeSampleBtn}
                        >
                          <Activity size={13} color="var(--gold-700)" />
                        </Link>
                      )}
                    </div>
                    <Link to={`/instruments/${inst.id}`} style={{ fontSize: 13.8, fontWeight: 600 }}>
                      {t.instruments.detailBtn}
                    </Link>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
