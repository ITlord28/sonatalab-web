import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import type { InstrumentProfile } from '../lib/types';
import { InstrumentAudioPreview, stopGlobalPreview } from './InstrumentAudioPreview';

interface Props {
  open: boolean;
  instruments: InstrumentProfile[];
  onClose: () => void;
  onSelectInstrument: (id: string) => void;
}

type Region = 'all' | 'vietnam' | 'east_asia' | 'western';

export const CatalogModal: React.FC<Props> = ({ open, instruments, onClose, onSelectInstrument }) => {
  const { lang, t } = useI18n();
  const [region, setRegion] = useState<Region>('all');

  useEffect(() => {
    if (!open) return;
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
  }, [open, onClose]);

  if (!open) return null;

  const filtered = instruments.filter((i) => region === 'all' || i.region_group === region);

  return (
    <div
      role="dialog"
      aria-modal="true"
      onClick={() => {
        stopGlobalPreview();
        onClose();
      }}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 60,
        background: 'rgba(39, 32, 20, 0.42)',
        backdropFilter: 'blur(4px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 16,
      }}
    >
      <div
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 'min(920px, 100%)',
          maxHeight: '88vh',
          overflowY: 'auto',
          background: 'var(--bg)',
          border: '1px solid var(--border-strong)',
          borderRadius: 18,
          padding: '22px 24px 26px',
          boxShadow: '0 24px 60px rgba(39, 32, 20, 0.24)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
          <div>
            <h2 className="display-title" style={{ fontSize: 24, marginBottom: 4 }}>
              {t.modal.catalogTitle}
            </h2>
            <p className="muted" style={{ margin: 0, fontSize: 13.8 }}>
              {t.modal.catalogSub}
            </p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            aria-label={t.modal.close}
            onClick={() => {
              stopGlobalPreview();
              onClose();
            }}
          >
            <X size={16} />
          </button>
        </div>

        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 18 }}>
          {(
            [
              ['all', t.modal.filterAll],
              ['vietnam', t.modal.filterVietnam],
              ['east_asia', t.modal.filterEastAsia],
              ['western', t.modal.filterWestern],
            ] as [Region, string][]
          ).map(([val, lbl]) => (
            <button
              key={val}
              type="button"
              className={region === val ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
              onClick={() => setRegion(val)}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(215px, 1fr))',
            gap: 14,
          }}
        >
          {filtered.map((inst) => (
            <div
              key={inst.id}
              onClick={() => {
                stopGlobalPreview();
                onClose();
                onSelectInstrument(inst.id);
              }}
              className="card"
              style={{ overflow: 'hidden', cursor: 'pointer', display: 'flex', flexDirection: 'column' }}
            >
              <img
                src={inst.image_url}
                alt={inst.name[lang]}
                loading="lazy"
                style={{ width: '100%', height: 126, objectFit: 'cover', display: 'block', background: 'var(--surface-alt)' }}
              />
              <div style={{ padding: '12px 14px', display: 'flex', flexDirection: 'column', gap: 8, flex: 1 }}>
                <div style={{ fontWeight: 600, fontSize: 14.5, color: 'var(--ink)' }}>{inst.name[lang]}</div>
                <div className="muted" style={{ fontSize: 12.5 }}>{t.modal.families[inst.family]}</div>
                <div style={{ marginTop: 'auto', paddingTop: 4 }}>
                  {inst.samples[0] && (
                    <InstrumentAudioPreview
                      url={inst.samples[0].url}
                      labelPlay={t.modal.listen}
                      labelStop={t.modal.stop}
                      compact
                    />
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
