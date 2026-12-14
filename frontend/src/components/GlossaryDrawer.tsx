import React from 'react';
import { X, BookOpen } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

interface Props {
  open: boolean;
  onClose: () => void;
}

export const GlossaryDrawer: React.FC<Props> = ({ open, onClose }) => {
  const { t } = useI18n();
  if (!open) return null;

  return (
    <div
      onClick={onClose}
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 60,
        background: 'rgba(39, 32, 20, 0.34)',
        display: 'flex',
        justifyContent: 'flex-end',
      }}
    >
      <aside
        onClick={(e) => e.stopPropagation()}
        style={{
          width: 'min(440px, 94vw)',
          height: '100%',
          background: 'var(--bg)',
          borderLeft: '1px solid var(--border-strong)',
          padding: 24,
          overflowY: 'auto',
          boxShadow: '-8px 0 32px rgba(60, 40, 10, 0.12)',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookOpen size={20} color="var(--gold-700)" />
            <h2 style={{ margin: 0, fontFamily: 'var(--font-display)', fontSize: 21 }}>{t.glossary.title}</h2>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label={t.glossary.close}>
            <X size={16} />
          </button>
        </div>

        <p className="secondary" style={{ marginTop: 0, marginBottom: 20, fontSize: 14 }}>
          {t.glossary.subtitle}
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {t.glossary.items.map((item) => (
            <div key={item.term} className="card" style={{ padding: '14px 16px' }}>
              <div style={{ fontWeight: 600, color: 'var(--gold-700)', marginBottom: 4 }}>{item.term}</div>
              <div style={{ fontSize: 14, color: 'var(--ink-secondary)', lineHeight: 1.55 }}>{item.desc}</div>
            </div>
          ))}
        </div>
      </aside>
    </div>
  );
};
