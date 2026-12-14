import React from 'react';
import { Library, Music2 } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';

interface NavbarProps {
  onOpenCatalog: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({ onOpenCatalog }) => {
  const { lang, setLang, t } = useI18n();

  return (
    <header
      style={{
        position: 'sticky',
        top: 0,
        zIndex: 40,
        background: 'rgba(255, 253, 247, 0.94)',
        backdropFilter: 'blur(10px)',
        borderBottom: '1px solid var(--border)',
      }}
    >
      <div
        className="container"
        style={{
          height: 62,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span
            style={{
              width: 34,
              height: 34,
              borderRadius: 10,
              background: 'var(--gold-100)',
              border: '1px solid var(--gold-300)',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--gold-700)',
            }}
          >
            <Music2 size={19} />
          </span>
          <div style={{ display: 'flex', flexDirection: 'column', lineHeight: 1.15 }}>
            <span style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: 18 }}>
              {t.brand}
            </span>
            <span style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>{t.brandSub}</span>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button type="button" className="btn btn-sm" onClick={onOpenCatalog}>
            <Library size={15} color="var(--gold-700)" />
            <span>{t.nav.catalog}</span>
          </button>

          <div
            role="group"
            aria-label="Language switcher"
            style={{
              display: 'inline-flex',
              padding: 3,
              borderRadius: 9,
              background: 'var(--surface-alt)',
              border: '1px solid var(--border)',
            }}
          >
            {(['vi', 'en'] as const).map((code) => {
              const active = lang === code;
              return (
                <button
                  key={code}
                  type="button"
                  onClick={() => setLang(code)}
                  style={{
                    padding: '4px 9px',
                    borderRadius: 6,
                    border: 'none',
                    cursor: 'pointer',
                    fontSize: 12.5,
                    fontWeight: active ? 700 : 500,
                    background: active ? 'var(--gold-600)' : 'transparent',
                    color: active ? '#fff' : 'var(--ink-secondary)',
                  }}
                >
                  {code.toUpperCase()}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </header>
  );
};
