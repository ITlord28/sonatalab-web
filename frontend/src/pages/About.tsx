import React from 'react';
import { useI18n } from '../i18n/I18nContext';

export const About: React.FC = () => {
  const { t } = useI18n();

  return (
    <div className="page">
      <div className="container" style={{ maxWidth: 940 }}>
        <h1 className="display-title" style={{ fontSize: 32, marginBottom: 10 }}>
          {t.about.title}
        </h1>
        <p className="secondary" style={{ marginTop: 0, marginBottom: 32, maxWidth: '68ch', fontSize: 15.5 }}>
          {t.about.subtitle}
        </p>

        <h2 className="section-title" style={{ marginBottom: 16 }}>
          {t.about.archTitle}
        </h2>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
            gap: 16,
            marginBottom: 36,
          }}
        >
          {t.about.archSteps.map((step) => (
            <div key={step.title} className="card" style={{ padding: '18px 20px' }}>
              <div style={{ fontWeight: 600, color: 'var(--gold-700)', marginBottom: 6 }}>{step.title}</div>
              <p className="secondary" style={{ margin: 0, fontSize: 14, lineHeight: 1.6 }}>
                {step.body}
              </p>
            </div>
          ))}
        </div>

        <h2 className="section-title" style={{ marginBottom: 16 }}>
          {t.about.teamTitle}
        </h2>
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: 14,
          }}
        >
          {t.about.team.map((m) => (
            <div key={m.name} className="card-warm" style={{ padding: '16px 18px' }}>
              <div style={{ fontWeight: 600, fontSize: 15.5, marginBottom: 4 }}>{m.name}</div>
              <div className="secondary" style={{ fontSize: 13.5 }}>
                {m.role}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
