import React, { useState } from 'react';
import { BarChart3, ChevronDown, ChevronUp, Info, Play } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import type { InstrumentMeter, InstrumentProfile } from '../lib/types';

interface Props {
  allScores: InstrumentMeter[];
  instruments: InstrumentProfile[];
  clipDurationS?: number;
  clipOffsetS?: number;
  onSelectInstrument: (id: string) => void;
  onSeekToTime?: (absSec: number) => void;
}

const FAMILY_DOT_COLORS: Record<InstrumentProfile['family'], string> = {
  plucked_string: '#b58208',
  bowed_string: '#a4532a',
  woodwind: '#2d6f73',
  brass: '#c27803',
  keyboard: '#4f46e5',
};

function fmtMMSS(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

export const ConfidenceMeterSection: React.FC<Props> = ({
  allScores,
  instruments,
  clipDurationS = 0,
  clipOffsetS = 0,
  onSelectInstrument,
  onSeekToTime,
}) => {
  const { lang, t } = useI18n();
  const [showAll, setShowAll] = useState(false);

  if (!allScores || allScores.length === 0) return null;

  const isDebug =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('debug') === '1';

  const isLongClip = clipDurationS > 10.05;
  const instMap = new Map(instruments.map((inst) => [inst.id, inst]));
  const detectedCount = allScores.filter((s) => s.detected).length;
  const defaultLimit = Math.max(detectedCount, 5);
  const canToggle = allScores.length > defaultLimit;
  const visibleScores = showAll || !canToggle ? allScores : allScores.slice(0, defaultLimit);

  return (
    <section
      className="card"
      aria-label={t.studio.meterTitle}
      style={{
        padding: '22px 26px',
        display: 'flex',
        flexDirection: 'column',
        gap: 14,
      }}
    >
      <div>
        <h2
          className="section-title"
          style={{
            fontSize: 20,
            marginBottom: 4,
            display: 'flex',
            alignItems: 'center',
            gap: 8,
          }}
        >
          <BarChart3 size={19} color="var(--gold-700)" />
          <span>{t.studio.meterTitle}</span>
        </h2>
        <p className="muted" style={{ margin: 0, fontSize: 13.5 }}>
          {t.studio.meterSub}
        </p>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        {visibleScores.map((item) => {
          const prof = instMap.get(item.label);
          const displayName = prof ? prof.name[lang] : item.label;
          const dotColor = prof ? FAMILY_DOT_COLORS[prof.family] : 'var(--gold-600)';
          const pct = Math.max(0, Math.min(100, Math.round(item.score * 100)));
          const thrPct = Math.max(0, Math.min(100, Math.round(item.threshold * 100)));
          const peakPct = Math.max(0, Math.min(100, Math.round(item.max_prob * 100)));
          const activeWin = item.active_windows ?? 0;
          const hasLocalPeak =
            isLongClip &&
            item.peak_time_s != null &&
            activeWin >= 2 &&
            item.max_prob >= item.threshold + 0.1;
          const absPeakS = hasLocalPeak ? clipOffsetS + (item.peak_time_s ?? 0) : 0;

          return (
            <div
              key={item.label}
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: 2,
                padding: '4px 8px',
                margin: '0 -8px',
                borderRadius: 10,
                transition: 'background-color 0.14s ease',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.backgroundColor = 'var(--gold-50)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.backgroundColor = 'transparent';
              }}
            >
              <button
                type="button"
                onClick={() => prof && onSelectInstrument(prof.id)}
                style={{
                  display: 'grid',
                  gridTemplateColumns: isDebug
                    ? 'minmax(115px, 175px) minmax(0, 1fr) 92px'
                    : 'minmax(115px, 175px) minmax(0, 1fr) 52px',
                  gap: 12,
                  alignItems: 'center',
                  padding: '2px 0',
                  border: 'none',
                  background: 'transparent',
                  cursor: prof ? 'pointer' : 'default',
                  textAlign: 'left',
                  width: '100%',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                  <span
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: '50%',
                      backgroundColor: item.detected ? dotColor : '#c7bda8',
                      flexShrink: 0,
                    }}
                  />
                  <span
                    style={{
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                      fontSize: 13.8,
                      fontWeight: item.detected ? 600 : 400,
                      color: item.detected ? 'var(--ink)' : 'var(--ink-muted)',
                    }}
                  >
                    {displayName}
                  </span>
                </div>

                <div
                  style={{
                    position: 'relative',
                    height: 14,
                    borderRadius: 6,
                    background: 'var(--surface-alt)',
                    border: '1px solid var(--border)',
                    overflow: 'visible',
                  }}
                >
                  <div
                    style={{
                      width: `${pct}%`,
                      height: '100%',
                      borderRadius: 5,
                      background: item.detected
                        ? 'linear-gradient(90deg, var(--gold-400), var(--gold-600))'
                        : '#d6cfc0',
                      transition: 'width 240ms ease',
                    }}
                  />
                  <div
                    title={`${t.studio.meterThresholdTip}: ${thrPct}%`}
                    style={{
                      position: 'absolute',
                      left: `${thrPct}%`,
                      top: -3,
                      bottom: -3,
                      width: 2,
                      borderRadius: 1,
                      background: '#272014',
                      boxShadow: '0 0 0 1px rgba(255, 255, 255, 0.75)',
                      opacity: 0.78,
                    }}
                  />
                </div>

                <div
                  style={{
                    textAlign: 'right',
                    fontFamily: 'var(--font-mono)',
                    fontSize: 13.5,
                    fontWeight: item.detected ? 700 : 400,
                    color: item.detected ? 'var(--gold-700)' : 'var(--ink-muted)',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {pct}%
                  {isDebug && item.total_models ? (
                    <span style={{ fontSize: 11, marginLeft: 5, color: 'var(--ink-muted)', fontWeight: 500 }}>
                      ({item.models_agree ?? 0}/{item.total_models})
                    </span>
                  ) : null}
                </div>
              </button>

              {hasLocalPeak && (
                <div style={{ display: 'flex', justifyContent: 'flex-start', paddingLeft: 16 }}>
                  <button
                    type="button"
                    onClick={() => onSeekToTime?.(absPeakS)}
                    title={t.studio.meterPeakTip.replace('{count}', String(activeWin))}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 4,
                      padding: '1px 8px',
                      borderRadius: 99,
                      border: '1px solid var(--gold-300)',
                      background: item.detected ? '#fffdf7' : '#ffffff',
                      color: 'var(--gold-700)',
                      fontSize: 11.5,
                      fontWeight: 500,
                      cursor: onSeekToTime ? 'pointer' : 'default',
                      fontFamily: 'var(--font-mono)',
                    }}
                  >
                    <Play size={10} fill="currentColor" />
                    <span>
                      {t.studio.meterPeakChip
                        .replace('{pct}', String(peakPct))
                        .replace('{time}', fmtMMSS(absPeakS))}
                    </span>
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {canToggle && (
        <div style={{ display: 'flex', justifyContent: 'center', paddingTop: 2 }}>
          <button
            type="button"
            className="btn btn-soft btn-sm"
            onClick={() => setShowAll((v) => !v)}
          >
            {showAll ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            <span>{showAll ? t.studio.meterCollapse : t.studio.meterExpandAll}</span>
          </button>
        </div>
      )}

      {/* Honest closed-set & acoustic-domain scope notice */}
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          gap: 7,
          marginTop: 2,
          paddingTop: 10,
          borderTop: '1px dashed var(--border)',
          fontSize: 12,
          lineHeight: 1.55,
          color: 'var(--ink-muted)',
        }}
      >
        <Info size={14} style={{ flexShrink: 0, marginTop: 2 }} />
        <span>{t.studio.meterScopeNotice}</span>
      </div>
    </section>
  );
};
