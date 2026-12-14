import React, { useEffect, useRef, useState } from 'react';
import { Loader2, Mic, Sparkles, Upload } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import { fetchSamples, recognizeAudioFile, recognizeBuiltInSample } from '../lib/api';
import { sliceAudioBufferToCompactWav } from '../lib/audioTrim';
import type { InstrumentProfile, RecognizeResponse, SampleGroup } from '../lib/types';
import { WaveformPlayer } from '../components/WaveformPlayer';
import { LiveMicPanel } from '../components/input/LiveMicPanel';
import { DetectedInstrumentsSection } from '../components/DetectedInstrumentsSection';

type InputTab = 'upload' | 'mic';

interface Props {
  instruments: InstrumentProfile[];
  onSelectInstrument: (id: string) => void;
  externalSample?: { clsId: string; filename: string; url: string; seq: number } | null;
}

function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const OnePageStudio: React.FC<Props> = ({
  instruments,
  onSelectInstrument,
  externalSample,
}) => {
  const { lang, t } = useI18n();

  const [inputTab, setInputTab] = useState<InputTab>('upload');
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioFilename, setAudioFilename] = useState('');
  const [decodedBuffer, setDecodedBuffer] = useState<AudioBuffer | null>(null);
  const [activeSample, setActiveSample] = useState<{ clsId: string; filename: string } | null>(null);

  const [startS, setStartS] = useState(0);
  const [endS, setEndS] = useState(10);
  const [uploadStats, setUploadStats] = useState<string | null>(null);

  // Quick sample picker
  const [sampleGroups, setSampleGroups] = useState<SampleGroup[]>([]);
  const [pickedCls, setPickedCls] = useState('dan_bau');

  // Recognition result
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<RecognizeResponse | null>(null);

  const objectUrlRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const clearObjectUrl = () => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
  };

  useEffect(() => {
    fetchSamples()
      .then((groups) => {
        setSampleGroups(groups);
        if (groups.length > 0 && !groups.some((g) => g.id === pickedCls)) {
          setPickedCls(groups[0].id);
        }
      })
      .catch(() => {});
    return () => clearObjectUrl();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!externalSample) return;
    loadSample(externalSample.clsId, externalSample.filename, externalSample.url);
    setInputTab('upload');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalSample]);

  const loadBlob = (blob: Blob, filename: string) => {
    clearObjectUrl();
    const url = URL.createObjectURL(blob);
    objectUrlRef.current = url;
    setAudioUrl(url);
    setAudioBlob(blob);
    setAudioFilename(filename);
    setDecodedBuffer(null);
    setActiveSample(null);
    setStartS(0);
    setEndS(10);
    setUploadStats(null);
    setError(null);
    setResponse(null);
  };

  const loadSample = (clsId: string, filename: string, url: string) => {
    clearObjectUrl();
    setAudioUrl(url);
    setAudioBlob(null);
    setAudioFilename(filename);
    setDecodedBuffer(null);
    setActiveSample({ clsId, filename });
    setStartS(0);
    setEndS(10);
    setUploadStats(null);
    setError(null);
    setResponse(null);
  };

  const handleRecognize = async () => {
    if (!audioBlob && !activeSample) return;
    setLoading(true);
    setError(null);
    setUploadStats(null);
    try {
      const dur = Math.max(0.2, Math.min(10, endS - startS));
      let res: RecognizeResponse;

      if (activeSample) {
        res = await recognizeBuiltInSample(activeSample.clsId, activeSample.filename, {
          startS,
          durationS: dur,
          lang,
        });
      } else if (decodedBuffer) {
        // Optimize upload: slice ONLY the selected <= 10s audio segment as 22.05 kHz mono WAV (~440 KB max!)
        const compactWav = await sliceAudioBufferToCompactWav(decodedBuffer, startS, endS);
        const origSize = audioBlob!.size;
        if (origSize > compactWav.size * 1.3) {
          setUploadStats(`${formatSize(origSize)} → ${formatSize(compactWav.size)}`);
        }
        const baseName = (audioFilename || 'clip').replace(/\.[^.]+$/, '') + '.wav';
        res = await recognizeAudioFile(compactWav, baseName, {
          startS: 0,
          durationS: dur,
          lang,
        });
      } else {
        // Fallback for video/audio containers the browser couldn't decode directly: upload and extract on server
        res = await recognizeAudioFile(audioBlob!, audioFilename || 'media.mp4', {
          startS,
          durationS: dur,
          lang,
        });
      }
      setResponse(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleQuickLoadSample = () => {
    const grp = sampleGroups.find((g) => g.id === pickedCls);
    const clip = grp?.samples[0];
    if (grp && clip) {
      loadSample(grp.id, clip.filename, clip.url);
    }
  };

  return (
    <main className="page staff-lines" style={{ backgroundPosition: 'center 22px' }}>
      <div className="container" style={{ maxWidth: 840, display: 'flex', flexDirection: 'column', gap: 22 }}>
        <div style={{ textAlign: 'center', paddingTop: 6 }}>
          <h1 className="display-title" style={{ fontSize: 'clamp(28px, 4.2vw, 40px)', marginBottom: 10 }}>
            {t.studio.title}
          </h1>
          <p className="secondary" style={{ margin: '0 auto', maxWidth: '58ch', fontSize: 15 }}>
            {t.studio.subtitle}
          </p>
        </div>

        {/* Direct Input Card */}
        <section
          className="card"
          style={{
            padding: '22px 24px',
            display: 'flex',
            flexDirection: 'column',
            gap: 18,
            boxShadow: 'var(--shadow-md)',
          }}
        >
          {/* Two Clear Primary Sources: Upload | Live Mic */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 8,
              padding: 4,
              borderRadius: 12,
              background: 'var(--surface-alt)',
              border: '1px solid var(--border)',
            }}
          >
            {(
              [
                ['upload', t.studio.tabUpload, Upload],
                ['mic', t.studio.tabMic, Mic],
              ] as const
            ).map(([key, label, Icon]) => {
              const active = inputTab === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setInputTab(key)}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 8,
                    padding: '10px 14px',
                    borderRadius: 9,
                    border: 'none',
                    cursor: 'pointer',
                    fontWeight: active ? 600 : 500,
                    background: active ? '#ffffff' : 'transparent',
                    color: active ? 'var(--gold-700)' : 'var(--ink-secondary)',
                    boxShadow: active ? 'var(--shadow-sm)' : 'none',
                  }}
                >
                  <Icon size={16} />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>

          {/* Upload Area (Accepts ANY audio or video container) */}
          {inputTab === 'upload' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  const file = e.dataTransfer.files?.[0];
                  if (file) loadBlob(file, file.name);
                }}
                onClick={() => fileInputRef.current?.click()}
                style={{
                  border: '1.5px dashed var(--border-strong)',
                  borderRadius: 14,
                  background: 'var(--surface-alt)',
                  padding: '28px 18px',
                  textAlign: 'center',
                  cursor: 'pointer',
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="audio/*,video/*,.wav,.mp3,.m4a,.flac,.ogg,.aac,.opus,.mp4,.mov,.mkv,.webm"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) loadBlob(file, file.name);
                  }}
                />
                <Upload size={26} color="var(--gold-700)" style={{ marginBottom: 8 }} />
                <div style={{ fontWeight: 600, fontSize: 15.5 }}>{t.studio.dropHint}</div>
                <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                  {t.studio.dropSub}
                </div>
                {audioFilename && (
                  <div style={{ marginTop: 10, display: 'flex', justifyContent: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <span className="pill pill-gold">
                      {t.studio.selectedFile}: {audioFilename}
                      {audioBlob ? ` (${formatSize(audioBlob.size)})` : ''}
                    </span>
                    {uploadStats && (
                      <span className="pill pill-teal">
                        {t.studio.optimizedBadge}: {uploadStats}
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* Subtle built-in sample helper */}
              {sampleGroups.length > 0 && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    flexWrap: 'wrap',
                    gap: 8,
                    fontSize: 13.5,
                    color: 'var(--ink-muted)',
                  }}
                >
                  <span>{t.studio.trySamplePrompt}</span>
                  <select
                    value={pickedCls}
                    onChange={(e) => setPickedCls(e.target.value)}
                    style={{
                      padding: '5px 10px',
                      borderRadius: 8,
                      border: '1px solid var(--border-strong)',
                      background: '#fff',
                      color: 'var(--ink)',
                      fontSize: 13.5,
                    }}
                  >
                    {sampleGroups.map((g) => (
                      <option key={g.id} value={g.id}>
                        {g.name[lang]}
                      </option>
                    ))}
                  </select>
                  <button type="button" className="btn btn-soft btn-sm" onClick={handleQuickLoadSample}>
                    {t.studio.loadSampleBtn}
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Live Mic Area */}
          {inputTab === 'mic' && (
            <LiveMicPanel
              maxSeconds={10}
              onRecorded={(wavBlob, fname) => loadBlob(wavBlob, fname)}
            />
          )}

          {/* Waveform + Automatic 10s Trim Bar (only appears if audio > 10s) */}
          {audioUrl && (
            <WaveformPlayer
              audioUrl={audioUrl}
              maxSeconds={10}
              startS={startS}
              endS={endS}
              onReadyDuration={(dur, buf) => {
                setEndS(Math.round(Math.min(10, dur) * 10) / 10);
                setDecodedBuffer(buf);
              }}
              onRangeChange={(s, e) => {
                setStartS(s);
                setEndS(e);
              }}
              onDecodeError={() => setDecodedBuffer(null)}
            />
          )}

          {error && <div className="banner-err">{error}</div>}

          {/* Single Clear CTA */}
          <div style={{ display: 'flex', justifyContent: 'center', paddingTop: 4 }}>
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleRecognize}
              disabled={loading || (!audioBlob && !activeSample)}
              style={{ padding: '12px 28px', fontSize: 15.5, minWidth: 220 }}
            >
              {loading ? <Loader2 size={18} className="spin" /> : <Sparkles size={18} />}
              <span>{loading ? t.studio.running : t.studio.runBtn}</span>
            </button>
          </div>
        </section>

        {/* Results: ONLY detected instruments (click any card -> InstrumentModal) */}
        {response && (
          <DetectedInstrumentsSection
            recognition={response.recognition}
            instruments={instruments}
            onSelectInstrument={onSelectInstrument}
          />
        )}
      </div>

      <style>{`
        .spin { animation: spin 0.9s linear infinite; }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
      `}</style>
    </main>
  );
};
