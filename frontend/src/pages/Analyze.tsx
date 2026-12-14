import React, { useEffect, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Activity, Disc3, Loader2, Mic, Upload } from 'lucide-react';
import { useI18n } from '../i18n/I18nContext';
import { analyzeAudioFile, analyzeBuiltInSample, fetchInstruments, fetchSamples } from '../lib/api';
import type { AnalysisResult, InstrumentProfile, SampleGroup } from '../lib/types';
import { WaveformPlayer } from '../components/WaveformPlayer';
import { LiveMicPanel } from '../components/input/LiveMicPanel';
import { SummaryCard } from '../components/SummaryCard';
import { RecognitionPanel } from '../components/RecognitionPanel';
import { NotesChordsPanel } from '../components/charts/NotesChordsPanel';
import { CoreFeaturesPanel } from '../components/charts/CoreFeaturesPanel';
import { SpectralPanel } from '../components/charts/SpectralPanel';
import { FeatureTable127 } from '../components/FeatureTable127';
import { midiPlayer } from '../lib/midiPlayer';

type SourceTab = 'upload' | 'mic' | 'sample';
type ResultTab = 'notes' | 'core' | 'spectral' | 'ml';
type AnalysisMode = 'auto' | 'mono' | 'poly';

interface Props {
  onOpenGlossary: () => void;
}

export const Analyze: React.FC<Props> = ({ onOpenGlossary }) => {
  const { lang, t } = useI18n();
  const [searchParams] = useSearchParams();

  const [sourceTab, setSourceTab] = useState<SourceTab>('upload');
  const [mode, setMode] = useState<AnalysisMode>('auto');
  const [resultTab, setResultTab] = useState<ResultTab>('notes');

  // Loaded audio state
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioFilename, setAudioFilename] = useState<string>('');
  const [activeSample, setActiveSample] = useState<{ clsId: string; filename: string } | null>(null);

  const [startS, setStartS] = useState(0);
  const [endS, setEndS] = useState(10);
  const [currentTime, setCurrentTime] = useState(0);
  const [seekTrigger, setSeekTrigger] = useState<{ sec: number; seq: number } | null>(null);

  // Catalogs
  const [sampleGroups, setSampleGroups] = useState<SampleGroup[]>([]);
  const [instruments, setInstruments] = useState<InstrumentProfile[]>([]);
  const [pickedCls, setPickedCls] = useState('dan_bau');
  const [pickedFile, setPickedFile] = useState('');

  // Analysis state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);

  const objectUrlRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const clearObjectUrl = () => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
  };

  useEffect(() => {
    fetchInstruments().then(setInstruments).catch(() => {});
    fetchSamples()
      .then((groups) => {
        setSampleGroups(groups);
        const qpCls = searchParams.get('cls');
        const qpFile = searchParams.get('file');
        const targetGroup = groups.find((g) => g.id === (qpCls || 'dan_bau')) || groups[0];
        if (targetGroup) {
          setPickedCls(targetGroup.id);
          const chosen =
            (qpFile && targetGroup.samples.find((s) => s.filename === qpFile)) || targetGroup.samples[0];
          if (chosen) {
            setPickedFile(chosen.filename);
            if (qpCls && qpFile) {
              setSourceTab('sample');
              loadSampleAndAnalyze(targetGroup.id, chosen.filename, chosen.url);
            }
          }
        }
      })
      .catch(() => {});

    return () => {
      midiPlayer.stop();
      clearObjectUrl();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadBlobSource = (blob: Blob, filename: string) => {
    midiPlayer.stop();
    clearObjectUrl();
    const url = URL.createObjectURL(blob);
    objectUrlRef.current = url;
    setAudioUrl(url);
    setAudioBlob(blob);
    setAudioFilename(filename);
    setActiveSample(null);
    setStartS(0);
    setEndS(10);
    setCurrentTime(0);
    setError(null);
    setResult(null);
  };

  const loadSampleSource = (clsId: string, filename: string, url: string) => {
    midiPlayer.stop();
    clearObjectUrl();
    setAudioUrl(url);
    setAudioBlob(null);
    setAudioFilename(filename);
    setActiveSample({ clsId, filename });
    setStartS(0);
    setEndS(10);
    setCurrentTime(0);
    setError(null);
    setResult(null);
  };

  const loadSampleAndAnalyze = async (clsId: string, filename: string, url: string) => {
    loadSampleSource(clsId, filename, url);
    setLoading(true);
    try {
      const res = await analyzeBuiltInSample(clsId, filename, { mode: 'auto', lang });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleRunAnalysis = async () => {
    if (!audioBlob && !activeSample) return;
    midiPlayer.stop();
    setLoading(true);
    setError(null);
    try {
      const dur = Math.max(0.2, Math.min(10, endS - startS));
      const res = activeSample
        ? await analyzeBuiltInSample(activeSample.clsId, activeSample.filename, {
            startS,
            durationS: dur,
            mode,
            lang,
          })
        : await analyzeAudioFile(audioBlob!, audioFilename || 'audio.wav', {
            startS,
            durationS: dur,
            mode,
            lang,
          });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleSeekFromChart = (sec: number) => {
    setCurrentTime(sec);
    setSeekTrigger((prev) => ({ sec, seq: (prev?.seq ?? 0) + 1 }));
  };

  const selectedGroup = sampleGroups.find((g) => g.id === pickedCls);

  return (
    <div className="page">
      <div className="container">
        <div style={{ marginBottom: 20 }}>
          <h1 className="display-title" style={{ fontSize: 30, marginBottom: 6 }}>
            {t.analyze.title}
          </h1>
          <p className="secondary" style={{ margin: 0, maxWidth: '72ch', fontSize: 14.8 }}>
            {t.analyze.subtitle}
          </p>
        </div>

        {/* Input Card */}
        <section className="card" style={{ padding: '20px 22px', marginBottom: 24, display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Source Selector Tabs */}
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {(
              [
                ['upload', t.analyze.srcUpload, Upload],
                ['mic', t.analyze.srcMic, Mic],
                ['sample', t.analyze.srcSample, Disc3],
              ] as const
            ).map(([key, label, Icon]) => (
              <button
                key={key}
                type="button"
                className={sourceTab === key ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
                onClick={() => setSourceTab(key)}
              >
                <Icon size={15} />
                <span>{label}</span>
              </button>
            ))}
          </div>

          {/* Source 1: File Upload */}
          {sourceTab === 'upload' && (
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const file = e.dataTransfer.files?.[0];
                if (file) loadBlobSource(file, file.name);
              }}
              onClick={() => fileInputRef.current?.click()}
              style={{
                border: '1.5px dashed var(--border-strong)',
                borderRadius: 12,
                background: 'var(--surface-alt)',
                padding: '24px 18px',
                textAlign: 'center',
                cursor: 'pointer',
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.mp3,.flac,.ogg,.m4a,audio/*"
                style={{ display: 'none' }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) loadBlobSource(file, file.name);
                }}
              />
              <Upload size={24} color="var(--gold-700)" style={{ marginBottom: 6 }} />
              <div style={{ fontWeight: 600, fontSize: 15 }}>{t.analyze.dropHint}</div>
              <div className="muted" style={{ fontSize: 13, marginTop: 4 }}>
                {t.analyze.dropSub}
              </div>
              {audioFilename && !activeSample && (
                <div style={{ marginTop: 10 }}>
                  <span className="pill pill-gold">
                    {t.analyze.selectedFile}: {audioFilename}
                  </span>
                </div>
              )}
            </div>
          )}

          {/* Source 2: Live Mic Tuner & Recorder */}
          {sourceTab === 'mic' && (
            <LiveMicPanel
              maxSeconds={10}
              onRecorded={(wavBlob, fname) => {
                loadBlobSource(wavBlob, fname);
              }}
            />
          )}

          {/* Source 3: Built-in Dataset Samples */}
          {sourceTab === 'sample' && (
            <div
              className="card-warm"
              style={{
                padding: '14px 16px',
                display: 'flex',
                flexWrap: 'wrap',
                gap: 12,
                alignItems: 'flex-end',
              }}
            >
              <label style={{ display: 'flex', flexDirection: 'column', gap: 5, minWidth: 200, flex: 1 }}>
                <span style={{ fontSize: 13, fontWeight: 500 }}>{t.analyze.sampleClass}</span>
                <select
                  value={pickedCls}
                  onChange={(e) => {
                    const cls = e.target.value;
                    setPickedCls(cls);
                    const grp = sampleGroups.find((g) => g.id === cls);
                    if (grp?.samples[0]) {
                      setPickedFile(grp.samples[0].filename);
                    }
                  }}
                  style={{
                    padding: '8px 10px',
                    borderRadius: 8,
                    border: '1px solid var(--border-strong)',
                    background: '#fff',
                  }}
                >
                  {sampleGroups.map((g) => (
                    <option key={g.id} value={g.id}>
                      {g.name[lang]}
                    </option>
                  ))}
                </select>
              </label>

              <label style={{ display: 'flex', flexDirection: 'column', gap: 5, minWidth: 220, flex: 1.4 }}>
                <span style={{ fontSize: 13, fontWeight: 500 }}>{t.analyze.sampleClip}</span>
                <select
                  value={pickedFile}
                  onChange={(e) => setPickedFile(e.target.value)}
                  style={{
                    padding: '8px 10px',
                    borderRadius: 8,
                    border: '1px solid var(--border-strong)',
                    background: '#fff',
                  }}
                >
                  {(selectedGroup?.samples ?? []).map((s, idx) => (
                    <option key={s.filename} value={s.filename}>
                      #{idx + 1} — {s.filename}
                    </option>
                  ))}
                </select>
              </label>

              <button
                type="button"
                className="btn btn-soft"
                onClick={() => {
                  const found = selectedGroup?.samples.find((s) => s.filename === pickedFile);
                  if (found) loadSampleSource(pickedCls, found.filename, found.url);
                }}
              >
                {t.analyze.sampleLoad}
              </button>
            </div>
          )}

          {/* Waveform + <= 10s Region Picker */}
          {audioUrl && (
            <WaveformPlayer
              audioUrl={audioUrl}
              maxSeconds={10}
              startS={startS}
              endS={endS}
              onReadyDuration={(dur) => setEndS(Math.min(10, dur))}
              onRangeChange={(s, e) => {
                setStartS(s);
                setEndS(e);
              }}
              onTimeUpdate={setCurrentTime}
              seekTrigger={seekTrigger}
            />
          )}

          {/* Analysis Mode & Run Button */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 14,
              paddingTop: 10,
              borderTop: '1px solid var(--border)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 13.8, fontWeight: 500, color: 'var(--ink-secondary)' }}>
                {t.analyze.modeLabel}
              </span>
              {(
                [
                  ['auto', t.analyze.modeAuto],
                  ['mono', t.analyze.modeMono],
                  ['poly', t.analyze.modePoly],
                ] as [AnalysisMode, string][]
              ).map(([mVal, mLabel]) => (
                <label
                  key={mVal}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 5,
                    cursor: 'pointer',
                    fontSize: 13.8,
                    padding: '4px 10px',
                    borderRadius: 8,
                    background: mode === mVal ? 'var(--gold-100)' : 'transparent',
                    border: mode === mVal ? '1px solid var(--gold-300)' : '1px solid transparent',
                  }}
                >
                  <input
                    type="radio"
                    name="analysis_mode"
                    checked={mode === mVal}
                    onChange={() => setMode(mVal)}
                  />
                  <span>{mLabel}</span>
                </label>
              ))}
            </div>

            <button
              type="button"
              className="btn btn-primary"
              onClick={handleRunAnalysis}
              disabled={loading || (!audioBlob && !activeSample)}
              style={{ padding: '11px 22px' }}
            >
              {loading ? <Loader2 size={17} className="spin" /> : <Activity size={17} />}
              <span>{loading ? t.analyze.running : t.analyze.runBtn}</span>
            </button>
          </div>

          {error && <div className="banner-err">{error}</div>}
        </section>

        {/* Results Dashboard: Clean Left Rail + 4 Uncluttered Tabs */}
        {result && (
          <section
            style={{
              display: 'grid',
              gridTemplateColumns: 'minmax(270px, 310px) minmax(0, 1fr)',
              gap: 20,
              alignItems: 'start',
            }}
            className="analyze-grid"
          >
            <aside style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <SummaryCard result={result} onOpenGlossary={onOpenGlossary} />
              <RecognitionPanel
                recognition={result.recognition}
                instruments={instruments}
                durationS={result.audio.analyzed_duration_s}
              />
            </aside>

            <main className="card" style={{ padding: '18px 20px', minWidth: 0 }}>
              {/* 4 Clean Tabs */}
              <div
                role="tablist"
                style={{
                  display: 'flex',
                  gap: 6,
                  flexWrap: 'wrap',
                  paddingBottom: 14,
                  marginBottom: 18,
                  borderBottom: '1px solid var(--border)',
                }}
              >
                {(
                  [
                    ['notes', t.analyze.tabNotes],
                    ['core', t.analyze.tabCore],
                    ['spectral', t.analyze.tabSpectral],
                    ['ml', t.analyze.tabML],
                  ] as [ResultTab, string][]
                ).map(([tabKey, tabLabel]) => (
                  <button
                    key={tabKey}
                    role="tab"
                    type="button"
                    aria-selected={resultTab === tabKey}
                    className={resultTab === tabKey ? 'btn btn-primary btn-sm' : 'btn btn-sm'}
                    onClick={() => setResultTab(tabKey)}
                  >
                    {tabLabel}
                  </button>
                ))}
              </div>

              {resultTab === 'notes' && (
                <NotesChordsPanel
                  result={result}
                  currentTime={currentTime}
                  onSeek={handleSeekFromChart}
                  onMidiTime={setCurrentTime}
                />
              )}
              {resultTab === 'core' && (
                <CoreFeaturesPanel
                  result={result}
                  currentTime={currentTime}
                  onSeek={handleSeekFromChart}
                />
              )}
              {resultTab === 'spectral' && (
                <SpectralPanel
                  result={result}
                  currentTime={currentTime}
                  onSeek={handleSeekFromChart}
                />
              )}
              {resultTab === 'ml' && <FeatureTable127 windows={result.l2_windows} />}
            </main>
          </section>
        )}
      </div>

      <style>{`
        .spin { animation: spin 0.9s linear infinite; }
        @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
        @media (max-width: 960px) {
          .analyze-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>
    </div>
  );
};
