export interface LocalizedText {
  vi: string;
  en: string;
}

export interface LocalizedList {
  vi: string[];
  en: string[];
}

export interface SourceCitation {
  title: string;
  url: string | null;
}

export interface SampleClip {
  filename: string;
  url: string;
  duration_s: number;
}

export interface InstrumentProfile {
  id: string;
  name: LocalizedText;
  alternative_names: string[];
  region_group: 'vietnam' | 'east_asia' | 'western';
  family: 'plucked_string' | 'bowed_string' | 'woodwind' | 'brass' | 'keyboard';
  play_mode: 'monophonic' | 'polyphonic';
  pitch_band: [number, number];
  pitch_range_label: string;
  image_url: string;
  image_credit: string;
  quick_guide: {
    how_it_sounds: LocalizedText;
    how_played: LocalizedText;
    easy_tip: LocalizedText;
  };
  origin: LocalizedText;
  community: LocalizedText;
  contexts: LocalizedList;
  techniques: LocalizedList;
  famous_works: LocalizedList;
  artists: string[];
  sources: SourceCitation[];
  samples: SampleClip[];
}

export interface SampleGroup {
  id: string;
  name: LocalizedText;
  play_mode: 'monophonic' | 'polyphonic';
  samples: SampleClip[];
}

export interface PitchRange {
  min_hz: number;
  max_hz: number;
  median_hz: number;
  min_note: string | null;
  max_note: string | null;
  median_note: string | null;
  span_semitones: number;
}

export interface NoteEvent {
  start_s: number;
  end_s: number;
  duration_s: number;
  midi: number;
  name: string;
  cents: number;
  velocity: number;
  glide: boolean;
  vibrato: boolean;
}

export interface ChordEvent {
  start_s: number;
  end_s: number;
  duration_s: number;
  symbol: string;
  root_midi: number;
  notes_midi: number[];
  confidence: number;
}

export interface StaffItem {
  keys: string[];
  duration: string;
  is_rest: boolean;
  chord_symbol: string | null;
  glide: boolean;
  vibrato: boolean;
}

export interface ScoreData {
  mode: 'monophonic' | 'polyphonic';
  clef: 'treble' | 'bass';
  tempo_bpm: number;
  time_signature: string;
  measures: StaffItem[][];
}

export interface HeatmapMatrix {
  shape: [number, number];
  times_s: number[];
  values_b64: string;
  vmin: number;
  vmax: number;
  y_labels: string[];
}

export interface L2WindowFeatures {
  start_s: number;
  end_s: number;
  features: Record<string, number>;
  logmel_b64: string;
}

export interface Candidate {
  label: string;
  score: number;
}

export interface RecognitionWindow {
  start_s: number;
  end_s: number;
  top: Candidate[];
  extras: Record<string, number>;
}

export interface RecognitionResult {
  status: 'ok' | 'not_configured' | 'error';
  model_name: string | null;
  windows: RecognitionWindow[];
  summary: Candidate[];
  message_vi: string | null;
  message_en: string | null;
}

export interface AnalysisResult {
  analysis_id: string;
  audio: {
    sr: number;
    original_duration_s: number;
    analyzed_start_s: number;
    analyzed_duration_s: number;
    max_seconds: number;
    was_trimmed: boolean;
    filename: string | null;
  };
  summary: {
    requested_mode: 'auto' | 'mono' | 'poly';
    effective_mode: 'monophonic' | 'polyphonic';
    polyphony_score: number;
    dominant_note: string | null;
    dominant_chord: string | null;
    pitch_range: PitchRange;
    tempo_bpm: number;
    dynamic_label: string;
    dynamic_range_db: number;
    note_count: number;
    chord_count: number;
    onset_count: number;
    voiced_ratio: number;
  };
  frames: {
    hop_s: number;
    times: number[];
    f0_hz: (number | null)[];
    midi: (number | null)[];
    voiced_prob: number[];
    rms_db: number[];
    onset_strength: number[];
    centroid_hz: number[];
    bandwidth_hz: number[];
    rolloff_hz: number[];
    flatness: number[];
    zcr: number[];
    pitch_band_low_midi: (number | null)[];
    pitch_band_high_midi: (number | null)[];
  };
  notes: NoteEvent[];
  chords: ChordEvent[];
  pitch_histogram: { pitch_class: string; weight: number }[];
  rhythm: {
    tempo_bpm: number;
    onsets_s: number[];
    beats_s: number[];
    ioi_s: number[];
    active_duration_s: number;
    event_duration_median_s: number;
    event_duration_max_s: number;
    attack_time_median_s: number;
    inter_onset_median_s: number;
  };
  score: ScoreData;
  spectral: {
    mel: HeatmapMatrix;
    chroma: HeatmapMatrix;
    mfcc: HeatmapMatrix;
  };
  l2_windows: L2WindowFeatures[];
  recognition: RecognitionResult;
  midi_url: string;
}
