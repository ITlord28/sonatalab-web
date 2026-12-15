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

export interface Candidate {
  label: string;
  score: number;
  confidence_tier?: 'high' | 'medium' | null;
  models_agree?: number | null;
  total_models?: number | null;
  model_votes?: Record<string, number> | null;
}

export interface RecognitionWindow {
  start_s: number;
  end_s: number;
  top: Candidate[];
  extras: Record<string, number>;
}

export interface InstrumentMeter {
  label: string;
  score: number;
  max_prob: number;
  mean_prob: number;
  threshold: number;
  active_ratio: number;
  active_windows?: number;
  peak_time_s?: number | null;
  detected: boolean;
  confidence_tier?: 'high' | 'medium' | null;
  models_agree?: number | null;
  total_models?: number | null;
  model_votes?: Record<string, number> | null;
}

export interface RecognitionResult {
  status: 'ok' | 'not_configured' | 'error';
  model_name: string | null;
  active_models?: string[];
  windows: RecognitionWindow[];
  summary: Candidate[];
  all_scores?: InstrumentMeter[];
  message_vi: string | null;
  message_en: string | null;
}

export interface AudioMeta {
  sr: number;
  original_duration_s: number;
  analyzed_start_s: number;
  analyzed_duration_s: number;
  max_seconds: number;
  was_trimmed: boolean;
  filename: string | null;
}

export interface RecognizeResponse {
  audio: AudioMeta;
  recognition: RecognitionResult;
}
