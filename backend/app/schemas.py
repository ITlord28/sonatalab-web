"""Pydantic v2 response schemas for audio analysis, recognition and instrument knowledge."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AudioMeta(BaseModel):
    sr: int
    original_duration_s: float
    analyzed_start_s: float
    analyzed_duration_s: float
    max_seconds: float
    was_trimmed: bool = False
    filename: str | None = None


class PitchRange(BaseModel):
    min_hz: float
    max_hz: float
    median_hz: float
    min_note: str | None = None
    max_note: str | None = None
    median_note: str | None = None
    span_semitones: float = 0.0


class AnalysisSummary(BaseModel):
    requested_mode: Literal["auto", "mono", "poly"]
    effective_mode: Literal["monophonic", "polyphonic"]
    polyphony_score: float
    dominant_note: str | None = None
    dominant_chord: str | None = None
    pitch_range: PitchRange
    tempo_bpm: float
    dynamic_label: str
    dynamic_range_db: float
    note_count: int
    chord_count: int
    onset_count: int
    voiced_ratio: float


class FrameSeries(BaseModel):
    hop_s: float
    times: list[float]
    f0_hz: list[float | None]
    midi: list[float | None]
    voiced_prob: list[float]
    rms_db: list[float]
    onset_strength: list[float]
    centroid_hz: list[float]
    bandwidth_hz: list[float]
    rolloff_hz: list[float]
    flatness: list[float]
    zcr: list[float]
    pitch_band_low_midi: list[float | None] = Field(default_factory=list)
    pitch_band_high_midi: list[float | None] = Field(default_factory=list)


class NoteEvent(BaseModel):
    start_s: float
    end_s: float
    duration_s: float
    midi: int
    name: str
    cents: float
    velocity: int
    glide: bool = False
    vibrato: bool = False


class ChordEvent(BaseModel):
    start_s: float
    end_s: float
    duration_s: float
    symbol: str
    root_midi: int
    notes_midi: list[int]
    confidence: float


class PitchClassBin(BaseModel):
    pitch_class: str
    weight: float


class RhythmData(BaseModel):
    tempo_bpm: float
    onsets_s: list[float]
    beats_s: list[float]
    ioi_s: list[float]
    active_duration_s: float
    event_duration_median_s: float
    event_duration_max_s: float
    attack_time_median_s: float
    inter_onset_median_s: float


class StaffItem(BaseModel):
    keys: list[str]
    duration: str
    is_rest: bool = False
    chord_symbol: str | None = None
    glide: bool = False
    vibrato: bool = False


class ScoreData(BaseModel):
    mode: Literal["monophonic", "polyphonic"]
    clef: Literal["treble", "bass"] = "treble"
    tempo_bpm: int
    time_signature: str = "4/4"
    measures: list[list[StaffItem]]


class HeatmapMatrix(BaseModel):
    shape: list[int]
    times_s: list[float]
    values_b64: str
    vmin: float
    vmax: float
    y_labels: list[str] = Field(default_factory=list)


class SpectralMaps(BaseModel):
    mel: HeatmapMatrix
    chroma: HeatmapMatrix
    mfcc: HeatmapMatrix


class L2WindowFeatures(BaseModel):
    start_s: float
    end_s: float
    features: dict[str, float]
    logmel_b64: str


class Candidate(BaseModel):
    label: str
    score: float
    confidence_tier: Literal["high", "medium"] | None = None
    models_agree: int | None = None
    total_models: int | None = None
    model_votes: dict[str, float] | None = None


class InstrumentMeter(BaseModel):
    label: str
    score: float
    max_prob: float
    mean_prob: float
    threshold: float
    active_ratio: float
    active_windows: int = 0
    peak_time_s: float | None = None
    detected: bool
    confidence_tier: Literal["high", "medium"] | None = None
    models_agree: int | None = None
    total_models: int | None = None
    model_votes: dict[str, float] | None = None


class RecognitionWindow(BaseModel):
    start_s: float
    end_s: float
    top: list[Candidate]
    extras: dict[str, float] = Field(default_factory=dict)


class RecognitionResult(BaseModel):
    status: Literal["ok", "not_configured", "error"]
    model_name: str | None = None
    active_models: list[str] = Field(default_factory=list)
    windows: list[RecognitionWindow] = Field(default_factory=list)
    summary: list[Candidate] = Field(default_factory=list)
    all_scores: list[InstrumentMeter] = Field(default_factory=list)
    message_vi: str | None = None
    message_en: str | None = None


class AnalysisResult(BaseModel):
    analysis_id: str
    audio: AudioMeta
    summary: AnalysisSummary
    frames: FrameSeries
    notes: list[NoteEvent]
    chords: list[ChordEvent]
    pitch_histogram: list[PitchClassBin]
    rhythm: RhythmData
    score: ScoreData
    spectral: SpectralMaps
    l2_windows: list[L2WindowFeatures]
    recognition: RecognitionResult
    midi_url: str


class RecognizeResponse(BaseModel):
    audio: AudioMeta
    recognition: RecognitionResult


class LocalizedText(BaseModel):
    vi: str
    en: str


class LocalizedList(BaseModel):
    vi: list[str]
    en: list[str]


class SourceCitation(BaseModel):
    title: str
    url: str | None = None


class SampleClip(BaseModel):
    filename: str
    url: str
    duration_s: float = 3.0


class InstrumentProfile(BaseModel):
    id: str
    name: LocalizedText
    alternative_names: list[str]
    region_group: Literal["vietnam", "east_asia", "western"]
    family: Literal["plucked_string", "bowed_string", "woodwind", "brass", "keyboard"]
    play_mode: Literal["monophonic", "polyphonic"]
    pitch_band: tuple[int, int]
    pitch_range_label: str
    image_url: str
    image_credit: str
    quick_guide: dict[str, LocalizedText]
    origin: LocalizedText
    community: LocalizedText
    contexts: LocalizedList
    techniques: LocalizedList
    famous_works: LocalizedList
    artists: list[str]
    sources: list[SourceCitation]
    samples: list[SampleClip]
