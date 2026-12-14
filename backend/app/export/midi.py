"""Standard MIDI File (.mid) export compatible with GarageBand, MuseScore, VLC, QuickTime, etc."""

from __future__ import annotations

import io
from typing import Iterable

import mido

from ..schemas import AnalysisResult

TICKS_PER_BEAT = 480


def _seconds_to_ticks(sec: float, tempo_us: int) -> int:
    return max(0, int(round(mido.second2tick(max(0.0, sec), TICKS_PER_BEAT, tempo_us))))


def _build_note_track(
    name: str,
    channel: int,
    program: int,
    events_sec: Iterable[tuple[float, float, int, int]],
    tempo_us: int,
) -> mido.MidiTrack:
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=name, time=0))
    track.append(mido.Message("program_change", program=program, channel=channel, time=0))

    raw: list[tuple[int, int, int, int]] = []
    for start_s, end_s, pitch, vel in events_sec:
        t0 = _seconds_to_ticks(start_s, tempo_us)
        t1 = max(t0 + 24, _seconds_to_ticks(end_s, tempo_us))
        note = max(21, min(108, int(pitch)))
        velocity = max(24, min(127, int(vel)))
        raw.append((t0, 1, note, velocity))
        raw.append((t1, 0, note, 0))

    raw.sort(key=lambda item: (item[0], item[1], item[2]))

    last_tick = 0
    for abs_tick, is_on, note, vel in raw:
        delta = max(0, abs_tick - last_tick)
        if is_on == 1:
            track.append(mido.Message("note_on", note=note, velocity=vel, channel=channel, time=delta))
        else:
            track.append(mido.Message("note_off", note=note, velocity=0, channel=channel, time=delta))
        last_tick = abs_tick

    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def build_midi_bytes(result: AnalysisResult) -> bytes:
    bpm = max(40.0, min(220.0, float(result.summary.tempo_bpm or 96.0)))
    tempo_us = mido.bpm2tempo(bpm)

    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)

    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("track_name", name="SonataLab Tempo", time=0))
    conductor.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    conductor.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    conductor.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(conductor)

    if result.summary.effective_mode == "polyphonic" and result.chords:
        chord_events: list[tuple[float, float, int, int]] = []
        for ch in result.chords:
            for pitch in ch.notes_midi:
                chord_events.append((ch.start_s, ch.end_s, pitch, 68))
        mid.tracks.append(
            _build_note_track("Chords", channel=0, program=0, events_sec=chord_events, tempo_us=tempo_us)
        )
        if result.notes:
            mel_events = [(n.start_s, n.end_s, n.midi, max(72, n.velocity)) for n in result.notes]
            mid.tracks.append(
                _build_note_track("Lead Pitch", channel=1, program=0, events_sec=mel_events, tempo_us=tempo_us)
            )
    else:
        mel_events = [(n.start_s, n.end_s, n.midi, n.velocity) for n in result.notes]
        mid.tracks.append(
            _build_note_track("Melody", channel=0, program=0, events_sec=mel_events, tempo_us=tempo_us)
        )

    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()
