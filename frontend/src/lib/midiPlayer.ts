import * as Tone from 'tone';
import type { AnalysisResult } from './types';

function midiToFreq(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

class MidiPreviewPlayer {
  private synth: Tone.PolySynth | null = null;
  private timerIds: number[] = [];
  private rafId: number | null = null;
  private isPlaying = false;

  async play(
    result: AnalysisResult,
    onTime: (sec: number) => void,
    onEnd: () => void
  ): Promise<void> {
    this.stop();
    await Tone.start();

    this.synth = new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: 'triangle' },
      envelope: { attack: 0.02, decay: 0.12, sustain: 0.55, release: 0.3 },
    }).toDestination();
    this.synth.volume.value = -8;

    const now = Tone.now() + 0.05;
    let totalDur = result.audio.analyzed_duration_s;

    if (result.summary.effective_mode === 'polyphonic' && result.chords.length > 0) {
      for (const ch of result.chords) {
        const freqs = ch.notes_midi.map(midiToFreq);
        const dur = Math.max(0.12, ch.duration_s);
        this.synth.triggerAttackRelease(freqs, dur, now + ch.start_s, 0.45);
        totalDur = Math.max(totalDur, ch.end_s);
      }
      for (const nt of result.notes) {
        const dur = Math.max(0.08, nt.duration_s);
        this.synth.triggerAttackRelease(midiToFreq(nt.midi), dur, now + nt.start_s, 0.65);
      }
    } else {
      for (const nt of result.notes) {
        const dur = Math.max(0.08, nt.duration_s);
        const vel = Math.max(0.25, Math.min(1, nt.velocity / 127));
        this.synth.triggerAttackRelease(midiToFreq(nt.midi), dur, now + nt.start_s, vel);
        totalDur = Math.max(totalDur, nt.end_s);
      }
    }

    this.isPlaying = true;
    const startWall = performance.now();
    const tick = () => {
      if (!this.isPlaying) return;
      const elapsed = (performance.now() - startWall) / 1000;
      if (elapsed >= totalDur + 0.15) {
        this.stop();
        onTime(0);
        onEnd();
        return;
      }
      onTime(elapsed);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);

    const endId = window.setTimeout(() => {
      if (this.isPlaying) {
        this.stop();
        onTime(0);
        onEnd();
      }
    }, (totalDur + 0.3) * 1000);
    this.timerIds.push(endId);
  }

  stop(): void {
    this.isPlaying = false;
    for (const id of this.timerIds) clearTimeout(id);
    this.timerIds = [];
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.synth) {
      try {
        this.synth.releaseAll();
        this.synth.dispose();
      } catch {
        // ignore dispose errors
      }
      this.synth = null;
    }
  }
}

export const midiPlayer = new MidiPreviewPlayer();
