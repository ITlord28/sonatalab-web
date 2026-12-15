import { encodeWavMono } from './wavEncoder';

const TARGET_SR = 22050;
export const MAX_RECOGNIZE_SECONDS = 600.0; // 10 minutes

/**
 * Extract ONLY [startS .. endS] (<= maxSeconds, up to 10 min) from a browser-decoded AudioBuffer,
 * downmix to mono, resample to 22,050 Hz, and encode as PCM-16 WAV (~44 KB/s).
 * Avoids uploading raw multi-channel audio or heavy video streams over HTTP.
 */
export async function sliceAudioBufferToCompactWav(
  buffer: AudioBuffer,
  startS: number,
  endS: number,
  maxSeconds: number = MAX_RECOGNIZE_SECONDS
): Promise<Blob> {
  if (buffer.sampleRate < TARGET_SR) {
    throw new Error(`Decoded AudioBuffer sampleRate too low (${buffer.sampleRate} Hz < ${TARGET_SR} Hz)`);
  }
  const safeStart = Math.max(0, Math.min(buffer.duration - 0.1, startS));
  const safeEnd = Math.max(safeStart + 0.15, Math.min(buffer.duration, endS, safeStart + maxSeconds));
  const dur = safeEnd - safeStart;

  const targetFrames = Math.max(1, Math.round(dur * TARGET_SR));
  const offline = new OfflineAudioContext(1, targetFrames, TARGET_SR);

  const src = offline.createBufferSource();
  src.buffer = buffer;
  src.connect(offline.destination);
  src.start(0, safeStart, dur);

  const rendered = await offline.startRendering();
  const mono = rendered.getChannelData(0);
  return encodeWavMono(mono, TARGET_SR);
}
