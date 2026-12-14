import { encodeWavMono } from './wavEncoder';

const TARGET_SR = 22050;

/**
 * Extract ONLY [startS .. endS] (<= 10s) from a browser-decoded AudioBuffer,
 * downmix to mono, resample to 22,050 Hz, and encode as a compact PCM-16 WAV (~440 KB for 10s).
 * This avoids uploading huge 50-250 MB audio or video files over HTTP!
 */
export async function sliceAudioBufferToCompactWav(
  buffer: AudioBuffer,
  startS: number,
  endS: number
): Promise<Blob> {
  const safeStart = Math.max(0, Math.min(buffer.duration - 0.1, startS));
  const safeEnd = Math.max(safeStart + 0.15, Math.min(buffer.duration, endS, safeStart + 10.0));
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
