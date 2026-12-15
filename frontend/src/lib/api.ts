import type { InstrumentProfile, RecognizeResponse, SampleGroup } from './types';
import type { Lang } from '../i18n/I18nContext';

async function parseError(res: Response, lang: Lang): Promise<string> {
  try {
    const data = await res.json();
    const detail = data?.detail;
    if (detail && typeof detail === 'object') {
      return lang === 'en' ? detail.message_en || detail.message_vi : detail.message_vi || detail.message_en;
    }
    if (typeof detail === 'string') return detail;
  } catch {
    // ignore
  }
  return lang === 'en' ? `Request failed (${res.status})` : `Yêu cầu thất bại (${res.status})`;
}

export async function fetchInstruments(): Promise<InstrumentProfile[]> {
  const res = await fetch('/api/instruments');
  if (!res.ok) throw new Error('Failed to load instruments');
  const data = await res.json();
  return data.instruments;
}

export async function fetchSamples(): Promise<SampleGroup[]> {
  const res = await fetch('/api/samples');
  if (!res.ok) throw new Error('Failed to load samples');
  const data = await res.json();
  return data.groups;
}

export async function recognizeAudioFile(
  file: File | Blob,
  filename: string,
  options: { startS: number; durationS: number; lang: Lang; signal?: AbortSignal }
): Promise<RecognizeResponse> {
  const form = new FormData();
  form.append('file', file, filename);
  form.append('start_s', String(options.startS));
  form.append('duration_s', String(options.durationS));

  const res = await fetch('/api/recognize', { method: 'POST', body: form, signal: options.signal });
  if (!res.ok) throw new Error(await parseError(res, options.lang));
  return res.json();
}

export async function recognizeBuiltInSample(
  clsId: string,
  filename: string,
  options: { startS?: number; durationS?: number; lang: Lang; signal?: AbortSignal }
): Promise<RecognizeResponse> {
  const form = new FormData();
  form.append('cls_id', clsId);
  form.append('filename', filename);
  form.append('start_s', String(options.startS ?? 0));
  if (options.durationS) form.append('duration_s', String(options.durationS));

  const res = await fetch('/api/recognize-sample', { method: 'POST', body: form, signal: options.signal });
  if (!res.ok) throw new Error(await parseError(res, options.lang));
  return res.json();
}
