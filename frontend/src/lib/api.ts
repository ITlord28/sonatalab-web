import type { AnalysisResult, InstrumentProfile, SampleGroup } from './types';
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
    // ignore JSON error
  }
  return lang === 'en' ? `Request failed (${res.status})` : `Yêu cầu thất bại (${res.status})`;
}

export async function fetchInstruments(): Promise<InstrumentProfile[]> {
  const res = await fetch('/api/instruments');
  if (!res.ok) throw new Error('Failed to load instruments');
  const data = await res.json();
  return data.instruments;
}

export async function fetchInstrument(id: string): Promise<InstrumentProfile> {
  const res = await fetch(`/api/instruments/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error('Instrument not found');
  return res.json();
}

export async function fetchSamples(): Promise<SampleGroup[]> {
  const res = await fetch('/api/samples');
  if (!res.ok) throw new Error('Failed to load samples');
  const data = await res.json();
  return data.groups;
}

export async function analyzeAudioFile(
  file: File | Blob,
  filename: string,
  options: { startS: number; durationS: number; mode: 'auto' | 'mono' | 'poly'; lang: Lang }
): Promise<AnalysisResult> {
  const form = new FormData();
  form.append('file', file, filename);
  form.append('start_s', String(options.startS));
  form.append('duration_s', String(options.durationS));
  form.append('mode', options.mode);

  const res = await fetch('/api/analyze', { method: 'POST', body: form });
  if (!res.ok) {
    throw new Error(await parseError(res, options.lang));
  }
  return res.json();
}

export async function analyzeBuiltInSample(
  clsId: string,
  filename: string,
  options: { startS?: number; durationS?: number; mode: 'auto' | 'mono' | 'poly'; lang: Lang }
): Promise<AnalysisResult> {
  const form = new FormData();
  form.append('cls_id', clsId);
  form.append('filename', filename);
  form.append('start_s', String(options.startS ?? 0));
  if (options.durationS) form.append('duration_s', String(options.durationS));
  form.append('mode', options.mode);

  const res = await fetch('/api/analyze-sample', { method: 'POST', body: form });
  if (!res.ok) {
    throw new Error(await parseError(res, options.lang));
  }
  return res.json();
}
