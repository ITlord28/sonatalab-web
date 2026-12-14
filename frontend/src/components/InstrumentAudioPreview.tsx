import React, { useEffect, useState } from 'react';
import { Play, Square } from 'lucide-react';

// Shared singleton audio element so only one instrument preview plays at a time.
let activeAudio: HTMLAudioElement | null = null;
let activeUrl: string | null = null;
const listeners = new Set<() => void>();

function notify() {
  listeners.forEach((fn) => fn());
}

export function stopGlobalPreview() {
  if (activeAudio) {
    activeAudio.pause();
    activeAudio.currentTime = 0;
    activeAudio = null;
    activeUrl = null;
    notify();
  }
}

export function toggleGlobalPreview(url: string) {
  if (activeUrl === url && activeAudio && !activeAudio.paused) {
    stopGlobalPreview();
    return;
  }
  stopGlobalPreview();
  const audio = new Audio(url);
  activeAudio = audio;
  activeUrl = url;
  audio.onended = () => {
    activeAudio = null;
    activeUrl = null;
    notify();
  };
  audio.onerror = () => {
    activeAudio = null;
    activeUrl = null;
    notify();
  };
  audio.play().catch(() => {
    activeAudio = null;
    activeUrl = null;
    notify();
  });
  notify();
}

interface Props {
  url: string;
  labelPlay: string;
  labelStop: string;
  compact?: boolean;
}

export const InstrumentAudioPreview: React.FC<Props> = ({ url, labelPlay, labelStop, compact }) => {
  const [, setTick] = useState(0);

  useEffect(() => {
    const cb = () => setTick((v) => v + 1);
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  }, []);

  const playing = activeUrl === url && activeAudio !== null && !activeAudio.paused;

  return (
    <button
      type="button"
      className={playing ? 'btn btn-primary btn-sm' : 'btn btn-soft btn-sm'}
      onClick={(e) => {
        e.preventDefault();
        e.stopPropagation();
        toggleGlobalPreview(url);
      }}
      style={compact ? { padding: '5px 10px' } : undefined}
    >
      {playing ? <Square size={13} fill="currentColor" /> : <Play size={13} fill="currentColor" />}
      <span>{playing ? labelStop : labelPlay}</span>
    </button>
  );
};
