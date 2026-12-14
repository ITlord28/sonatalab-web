import React, { useEffect, useRef } from 'react';
import { Accidental, Annotation, Formatter, Renderer, Stave, StaveNote, Voice } from 'vexflow';
import type { ScoreData } from '../lib/types';

interface Props {
  score: ScoreData;
}

export const StaffNotation: React.FC<Props> = ({ score }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    el.innerHTML = '';

    if (!score.measures || score.measures.length === 0) return;

    const measuresPerLine = 2;
    const measureWidth = 360;
    const leftPad = 18;
    const lineHeight = 132;
    const numLines = Math.ceil(score.measures.length / measuresPerLine);
    const totalWidth = Math.max(760, measuresPerLine * measureWidth + leftPad * 2 + 20);
    const totalHeight = numLines * lineHeight + 28;

    const renderer = new Renderer(el, Renderer.Backends.SVG);
    renderer.resize(totalWidth, totalHeight);
    const ctx = renderer.getContext();
    ctx.setStrokeStyle('#5c4f3a');
    ctx.setFillStyle('#272014');

    score.measures.forEach((measureItems, mIdx) => {
      const line = Math.floor(mIdx / measuresPerLine);
      const col = mIdx % measuresPerLine;
      const x = leftPad + col * measureWidth;
      const y = 26 + line * lineHeight;

      const stave = new Stave(x, y, measureWidth);
      if (col === 0) {
        stave.addClef(score.clef);
        if (mIdx === 0) stave.addTimeSignature(score.time_signature || '4/4');
      }
      stave.setContext(ctx).draw();

      const vfNotes: StaveNote[] = [];
      for (const item of measureItems) {
        const isDotted = item.duration.includes('d');
        const cleanDur = item.duration.replace('d', '');
        const note = new StaveNote({
          clef: score.clef,
          keys: item.keys,
          duration: cleanDur,
        });

        if (isDotted) {
          // Use VexFlow dot modifier safely
          note.addModifier(new Annotation('·').setVerticalJustification(Annotation.VerticalJustify.CENTER), 0);
        }

        if (!item.is_rest) {
          item.keys.forEach((key, kIdx) => {
            if (key.includes('#')) {
              note.addModifier(new Accidental('#'), kIdx);
            } else if (key.includes('b/')) {
              note.addModifier(new Accidental('b'), kIdx);
            }
          });
        }

        if (item.chord_symbol) {
          note.addModifier(
            new Annotation(item.chord_symbol)
              .setFont('Be Vietnam Pro', 13, 'bold')
              .setVerticalJustification(Annotation.VerticalJustify.TOP),
            0
          );
        } else if (item.glide || item.vibrato) {
          const sym = [item.glide ? '~' : '', item.vibrato ? '≈' : ''].filter(Boolean).join(' ');
          note.addModifier(
            new Annotation(sym)
              .setFont('Be Vietnam Pro', 12, 'bold')
              .setVerticalJustification(Annotation.VerticalJustify.TOP),
            0
          );
        }

        vfNotes.push(note);
      }

      if (vfNotes.length > 0) {
        try {
          const voice = new Voice({ num_beats: 4, beat_value: 4 }).setStrict(false);
          voice.addTickables(vfNotes);
          const usableWidth = col === 0 ? measureWidth - 78 : measureWidth - 26;
          new Formatter().joinVoices([voice]).format([voice], Math.max(120, usableWidth));
          voice.draw(ctx, stave);
        } catch {
          // Graceful fallback if VexFlow encounters unusual rhythm spacing
        }
      }
    });
  }, [score]);

  return (
    <div
      style={{
        overflowX: 'auto',
        background: '#ffffff',
        border: '1px solid var(--border)',
        borderRadius: 12,
        padding: '10px 8px',
      }}
    >
      <div ref={containerRef} style={{ minWidth: 740 }} />
    </div>
  );
};
