import { useEffect, useRef, useState, type PointerEvent } from "react";

interface Props {
  peaks: number[] | null;
  /** Called while the pointer is held down (`done` false) and once on release (`done` true). */
  onScrub: (fraction: number, done: boolean) => void;
}

const fractionAt = (e: PointerEvent<HTMLElement>) => {
  const box = e.currentTarget.getBoundingClientRect();
  return Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
};

/** Pointer handlers shared by the waveforms and the time ruler: press, drag, release to seek. */
export function scrubHandlers(onScrub: Props["onScrub"]) {
  return {
    onPointerDown(e: PointerEvent<HTMLElement>) {
      if (e.button !== 0) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      onScrub(fractionAt(e), false);
    },
    onPointerMove(e: PointerEvent<HTMLElement>) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) onScrub(fractionAt(e), false);
    },
    onPointerUp(e: PointerEvent<HTMLElement>) {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) onScrub(fractionAt(e), true);
    },
  };
}

function draw(canvas: HTMLCanvasElement, peaks: number[], width: number, height: number) {
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const g = canvas.getContext("2d")!;
  g.fillStyle = getComputedStyle(canvas).color;
  const middle = canvas.height / 2;
  const line = Math.max(1, Math.round(scale));
  for (let x = 0; x < canvas.width; x += line) {
    const from = Math.floor((x / canvas.width) * peaks.length);
    const to = Math.max(from + 1, Math.floor(((x + line) / canvas.width) * peaks.length));
    let peak = 0;
    for (let i = from; i < to; i++) peak = Math.max(peak, peaks[i] ?? 0);
    // Slight expansion of low levels, so quiet stems stay readable next to loud ones.
    const half = Math.max(line / 2, Math.min(1, peak) ** 0.75 * (middle - line));
    g.fillRect(x, middle - half, line, half * 2);
  }
}

/** Two copies of the same drawing: a dim one, and a full-colour one clipped at the playhead by CSS. */
export function Waveform({ peaks, onScrub }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const rest = useRef<HTMLCanvasElement>(null);
  const played = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry!.contentRect;
      setSize({ width, height });
    });
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!peaks || !size.width) return;
    draw(rest.current!, peaks, size.width, size.height);
    draw(played.current!, peaks, size.width, size.height);
  }, [peaks, size]);

  return (
    <div ref={box} className="wave" {...scrubHandlers(onScrub)}>
      <canvas ref={rest} className="wave-rest" aria-hidden="true" />
      <canvas ref={played} className="wave-played" aria-hidden="true" />
    </div>
  );
}
