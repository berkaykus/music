import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { api } from "../api/client";
import type { Job, NotePart, NotesSummary } from "../api/types";
import { decimal } from "../lib/format";
import { barUnder, measureAt, systemOf, type System } from "../lib/score";
import type { Sheet } from "../score/engrave";
import { t } from "../strings";

/** What the score needs to know about playback. */
export interface Playhead {
  /** Calls back with the position in seconds, now and whenever it changes. Returns the way out. */
  follow: (listener: (seconds: number) => void) => () => void;
  seek: (seconds: number) => void;
}

/** Fits between the margins of both A4 and Letter; the browser scales nothing. */
const PRINT_WIDTH = 690;
const PRINT_SCALE = 0.8;
const NARROW = 560;
const RESIZE_MS = 150;

const STEM: Record<NotePart, string[]> = { bas: ["bass"], vokal: ["lead_vocals", "vocals"], davul: ["drums"], gitar: ["guitar"], piyano: ["piano"] };

/** The engraved score of one part, tied to playback. */
export function Score(props: {
  job: Job;
  summary: NotesSummary;
  part: NotePart;
  file: string;
  /** Per cent. */
  zoom: number;
  following: boolean;
  /** How the chord symbols above the staff are written. */
  naming: "tr" | "en";
  playhead: Playhead;
  /** The print dialog is wanted; `onPrinted` tells that it was closed. */
  printing: boolean;
  onPrinted: () => void;
  onReady: (ready: boolean) => void;
}) {
  const { job, summary, part, file, zoom, following, naming, playhead, printing, onPrinted, onReady } = props;
  const starts = summary.measure_starts;
  const [sheet, setSheet] = useState<Sheet | null>(null);
  const [failed, setFailed] = useState(false);
  const [width, setWidth] = useState(0);
  const [measure, setMeasure] = useState(-1);
  const scroller = useRef<HTMLDivElement>(null);
  const page = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let closed = false;
    setSheet(null);
    setFailed(false);
    Promise.all([import("../score/engrave"), api.notesFile(job.id, file)])
      .then(([{ openSheet }, xml]) => openSheet(xml))
      .then((opened) => closed || setSheet(opened))
      .catch((error: unknown) => {
        console.error("score could not be opened", error);
        if (!closed) setFailed(true);
      });
    return () => void (closed = true);
  }, [job.id, file, summary]); // edited chords: the same name, another content

  useLayoutEffect(() => {
    const element = page.current!;
    const measureWidth = () => setWidth(element.clientWidth);
    measureWidth();
    let timer = 0;
    const observer = new ResizeObserver(() => {
      clearTimeout(timer);
      timer = window.setTimeout(measureWidth, RESIZE_MS);
    });
    observer.observe(element);
    return () => {
      clearTimeout(timer);
      observer.disconnect();
    };
  }, []);

  const systems = useMemo(() => {
    if (!sheet || !width) return [];
    try {
      return sheet.engrave(width, (zoom / 100) * (width < NARROW ? 0.8 : 1), naming);
    } catch (error) {
      console.error("score could not be drawn", error);
      return null;
    }
  }, [sheet, width, zoom, naming]);
  const broken = failed || systems === null;
  const ready = !broken && systems.length > 0;
  useEffect(() => onReady(ready), [onReady, ready]);

  useEffect(() => playhead.follow((at) => setMeasure(measureAt(starts, at))), [playhead, starts]);

  // The line being played moves near the top; the next lines stay in view below it.
  const line = systems ? systemOf(systems, measure) : -1;
  useEffect(() => {
    const box = scroller.current!;
    const target = page.current!.querySelectorAll<HTMLElement>(".score-line")[line];
    if (!following || !target) return;
    const top = line === 0 ? 0 : target.offsetTop - box.clientHeight * 0.12;
    box.scrollTo({ top, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }, [line, following, systems]);

  const { seek } = playhead;
  const onPick = useCallback((index: number) => starts[index] !== undefined && seek(starts[index]), [starts, seek]);

  const color = STEM[part].map((name) => job.stems.find((s) => s.name === name)?.color).find(Boolean);
  const heading = (
    <Heading
      title={job.title}
      facts={[t.notes.parts[part], ...(part === "davul" ? [] : [summary.key.name]), t.notes.bpm(decimal(summary.tempo)), summary.meter, ...(sheet?.tuning.length ? [t.score.tuning(sheet.tuning.join(" "))] : [])]}
    />
  );
  return (
    <>
      <div className="score" ref={scroller} tabIndex={0} role="region" aria-label={t.score.region(t.notes.parts[part])} aria-busy={!ready && !broken}>
        <div className="score-page" ref={page} style={{ "--stem": color } as CSSProperties} data-seekable={starts.length > 0 || undefined}>
          {heading}
          {broken && <p className="score-state" role="alert">{t.score.failed}</p>}
          {!broken && !ready && <p className="score-state" role="status">{t.score.loading}</p>}
          {systems?.map((system, i) => (
            <Line key={system.first} system={system} now={i === line ? measure - system.first : -1} onPick={onPick} />
          ))}
        </div>
      </div>
      {printing && sheet && ready && <Printout sheet={sheet} naming={naming} name={`${job.title} - ${t.notes.parts[part]}`} heading={heading} onDone={onPrinted} />}
    </>
  );
}

export const Heading = ({ title, facts }: { title: string; facts: string[] }) => (
  <header className="score-head">
    <h3>{title}</h3>
    <p>{facts.join(" · ")}</p>
  </header>
);

const Line = memo(function Line({ system, now, onPick }: { system: System; now: number; onPick?: (measure: number) => void }) {
  const bar = system.bars[now];
  const drawing = useMemo(() => ({ __html: system.svg }), [system.svg]);
  const click = (e: MouseEvent<HTMLElement>) => onPick?.(barUnder(system, e.clientX - e.currentTarget.getBoundingClientRect().left));
  return (
    <div className="score-line" style={{ width: system.width, height: system.height }} onClick={click}>
      {bar && <i className="score-now" style={{ left: bar.x, top: bar.y, width: bar.width, height: bar.height }} />}
      <div aria-hidden="true" dangerouslySetInnerHTML={drawing} />
    </div>
  );
});

/** Only on paper, while the print dialog is open. */
export function PrintPage({ name, onDone, children }: { name: string; onDone: () => void; children: ReactNode }) {
  useEffect(() => {
    // The title becomes the file name when the user saves a PDF.
    const { title } = document;
    document.title = name;
    addEventListener("afterprint", onDone);
    window.print();
    return () => {
      removeEventListener("afterprint", onDone);
      document.title = title;
    };
  }, [name, onDone]);
  return createPortal(<div className="printout">{children}</div>, document.body);
}

/** The whole score at the width of a page. */
function Printout({ sheet, naming, name, heading, onDone }: { sheet: Sheet; naming: "tr" | "en"; name: string; heading: ReactNode; onDone: () => void }) {
  const systems = useMemo(() => sheet.engrave(PRINT_WIDTH, PRINT_SCALE, naming), [sheet, naming]);
  return (
    <PrintPage name={name} onDone={onDone}>
      {heading}
      {systems.map((system) => <Line key={system.first} system={system} now={-1} />)}
    </PrintPage>
  );
}
