import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Job, NotesSummary } from "../api/types";
import { NO_CHORD, chordBars, shownChords, type ChordBar, type ChordView, type Naming } from "../lib/chords";
import { clock, decimal } from "../lib/format";
import { measureAt } from "../lib/score";
import { t } from "../strings";
import { Heading, PrintPage, type Playhead } from "./Score";
import { Segmented } from "./ui";

const NAMINGS = (["tr", "en", "degree"] as const).map((value: Naming) => ({ value, label: t.chords.namings[value] }));

/** The chords of the song bar by bar, tied to playback. */
export function Chords(props: {
  job: Job;
  summary: NotesSummary;
  view: ChordView;
  onView: (view: ChordView) => void;
  playhead: Playhead;
  saving: boolean;
  onSave: (file: string) => void;
}) {
  const { job, summary, view, onView, playhead, saving, onSave } = props;
  const [following, setFollowing] = useState(true);
  const [printing, setPrinting] = useState(false);
  const onPrinted = useCallback(() => setPrinting(false), []);
  const [now, setNow] = useState({ chord: -1, measure: -1 });
  const scroller = useRef<HTMLDivElement>(null);

  const chords = useMemo(() => shownChords(summary.chords, view), [summary.chords, view]);
  const bars = useMemo(() => chordBars(chords, summary), [chords, summary]);
  const times = useMemo(() => ({ chords: chords.map((c) => c.start), measures: bars.map((b) => b.start) }), [chords, bars]);

  useEffect(
    () =>
      playhead.follow((at) => {
        const chord = measureAt(times.chords, at);
        const measure = measureAt(times.measures, at);
        setNow((old) => (old.chord === chord && old.measure === measure ? old : { chord, measure }));
      }),
    [playhead, times],
  );

  // The row being played moves near the top, as in the score.
  useEffect(() => {
    const box = scroller.current!;
    const target = box.querySelectorAll<HTMLElement>(".chord-bar")[now.measure];
    if (!following || !target) return;
    const top = target.offsetTop <= box.clientHeight / 3 ? 0 : target.offsetTop - box.clientHeight / 3;
    box.scrollTo({ top, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }, [now.measure, following, bars]);

  const { seek } = playhead;
  const onPick = useCallback((index: number) => seek(times.measures[index]!), [seek, times]);

  const file = summary.files.find((f) => f.kind === "chords");
  const current = chords[now.chord];
  const next = chords[now.chord + 1];
  const legend = [
    ...(chords.some((c) => c.doubtful) ? [t.chords.doubtful] : []),
    ...(view.naming === "degree" && chords.some((c) => c.name.endsWith("*")) ? [t.chords.outside] : []),
    ...(chords.some((c) => c.name === NO_CHORD) ? [t.chords.none] : []),
  ];
  return (
    <section className="sheet">
      <div className="sheet-tools">
        <h2>{t.chords.heading}</h2>
        <Segmented legend={t.chords.naming} name="chord-naming" value={view.naming} options={NAMINGS} onChange={(naming) => onView({ ...view, naming })} />
        <label className="check" title={t.chords.detailedHint}>
          <input type="checkbox" checked={view.detailed} onChange={(e) => onView({ ...view, detailed: e.target.checked })} />
          {t.chords.detailed}
        </label>
        <label className="check">
          <input type="checkbox" checked={following} onChange={(e) => setFollowing(e.target.checked)} />
          {t.score.follow}
        </label>
        <span className="sheet-print buttons">
          {file && (
            <button type="button" className="button small" disabled={saving} onClick={() => onSave(file.name)}>{t.chords.download}</button>
          )}
          <button type="button" className="button small" title={t.chords.printHint} onClick={() => setPrinting(true)}>{t.score.print}</button>
        </span>
      </div>
      <dl className="chord-now">
        <div>
          <dt>{t.chords.now}</dt>
          <dd>{current ? <Name name={current.name} doubtful={current.doubtful} /> : "–"}</dd>
        </div>
        <div>
          <dt>{t.chords.next}</dt>
          <dd>{next ? <Name name={next.name} doubtful={next.doubtful} /> : "–"}</dd>
        </div>
      </dl>
      <div className="chord-scroll" ref={scroller} tabIndex={0} role="region" aria-label={t.chords.region}>
        <Grid bars={bars} now={now} onPick={onPick} />
      </div>
      <p className="hint">{[t.score.seek, ...legend].join(" ")}</p>
      {printing && (
        <PrintPage name={`${job.title} - ${t.chords.heading}`} onDone={onPrinted}>
          <Heading title={job.title} facts={[t.chords.heading, summary.key.name, t.notes.bpm(decimal(summary.tempo)), summary.meter]} />
          <Grid bars={bars} />
          <p>{legend.join(" ")}</p>
        </PrintPage>
      )}
    </section>
  );
}

function Grid({ bars, now, onPick }: { bars: ChordBar[]; now?: { chord: number; measure: number }; onPick?: (index: number) => void }) {
  return (
    <ol className="chord-grid">
      {bars.map((bar, i) => (
        <Bar key={bar.number} bar={bar} index={i} playing={i === now?.measure ? now.chord : -1} onPick={onPick} />
      ))}
    </ol>
  );
}

/** `playing`: the chord sounding now, if it is in this bar; otherwise -1. */
const Bar = memo(function Bar({ bar, index, playing, onPick }: { bar: ChordBar; index: number; playing: number; onPick?: (index: number) => void }) {
  return (
    <li
      className="chord-bar"
      data-number={bar.number}
      data-playing={playing >= 0 || undefined}
      data-cells={bar.cells.length}
      onClick={onPick && (() => onPick(index))}
    >
      <small className="num">{bar.number}<span>{clock(Math.max(0, bar.start))}</span></small>
      <div className="chord-cells" style={{ gridTemplateColumns: `repeat(${bar.beats}, minmax(min-content, 1fr))` }}>
        {bar.cells.map((cell) => (
          <span
            key={cell.beat}
            data-held={cell.held || undefined}
            data-playing={cell.chord === playing || undefined}
            style={{ gridColumn: `${cell.beat + 1} / span ${cell.beats}` }}
          >
            <Name name={cell.name} doubtful={cell.doubtful} />
          </span>
        ))}
      </div>
    </li>
  );
});

const Name = ({ name, doubtful }: { name: string; doubtful: boolean }) => (
  <>
    {name === NO_CHORD ? "–" : name}
    {doubtful && <sup>?</sup>}
  </>
);
