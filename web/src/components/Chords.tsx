import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Chord, ChordEdit, Job, NotesSummary } from "../api/types";
import {
  NO_CHORD, QUALITIES, chordBars, chordEdits, noteNames, placeOf, sameChord, shownChords, splitChord, withChord, withoutChord, type ChordBar, type ChordView, type Naming,
} from "../lib/chords";
import { clock, decimal, errorText } from "../lib/format";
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
  onEdit: (chords: ChordEdit[] | null) => Promise<void>;
}) {
  const { job, summary, view, onView, playhead, saving, onSave, onEdit } = props;
  const [editing, setEditing] = useState(false);
  const [chosen, setChosen] = useState<number | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [following, setFollowing] = useState(true);
  const [printing, setPrinting] = useState(false);
  const onPrinted = useCallback(() => setPrinting(false), []);
  const [now, setNow] = useState({ chord: -1, measure: -1 });
  const scroller = useRef<HTMLDivElement>(null);

  const chords = useMemo(() => shownChords(summary.chords, editing ? { ...view, detailed: true } : view, editing), [summary.chords, view, editing]);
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
    if (!following || editing || !target) return;
    const top = target.offsetTop <= box.clientHeight / 3 ? 0 : target.offsetTop - box.clientHeight / 3;
    box.scrollTo({ top, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }, [now.measure, following, editing, bars]);

  const { seek } = playhead;
  const onPick = useCallback((index: number) => seek(times.measures[index]!), [seek, times]);

  const picked = chosen === null ? undefined : summary.chords[chosen];
  const edited = summary.chords.some((c) => c.edited);
  /** Afterwards the chord number `next` is the one in the editor. */
  async function change(wanted: ChordEdit[] | null, next: number | null) {
    setSending(true);
    setError("");
    try {
      await onEdit(wanted);
      setChosen(next);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSending(false);
    }
  }
  const toggleEditing = () => {
    setEditing(!editing);
    setChosen(null);
    setError("");
  };

  const file = summary.files.find((f) => f.kind === "chords");
  const current = chords[now.chord];
  const next = chords[now.chord + 1];
  const legend = [
    ...(chords.some((c) => c.doubtful) ? [t.chords.doubtful] : []),
    ...(view.naming === "degree" && chords.some((c) => c.name.endsWith("*")) ? [t.chords.outside] : []),
    ...(edited ? [t.chords.edited] : []),
    ...(chords.some((c) => c.name === NO_CHORD) ? [t.chords.none] : []),
  ];
  return (
    <section className="sheet">
      <div className="sheet-tools">
        <h2>{t.chords.heading}</h2>
        <Segmented legend={t.chords.naming} name="chord-naming" value={view.naming} options={NAMINGS} onChange={(naming) => onView({ ...view, naming })} />
        <label className="check" title={t.chords.detailedHint}>
          <input type="checkbox" checked={view.detailed || editing} disabled={editing} onChange={(e) => onView({ ...view, detailed: e.target.checked })} />
          {t.chords.detailed}
        </label>
        <label className="check">
          <input type="checkbox" checked={following} onChange={(e) => setFollowing(e.target.checked)} />
          {t.score.follow}
        </label>
        <button
          type="button"
          className="button small"
          aria-pressed={editing}
          title={summary.correctable ? t.chords.editHint : t.chords.editOld}
          disabled={!summary.correctable}
          onClick={toggleEditing}
        >
          {t.chords.edit}
        </button>
        <span className="sheet-print buttons">
          {file && (
            <button type="button" className="button small" disabled={saving} onClick={() => onSave(file.name)}>{t.chords.download}</button>
          )}
          <button type="button" className="button small" title={t.chords.printHint} onClick={() => setPrinting(true)}>{t.score.print}</button>
        </span>
      </div>
      {summary.edits_dropped && <p role="status">{t.chords.dropped}</p>}
      {editing ? (
        <div className="chord-editor" role="group" aria-label={t.chords.editor}>
          {picked ? (
            <Editor
              key={`${chosen} ${picked.start} ${picked.root} ${picked.quality} ${picked.bass} ${picked.beats}`}
              chords={summary.chords}
              index={chosen!}
              summary={summary}
              naming={view.naming}
              name={chords[chosen!]!}
              busy={sending}
              onChange={change}
              onClose={() => setChosen(null)}
            />
          ) : (
            <p>{t.chords.pick}</p>
          )}
          {edited && <button type="button" className="button small" disabled={sending} onClick={() => void change(null, null)}>{t.chords.reset}</button>}
          {error && <p className="error-text" role="alert">{error}</p>}
        </div>
      ) : (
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
      )}
      <div className="chord-scroll" ref={scroller} tabIndex={0} role="region" aria-label={t.chords.region}>
        <Grid bars={bars} now={now} chosen={chosen ?? -1} onPick={editing ? undefined : onPick} onChord={editing ? setChosen : undefined} />
      </div>
      <p className="hint">{[...(editing ? [] : [t.score.seek]), ...legend].join(" ")}</p>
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

const noteOptions = (naming: Naming) => noteNames(naming).map((name, pitch) => <option key={pitch} value={pitch}>{name}</option>);

/** Root, quality and bass of one chord; also takes it out or cuts it in two. */
function Editor(props: {
  chords: Chord[];
  index: number;
  summary: NotesSummary;
  naming: Naming;
  name: { name: string; doubtful: boolean };
  busy: boolean;
  onChange: (chords: ChordEdit[], next: number | null) => Promise<void>;
  onClose: () => void;
}) {
  const { chords, index, summary, naming, busy, onChange } = props;
  const all = useMemo(() => chordEdits(chords), [chords]);
  const before = all[index]!;
  const [form, setForm] = useState(before);
  const [cut, setCut] = useState(Math.ceil(before.beats / 2));
  const at = placeOf(chords[index]!, 0, summary);
  const pick = (value: string) => (value === "" ? null : Number(value));
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void onChange(withChord(all, index, form), index);
      }}
    >
      <p>
        <strong className="chord-editor-name"><Name {...props.name} /></strong> <span className="muted">{t.chords.place(at.measure, at.beat, before.beats)}</span>
      </p>
      <div className="chord-fields">
        <label>
          {t.chords.root}
          <select
            autoFocus
            value={form.root ?? ""}
            onChange={(e) => {
              const root = pick(e.target.value);
              setForm({ ...form, root, quality: root === null ? "N" : form.root === null ? "maj" : form.quality, bass: root === null ? null : form.bass });
            }}
          >
            {noteOptions(naming)}
            <option value="">{t.chords.noChord}</option>
          </select>
        </label>
        <label>
          {t.chords.quality}
          <select value={form.quality} disabled={form.root === null} onChange={(e) => setForm({ ...form, quality: e.target.value })}>
            {form.root === null && <option value="N">–</option>}
            {QUALITIES.map(([quality, suffix]) => <option key={quality} value={quality}>{t.chords.qualities[quality] ?? suffix}</option>)}
          </select>
        </label>
        <label>
          {t.chords.bass}
          <select value={form.bass ?? ""} disabled={form.root === null} onChange={(e) => setForm({ ...form, bass: pick(e.target.value) })}>
            <option value="">{t.chords.bassRoot}</option>
            {noteOptions(naming)}
          </select>
        </label>
        <span className="buttons">
          <button type="submit" className="button small primary" disabled={busy || sameChord(form, before)}>{t.chords.save}</button>
          <button type="button" className="button small" onClick={props.onClose}>{t.chords.close}</button>
        </span>
      </div>
      <div className="chord-fields">
        {before.beats > 1 && (
          <span className="chord-cut">
            <select aria-label={t.chords.splitAt} value={cut} onChange={(e) => setCut(Number(e.target.value))}>
              {Array.from({ length: before.beats - 1 }, (_, i) => {
                const place = placeOf(chords[index]!, i + 1, summary);
                return <option key={i} value={i + 1}>{t.chords.splitPlace(place.measure, place.beat)}</option>;
              })}
            </select>
            <button type="button" className="button small" disabled={busy} onClick={() => void onChange(splitChord(all, index, cut), index + 1)}>{t.chords.split}</button>
          </span>
        )}
        {all.length > 1 && (
          <button type="button" className="button small" title={t.chords.removeHint} disabled={busy} onClick={() => void onChange(withoutChord(all, index), null)}>{t.chords.remove}</button>
        )}
      </div>
    </form>
  );
}

function Grid(props: {
  bars: ChordBar[];
  now?: { chord: number; measure: number };
  /** The chord in the editor. */
  chosen?: number;
  onPick?: (index: number) => void;
  onChord?: (chord: number) => void;
}) {
  const { bars, now, chosen = -1, onPick, onChord } = props;
  return (
    <ol className="chord-grid">
      {bars.map((bar, i) => (
        <Bar
          key={bar.number}
          bar={bar}
          index={i}
          playing={i === now?.measure ? now.chord : -1}
          chosen={bar.cells.some((c) => c.chord === chosen) ? chosen : -1}
          onPick={onPick}
          onChord={onChord}
        />
      ))}
    </ol>
  );
}

/** `playing`: the chord sounding now, if it is in this bar; otherwise -1. */
const Bar = memo(function Bar(props: {
  bar: ChordBar;
  index: number;
  playing: number;
  chosen: number;
  onPick?: (index: number) => void;
  onChord?: (chord: number) => void;
}) {
  const { bar, index, playing, chosen, onPick, onChord } = props;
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
            data-edited={cell.edited || undefined}
            style={{ gridColumn: `${cell.beat + 1} / span ${cell.beats}` }}
          >
            {onChord ? (
              <button type="button" aria-pressed={cell.chord === chosen} onClick={() => onChord(cell.chord)}><Name name={cell.name} doubtful={cell.doubtful} /></button>
            ) : (
              <Name name={cell.name} doubtful={cell.doubtful} />
            )}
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
