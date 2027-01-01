/** Made-up transcription result, in the shape of `GET /api/jobs/{id}/notes`. */
import type { Chord, ChordEdit, NoteFile, NotePart, NotesOptions, NotesOverrides, NotesSummary } from "../src/api/types";
import { solfege } from "../src/lib/chords.ts";

const MEASURES = 34;
const MEASURE_SECONDS = 1.875;

const ALL: NotesOptions = { guitar: true, piano: true };
const COUNTS: Record<NotePart, number> = { bas: 412, vokal: 268, davul: 1104, gitar: 930, piyano: 645 };
const partsOf = (options: NotesOptions): NotePart[] => ["bas", "vokal", "davul", ...(options.guitar ? (["gitar"] as const) : []), ...(options.piano ? (["piyano"] as const) : [])];

export function notesFiles(title: string, options = ALL): NoteFile[] {
  const file = (label: string, part: NotePart | null, kind: NoteFile["kind"], bytes: number): NoteFile => ({ name: `${title} - ${label}`, part, kind, bytes });
  return [
    ...partsOf(options).flatMap((part) => [
      file(`${part}.mid`, part, "midi", 4100),
      file(`${part}.musicxml`, part, "musicxml", 182_000),
      ...(part === "bas" || part === "gitar" ? [file(`${part} tab.txt`, part, "tab", 16_300)] : []),
    ]),
    file("notalar.mid", null, "midi", 12_900),
    file("akorlar.txt", null, "chords", 5200),
    file("bilgi.txt", null, "info", 1500),
  ];
}

/** [Turkish, letters, degree, beats, reduced names if different, doubtful], in 4/4. */
type Symbol = [tr: string, en: string, degree: string, beats: number, simple?: [string, string, string], doubtful?: boolean];
const RE: [string, string, string] = ["Rem", "Dm", "i"];
const LA: [string, string, string] = ["La", "A", "V*"];
const PROGRESSION: Symbol[] = [
  ["Rem", "Dm", "i", 6], ["Rem7/Do", "Dm7/C", "i7", 2, RE],
  ["Sibmaj7", "Bbmaj7", "VImaj7", 2, ["Sib", "Bb", "VI"]], ["Fa", "F", "III", 2], ["Lasus4", "Asus4", "Vsus4", 1, LA], ["La", "A", "V*", 3],
  ["Rem", "Dm", "i", 4], ["Mim7b5", "Em7b5", "iiø7", 1, ["Midim", "Edim", "ii°"], true], ["La7", "A7", "V7*", 1, LA], ["Rem", "Dm", "i", 1], ["Do#dim7", "C#dim7", "♯vii°7*", 1, ["Do#dim", "C#dim", "♯vii°*"], true],
];

const PITCH: Record<string, number> = { C: 0, "C#": 1, D: 2, E: 4, F: 5, G: 7, A: 9, Bb: 10 };
const NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

function partsOfName(name: string): Pick<Chord, "root" | "quality" | "bass"> {
  const [, root = "", suffix = "", bass] = /^([A-G][#b]?)([^/]*)(?:\/(.+))?$/.exec(name) ?? [];
  if (!root) return { root: null, quality: "N", bass: null };
  return { root: PITCH[root]!, quality: { "": "maj", m: "min" }[suffix] ?? suffix, bass: bass ? PITCH[bass]! : null };
}

/** The server's answer to edited chords, without the degrees. */
export function editedChords(edits: ChordEdit[]): Chord[] {
  const found = mockChords();
  let at = 0;
  return edits.map((edit) => {
    const old = found.find((c) => c.measure * 4 + c.beat === at);
    const start = at;
    at += edit.beats;
    if (old && old.beats === edit.beats && old.root === edit.root && old.quality === edit.quality && old.bass === edit.bass) return old;
    const suffix = { maj: "", min: "m", N: "" }[edit.quality] ?? edit.quality;
    const name = edit.root === null ? "N" : NAMES[edit.root]! + suffix + (edit.bass === null ? "" : `/${NAMES[edit.bass]}`);
    const second = (beat: number) => (beat * MEASURE_SECONDS) / 4;
    return {
      ...edit, start: second(start), end: second(at), measure: Math.floor(start / 4), beat: start % 4, edited: true, sure: true, confidence: 1, detail_confidence: 1,
      name_tr: name === "N" ? name : solfege(name), name_en: name, degree: "?", simple_tr: name === "N" ? name : solfege(name), simple_en: name, simple_degree: "?",
    };
  });
}

const AUTOMATIC: NotesOverrides = { tempo: null, beats_per_bar: null, bar_shift: 0, key: null };

function mockChords(): Chord[] {
  const chords: Chord[] = [];
  const total = MEASURES * 4;
  let at = 0;
  const add = ([name_tr, name_en, degree, beats, simple = [name_tr, name_en, degree], doubtful = false]: Symbol) => {
    const second = (beat: number) => (beat * MEASURE_SECONDS) / 4;
    chords.push({
      start: second(at), end: second(at + beats), measure: Math.floor(at / 4), beat: at % 4, beats, name_tr, name_en, degree,
      simple_tr: simple[0], simple_en: simple[1], simple_degree: simple[2], confidence: 0.9, detail_confidence: doubtful ? 0.3 : 0.8, sure: !doubtful,
      ...partsOfName(name_en), edited: false,
    });
    at += beats;
  };
  for (let i = 0; at + PROGRESSION[i % PROGRESSION.length]![3] <= total - 4; i++) add(PROGRESSION[i % PROGRESSION.length]!);
  add(["N", "N", "N", total - at]);
  return chords;
}

export const notesSummary = (title: string, options = ALL, overrides = AUTOMATIC, edits: ChordEdit[] | null = null): NotesSummary => ({
  key: { name: "Re minör", score: 1.02 },
  key_confidence: 0.35,
  alternatives: [{ name: "Re majör", score: 0.97 }, { name: "Sol minör", score: 0.71 }, { name: "Fa majör", score: 0.66 }, { name: "La minör", score: 0.58 }],
  tempo: 127.96 * ({ half: 0.5, double: 2 }[String(overrides.tempo)] ?? 1),
  overrides,
  detected: { key: "Re minör", tempo: 127.96, meter: "4/4" },
  correctable: true,
  edits_dropped: false,
  tempo_alternative: 63.98,
  tempo_steady: true,
  meter: "4/4",
  meter_is_guess: true,
  measure_starts: Array.from({ length: MEASURES }, (_, i) => i * MEASURE_SECONDS),
  pickup_beats: 0,
  chords: edits ? editedChords(edits) : mockChords(),
  tuning_hz: 442.31,
  tuning_cents: 9.1,
  parts: partsOf(options).map((name) => ({ name, count: COUNTS[name] })),
  warnings: [
    "Ton kesin değil: Re majör de hemen hemen aynı ölçüde uyuyor.",
    "Tempo 128.0 yerine 64.0 de sayılabilir (yarım ya da iki kat); nota değerleri buna göre değişir, sesin hızı değişmez.",
    "4/4 ölçü ve ölçü başının yeri bir tahmindir; belirgin bir düzen bulunamadı.",
    "Zil kanalındaki güçlü vuruşlar crash, zayıflar ride yazılır; bu bir tahmindir. Açık ve kapalı hi-hat ayrılmaz.",
    ...(options.guitar ? ["Gitar tabındaki tel ve perdeler çalınabilir bir öneridir; kayıtta nerede çalındığı sesten bilinemez."] : []),
  ],
  files: notesFiles(title, options),
});

export function notesTab(title: string, part: NotePart = "bas"): string {
  const guitar = part === "gitar";
  const bar = (cells: string) => cells.padEnd(32, "-");
  const line = (n: number) => [
    `Ölçü ${n}  (${Math.floor((n * 1.875) / 60)}:${((n * 1.875) % 60).toFixed(1).padStart(4, "0")})`,
    `   ${"1       2       3       4       ".repeat(2)}`.trimEnd(),
    ...(guitar ? [`E |${bar("1---1---")}|${bar("0---0---")}|`, `B |${bar("3---3---")}|${bar("2---2---")}|`] : []),
    `G |${bar(guitar ? "2---2---" : "")}|${bar(guitar ? "2---2---" : "")}|`,
    `D |${bar("0---0-------3---")}|${bar("----------------0---")}|`,
    `A |${bar("--------3---")}|${bar("5---5---3---")}|`,
    `E |${bar("")}|${bar("------------------------1---")}|`,
    "",
  ];
  return [`${title} - ${part} tabı`, "Ton: Re minör · 128.0 vuruş/dk", `Akort (pesten tize): ${guitar ? "E2 A2 D3 G3 B3 E4" : "E1 A1 D2 G2"}`, "Sütun başına 1/16 nota; üstteki sayılar vuruşlardır.", "",
    ...Array.from({ length: 24 }, (_, i) => line(i * 2 + 1)).flat()].join("\n");
}

/** [pitches at once, length in sixteenths, "string/fret" of each]; no pitch = rest. */
type Event = [pitch: string, size: number, places?: string];

const BASS: Event[][] = [
  [["D3", 4, "2/0"], ["D3", 4, "2/0"], ["C3", 2, "3/3"], ["", 2], ["F3", 4, "2/3"]],
  [["D3", 4, "3/5"], ["D3", 4, "3/5"], ["C3", 2, "3/3"], ["D3", 2, "2/0"], ["F2", 4, "4/1"]],
  [["Bb2", 8, "3/1"], ["A2", 6, "3/0"], ["G4", 1, "1/12"], ["", 1]],
];
/** Written an octave above the sound, like the bass. */
const GUITAR: Event[][] = [
  [["D4 A4 D5 F5", 4, "4/0 3/2 2/3 1/1"], ["D4", 2, "4/0"], ["A4", 2, "3/2"], ["D4 A4 D5 F5", 8, "4/0 3/2 2/3 1/1"]],
  [["Bb3 F4 Bb4 D5", 6, "5/1 4/3 3/3 2/3"], ["", 2], ["F3 C4 F4 A4 C5 F5", 8, "6/1 5/3 4/3 3/2 2/1 1/1"]],
];
/** Right and left hand of each measure. */
const PIANO: [Event[], Event[]][] = [
  [[["F4 A4 D5", 8], ["A4", 4], ["F4", 4]], [["D3 A3", 8], ["D3", 8]]],
  [[["D4 F4 Bb4", 16]], [["Bb2", 4], ["F3", 4], ["Bb3", 8]]],
];
const VOICE: Event[][] = [
  [["", 4], ["A4", 4], ["Bb4", 2], ["A4", 2], ["G4", 4]],
  [["F4", 8], ["E4", 4], ["C#5", 4]],
  [["D5", 16]],
];
const DRUMS: Event[][] = [
  [["36 42", 2], ["42", 2], ["38 42", 2], ["42", 2], ["36 42", 2], ["36 42", 2], ["38 42", 2], ["42", 2]],
  [["36 49", 2], ["42", 2], ["38 42", 2], ["42", 2], ["36 51", 2], ["36 51", 2], ["38 51", 1], ["38", 1], ["47", 1], ["45", 1]],
];
/** Staff position and notehead per General MIDI number, as the engine writes them. */
const KIT: Record<string, [step: string, octave: number, cross: boolean, name: string]> = {
  36: ["F", 4, false, "Kick"], 38: ["C", 5, false, "Trampet"], 42: ["G", 5, true, "Hi-hat (kapalı)"], 45: ["A", 4, false, "Pes tom"],
  47: ["D", 5, false, "Orta tom"], 49: ["A", 5, true, "Zil"], 51: ["F", 5, true, "Ride"],
};
const TYPES: Record<number, string> = { 16: "whole", 8: "half", 6: "quarter", 4: "quarter", 2: "eighth", 1: "16th" };

/** MusicXML in the shape the engine writes it. */
export function notesXml(title: string, part: NotePart): string {
  const drums = part === "davul";
  const bass = part === "bas";
  const place = (name: string) => {
    if (drums) return `<unpitched><display-step>${KIT[name]![0]}</display-step><display-octave>${KIT[name]![1]}</display-octave></unpitched>`;
    const alter = { b: -1, "#": 1 }[name[1]!];
    return `<pitch><step>${name[0]}</step>${alter ? `<alter>${alter}</alter>` : ""}<octave>${name.at(-1)}</octave></pitch>`;
  };
  const strings = bass ? [["E", 1], ["A", 1], ["D", 2], ["G", 2]] : part === "gitar" ? [["E", 2], ["A", 2], ["D", 3], ["G", 3], ["B", 3], ["E", 4]] : [];
  const note = ([names, size, places]: Event, staff = 0) =>
    names.split(" ").map((name, i) =>
      `<note>${i ? "<chord/>" : ""}${name ? place(name) : "<rest/>"}<duration>${size}</duration>${drums && name ? `<instrument id="P1-I${name}"/>` : ""}` +
      `<voice>${staff || 1}</voice><type>${TYPES[size]}</type>${size === 6 ? "<dot/>" : ""}${drums && name && KIT[name]![2] ? "<notehead>x</notehead>" : ""}${staff ? `<staff>${staff}</staff>` : ""}` +
      `${places ? `<notations><technical><string>${places.split(" ")[i]!.split("/")[0]}</string><fret>${places.split(" ")[i]!.split("/")[1]}</fret></technical></notations>` : ""}</note>`,
    ).join("");
  const tuning = strings
    .map(([step, octave], i) => `<staff-tuning line="${i + 1}"><tuning-step>${step}</tuning-step><tuning-octave>${octave}</tuning-octave></staff-tuning>`).join("");
  const attributes =
    `<attributes><divisions>4</divisions>${drums ? "" : "<key><fifths>-1</fifths><mode>minor</mode></key>"}<time><beats>4</beats><beat-type>4</beat-type></time>${part === "piyano" ? "<staves>2</staves>" : ""}` +
    `<clef>${drums ? "<sign>percussion</sign>" : bass ? "<sign>F</sign><line>4</line>" : "<sign>G</sign><line>2</line>"}</clef>${part === "piyano" ? '<clef number="2"><sign>F</sign><line>4</line></clef>' : ""}` +
    `${strings.length ? `<staff-details>${tuning}</staff-details><transpose><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>` : ""}</attributes>` +
    `<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>128</per-minute></metronome></direction-type><sound tempo="128"/></direction>`;
  const harmony = (measure: number) =>
    drums ? "" : ["Dm", "Dm", "Bb", "A"].map((name) => `<harmony><root><root-step>${name[0]}</root-step>${name[1] === "b" ? "<root-alter>-1</root-alter>" : ""}</root><kind text="${name === "Dm" ? "m" : ""}">${name === "Dm" ? "minor" : "major"}</kind></harmony>`)[measure % 4]!;
  const instruments = drums
    ? Object.entries(KIT).map(([id, kit]) => `<score-instrument id="P1-I${id}"><instrument-name>${kit[3]}</instrument-name></score-instrument>`).join("") +
      Object.keys(KIT).map((id) => `<midi-instrument id="P1-I${id}"><midi-channel>10</midi-channel><midi-unpitched>${Number(id) + 1}</midi-unpitched></midi-instrument>`).join("")
    : "";
  const played = (i: number) => {
    if (part !== "piyano") {
      const bars = { bas: BASS, vokal: VOICE, davul: DRUMS, gitar: GUITAR }[part];
      return bars[i % bars.length]!.map((event) => note(event)).join("");
    }
    const [right, left] = PIANO[i % PIANO.length]!;
    return `${right.map((event) => note(event, 1)).join("")}<backup><duration>16</duration></backup>${left.map((event) => note(event, 2)).join("")}`;
  };
  const measures = Array.from({ length: MEASURES }, (_, i) => `<measure number="${i + 1}">${i ? "" : attributes}${harmony(i)}${played(i)}</measure>`);
  const name = title.replace(/[&<>]/g, (c) => `&#${c.charCodeAt(0)};`);
  return `<?xml version="1.0" encoding="UTF-8"?>\n<score-partwise version="4.0"><work><work-title>${name}</work-title></work>` +
    `<part-list><score-part id="P1"><part-name>${part}</part-name>${instruments}</score-part></part-list><part id="P1">${measures.join("\n")}</part></score-partwise>`;
}
