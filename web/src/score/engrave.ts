/** Draws MusicXML with alphaTab. Large; only ever loaded with a dynamic import. */
import * as alphaTab from "@coderline/alphatab/core";
import musicFont from "@coderline/alphatab/font/Bravura.woff2?url";
import { solfege } from "../lib/chords";
import type { System } from "../lib/score";

const TEXT = "Barlow";
/** Named in styles.css. */
const MUSIC = "stemlab-music";

const { Color, Font } = alphaTab.model;
const { NotationElement } = alphaTab;
const color = (gray: number) => new Color(gray, gray, gray);

let fonts: Promise<unknown> | undefined;
/** Texts are measured while engraving, so the fonts have to be there first. */
const loadFonts = () =>
  (fonts ??= (() => {
    const face = new FontFace(MUSIC, `url("${musicFont}")`);
    document.fonts.add(face);
    return Promise.all([face.load(), ...[400, 600].map((weight) => document.fonts.load(`${weight} 12px ${TEXT}`))]);
  })().catch((error: unknown) => {
    fonts = undefined;
    throw error;
  }));

export interface Sheet {
  /** Open strings from low to high, e.g. "E1"; empty without a tab staff. */
  tuning: string[];
  /** Lines of the score for a sheet of this width in pixels; `scale` 1 is the normal size. */
  engrave: (width: number, scale: number, naming: "tr" | "en") => System[];
}

export async function openSheet(xml: string): Promise<Sheet> {
  await loadFonts();
  const settings = new alphaTab.Settings();
  settings.core.engine = "svg";
  settings.core.enableLazyLoading = false;
  settings.display.padding = [12, 0]; // half a measure number reaches out of the staff
  const { resources } = settings.display;
  resources.tablatureFont = Font.withFamilyList([TEXT, "sans-serif"], 14, 0, 1);
  resources.barNumberFont = Font.withFamilyList([TEXT, "sans-serif"], 12);
  resources.elementFonts.set(NotationElement.EffectMarker, Font.withFamilyList([TEXT, "sans-serif"], 14, 0, 1));
  resources.elementFonts.set(NotationElement.EffectChordNames, Font.withFamilyList([TEXT, "sans-serif"], 14, 0, 1));
  resources.mainGlyphColor = color(24);
  resources.staffLineColor = color(140);
  resources.barSeparatorColor = color(70);
  resources.barNumberColor = color(100);
  // The page has its own heading.
  for (const element of [NotationElement.ScoreTitle, NotationElement.GuitarTuning, NotationElement.TrackNames, NotationElement.ChordDiagrams])
    settings.notation.elements.set(element, false);

  const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new TextEncoder().encode(withoutInnerChords(withStringCount(xml))), settings);
  score.stylesheet.barNumberDisplay = alphaTab.model.BarNumberDisplay.AllBars;
  const staff = score.tracks[0]!.staves[0]!;
  // A tuning alone reads as "tab only"; the bass is shown on both staves.
  staff.showStandardNotation = true;
  staff.standardNotationLineCount = 5;
  const tuning = staff.showTablature ? staff.stringTuning.tunings.map(noteName).reverse() : [];

  const symbols = new Map([...(staff.chords?.values() ?? [])].map((chord) => [chord, chord.name]));

  return {
    tuning,
    engrave(width, scale, naming) {
      for (const [chord, name] of symbols) chord.name = naming === "tr" ? solfege(name) : name;
      settings.display.scale = scale;
      const renderer = new alphaTab.rendering.ScoreRenderer(settings);
      const parts: alphaTab.rendering.RenderFinishedEventArgs[] = [];
      let failure: Error | undefined;
      renderer.partialRenderFinished.on((part) => void parts.push(part));
      renderer.error.on((error) => void (failure ??= error));
      renderer.width = Math.floor(width);
      renderer.renderScore(score, [0]);
      if (failure) throw failure;
      const bounds = renderer.boundsLookup!;
      const systems = parts
        .filter((part) => part.firstMasterBarIndex >= 0)
        .map((part) => ({
          svg: part.renderResult as string,
          width: part.width,
          height: part.height,
          first: part.firstMasterBarIndex,
          bars: Array.from({ length: part.lastMasterBarIndex - part.firstMasterBarIndex + 1 }, (_, k) => {
            const { x, y, w, h } = bounds.findMasterBarByIndex(part.firstMasterBarIndex + k)!.realBounds;
            return { x: x - part.x, y: y - part.y, width: w, height: h };
          }),
        }));
      renderer.destroy();
      return systems;
    },
  };
}

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const noteName = (pitch: number) => `${NAMES[pitch % 12]}${Math.floor(pitch / 12) - 1}`;

/** alphaTab takes the number of strings from the staff lines, which the file leaves at the five of the notes. */
const withStringCount = (xml: string) =>
  xml.replace("<staff-details>", `<staff-details><staff-lines>${xml.match(/<staff-tuning /g)?.length}</staff-lines>`);

/** alphaTab ignores the offset and would draw a chord that changes inside a held note too early; the chord grid has them all. */
const withoutInnerChords = (xml: string) => xml.replace(/<harmony\b(?:(?!<\/harmony>)[^])*<offset>(?:(?!<\/harmony>)[^])*<\/harmony>/g, "");
