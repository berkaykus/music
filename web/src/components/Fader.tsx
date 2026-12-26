import { dbToFader, faderToDb } from "../audio/mix";
import { db } from "../lib/format";
import { t } from "../strings";

export function Fader({ label, level, onChange }: { label: string; level: number; onChange: (db: number) => void }) {
  return (
    <span className="fader">
      <input
        type="range"
        min={0}
        max={100}
        step={1}
        value={dbToFader(level)}
        aria-label={label}
        aria-valuetext={`${db(level)} dB`}
        title={t.mixer.levelHint}
        onChange={(e) => onChange(faderToDb(e.target.valueAsNumber))}
        onDoubleClick={() => onChange(0)}
      />
      <output className="num">{db(level)}</output>
    </span>
  );
}
