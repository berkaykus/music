import { useState } from "react";
import { api } from "../api/client";
import type { FolderName } from "../api/types";
import { errorText } from "../lib/format";
import type { StemSave } from "../lib/save";
import { t } from "../strings";
import { Icon } from "./ui";

export function OpenFolderButton({ target, label }: { target: { path: string } | { which: FolderName }; label?: string }) {
  const [error, setError] = useState<string | null>(null);
  return (
    <>
      <button
        type="button"
        className="button small"
        aria-label={label}
        onClick={() => {
          setError(null);
          api.openFolder(target).catch((e: unknown) => setError(errorText(e)));
        }}
      >
        {t.save.openFolder}
      </button>
      {error && <span className="error-text" role="alert">{error}</span>}
    </>
  );
}

export function Warnings({ list }: { list: string[] }) {
  if (list.length === 0) return null;
  return (
    <ul className="warning-list">
      {list.map((w) => <li key={w}>{w}</li>)}
    </ul>
  );
}

/** Outcome of the per-stem save button, shown just above the transport. */
export function SaveNotice({ state, onClose }: { state: StemSave; onClose: () => void }) {
  const running = state.kind === "picking" || state.kind === "busy";
  return (
    <div className="save-notice" role="status">
      <div className="save-text">
        {state.kind === "picking" && t.save.picking}
        {state.kind === "busy" && t.save.saving(state.stem.label)}
        {state.kind === "error" && <span className="error-text">{t.save.failed(state.stem.label)} {state.message}</span>}
        {state.kind === "done" && (state.folder ? t.save.written(state.file, state.folder) : t.save.downloaded(state.file))}
        {state.kind === "done" && <Warnings list={state.warnings} />}
      </div>
      {running && <progress aria-label={t.save.saving(state.stem.label)} />}
      {state.kind === "done" && state.folder && <OpenFolderButton target={{ path: state.folder }} />}
      {!running && (
        <button type="button" className="icon-button" aria-label={t.export.close} onClick={onClose}>
          <Icon name="close" />
        </button>
      )}
    </div>
  );
}
