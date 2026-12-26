import { useState } from "react";
import { api } from "../api/client";
import type { Job } from "../api/types";
import { forgetMix } from "../lib/mix-storage";
import { errorText } from "../lib/format";
import { isActive } from "../lib/hooks";
import { t } from "../strings";
import { Dialog } from "./ui";

export function DeleteJob({ job, onClose, onDeleted }: { job: Job; onClose: () => void; onDeleted: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function remove() {
    setBusy(true);
    try {
      await api.remove(job.id);
      forgetMix(job.id);
      onDeleted();
    } catch (e) {
      setError(errorText(e));
      setBusy(false);
    }
  }

  return (
    <Dialog title={t.history.confirmTitle} className="confirm" locked={busy} onClose={onClose}>
      <p>{t.history.confirmBody(job.title)}</p>
      {isActive(job) && <p>{t.history.confirmRunning}</p>}
      {error && <p className="error-text" role="alert">{error}</p>}
      <div className="dialog-actions">
        <button type="button" className="button" onClick={onClose} disabled={busy}>{t.history.keep}</button>
        <button type="button" className="button danger" onClick={() => void remove()} disabled={busy}>{busy ? t.history.removing : t.history.confirm}</button>
      </div>
    </Dialog>
  );
}
