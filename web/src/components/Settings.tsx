import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { FolderName, System } from "../api/types";
import { bytes, errorText, percent } from "../lib/format";
import { gpuState, lowSpace, packSpace, refreshSystem, setSystem, useSystem } from "../lib/system";
import { t } from "../strings";
import { OpenFolderButton } from "./SaveNotice";
import { Dialog } from "./ui";

export function Settings({ onClose }: { onClose: () => void }) {
  const system = useSystem();
  const [failed, setFailed] = useState(false);
  // Disk use changes with every job, so it is read again each time the panel opens.
  useEffect(() => void refreshSystem().finally(() => setFailed(true)), []);

  return (
    <Dialog title={t.settings.heading} className="settings" onClose={onClose}>
      {system ? (
        <>
          <section>
            <h3>{t.settings.program}</h3>
            <dl>
              <dt>{t.settings.version}</dt>
              <dd className="num">stemlab {system.version}</dd>
              <dt>{t.settings.device}</dt>
              <dd>
                {t.app.device(system.device, system.device_name)}
                <span className="muted"> {system.device_name}</span>
              </dd>
            </dl>
          </section>
          {!__ONLINE__ && <GpuPack system={system} />}
          <Storage system={system} />
        </>
      ) : (
        <p className={failed ? "error-text" : "muted"}>{failed ? t.settings.unavailable : t.settings.loading}</p>
      )}
      <div className="dialog-actions">
        <button type="button" className="button" onClick={onClose}>{t.export.close}</button>
      </div>
    </Dialog>
  );
}

function GpuPack({ system }: { system: System }) {
  const { gpu_pack: pack } = system;
  const state = gpuState(system);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [removed, setRemoved] = useState(false);
  const card = pack.gpu_name ?? "NVIDIA";
  const canInstall = state === "available" || state === "error";
  const tight = canInstall && system.disk.free_bytes < packSpace(system);

  // A cancelled installation keeps running until the installer has stopped.
  useEffect(() => {
    if (state !== "installing") setCancelling(false);
  }, [state]);

  async function run(action: () => Promise<System>) {
    setBusy(true);
    setError(null);
    try {
      setSystem(await action());
      return true;
    } catch (e) {
      setError(errorText(e));
      await refreshSystem(); // e.g. 409: an installation is already under way
      return false;
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <h3>{t.gpu.heading}</h3>
      <p className="muted">{t.gpu.what}</p>
      <div className="gpu-state" data-state={state}>
        {state === "installing" ? (
          <>
            <p role="status">
              <strong className="num">{percent(pack.task.progress)}</strong> {pack.task.message}
            </p>
            <progress max={1} value={pack.task.progress} aria-label={t.gpu.heading} />
            <p className="muted">{t.gpu.background}</p>
          </>
        ) : (
          <p role="status"><strong>{removed && (state === "active" || state === "unusable" || state === "broken") ? t.gpu.removedUntilRestart : t.gpu.states[state](card)}</strong></p>
        )}
        {state === "error" && <p className="error-box server-text">{pack.task.message || t.failed.unknown}</p>}
        {state === "available" && pack.task.state === "cancelled" && <p className="muted">{t.gpu.cancelled}</p>}
        {canInstall && <p className="muted">{t.gpu.size(bytes(pack.download_mb * 1e6), bytes(packSpace(system)))}</p>}
        {tight && <p className="warning">{t.gpu.tight(bytes(system.disk.free_bytes))}</p>}
        {error && <p className="error-text" role="alert">{error}</p>}
        <div className="actions">
          {canInstall && (
            <button type="button" className="button primary" disabled={busy} onClick={() => void run(api.gpuInstall)}>
              {state === "error" ? t.upload.retry : t.gpu.install}
            </button>
          )}
          {state === "installing" && (
            <button type="button" className="button" disabled={cancelling} onClick={async () => {
              setCancelling(true);
              if (!(await run(api.gpuCancel))) setCancelling(false);
            }}>
              {cancelling ? t.progress.cancelling : t.gpu.cancel}
            </button>
          )}
          {pack.installed && state !== "installing" && (
            <button type="button" className="button" disabled={busy} onClick={() => setRemoving(true)}>{t.gpu.remove}</button>
          )}
        </div>
      </div>
      {removing && (
        <Dialog title={t.gpu.removeTitle} className="confirm" locked={busy} onClose={() => setRemoving(false)}>
          <p>{t.gpu.removeBody}</p>
          <div className="dialog-actions">
            <button type="button" className="button" disabled={busy} onClick={() => setRemoving(false)}>{t.history.keep}</button>
            <button
              type="button"
              className="button danger"
              disabled={busy}
              onClick={async () => {
                if (await run(api.gpuRemove)) setRemoved(true);
                setRemoving(false);
              }}
            >
              {t.gpu.remove}
            </button>
          </div>
        </Dialog>
      )}
    </section>
  );
}

function Storage({ system }: { system: System }) {
  const { paths, disk } = system;
  const rows: [FolderName, number | null][] = [
    ["data", disk.jobs_bytes],
    ["models", disk.models_bytes],
    ["logs", null],
  ];
  return (
    <section>
      <h3>{t.storage.heading}</h3>
      <ul className="folders">
        {rows.map(([name, size]) => (
          <li key={name}>
            <span className="folder-text">
              <strong>{t.storage.names[name]}</strong>
              {size !== null && <span className="num"> {size > 0 ? bytes(size) : t.storage.empty}</span>}
              <span className="path">{paths[name]}</span>
            </span>
            {system.desktop && <OpenFolderButton target={{ which: name }} label={`${t.storage.names[name]}: ${t.save.openFolder}`} />}
          </li>
        ))}
      </ul>
      <p>{t.storage.free(bytes(disk.free_bytes))}</p>
      {lowSpace(system) && <p className="warning" role="alert">{t.storage.low}</p>}
      <p className="muted">{t.storage.hint}</p>
    </section>
  );
}
