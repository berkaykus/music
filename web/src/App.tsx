import { useEffect, useState } from "react";
import { api } from "./api/client";
import { Settings } from "./components/Settings";
import type { Health } from "./api/types";
import { Link, usePath } from "./lib/router";
import { percent } from "./lib/format";
import { gpuState, refreshSystem, useSystem } from "./lib/system";
import { HomePage } from "./pages/HomePage";
import { JobPage } from "./pages/JobPage";
import { t } from "./strings";

/** undefined = not known yet, null = unreachable */
function useHealth() {
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  useEffect(() => {
    let timer = 0;
    let closed = false;
    const check = async () => {
      const next = await api.health().catch(() => null);
      if (closed) return;
      setHealth(next);
      // Aygıt arka planda belirlenir; hazır olana dek sık sor.
      const settled = next && next.ready !== false;
      timer = window.setTimeout(() => void check(), settled ? 30_000 : 2000);
    };
    void check();
    return () => {
      closed = true;
      clearTimeout(timer);
    };
  }, []);
  return health;
}

const SETTINGS = "#ayarlar";

/** The panel is part of the address, so a reload during an installation opens it again. */
function useSettingsPanel() {
  const [open, setOpen] = useState(location.hash === SETTINGS);
  const show = (on: boolean) => {
    history.replaceState(history.state, "", location.pathname + (on ? SETTINGS : ""));
    setOpen(on);
  };
  return [open, show] as const;
}

export function App() {
  const system = useSystem();
  const [settings, showSettings] = useSettingsPanel();
  const path = usePath();
  const health = useHealth();
  const online = !!health;
  useEffect(() => {
    if (online) void refreshSystem();
  }, [online]);
  const jobId = /^\/jobs\/([^/]+)\/?$/.exec(path)?.[1];
  return (
    <>
      <header className="app-bar">
        <Link href="/" className="wordmark">stemlab</Link>
        {health && (
          <span className="device">
            <b>{t.app.device(health.device, health.device_name)}</b>
            <span>{health.device_name}</span>
          </span>
        )}
        <button type="button" className="button small" onClick={() => showSettings(true)}>
          {t.settings.open}
          {system && gpuState(system) === "installing" && <span className="num"> {percent(system.gpu_pack.task.progress)}</span>}
        </button>
      </header>
      {health === null && <p className="offline" role="status">{t.app.offline}</p>}
      {jobId ? (
        <JobPage key={jobId} id={decodeURIComponent(jobId)} />
      ) : path === "/" ? (
        <HomePage device={health?.device} onSettings={() => showSettings(true)} />
      ) : (
        <main className="page notice">
          <h1>{t.app.notFound}</h1>
          <Link href="/" className="button">{t.app.allJobs}</Link>
        </main>
      )}
      {settings && <Settings onClose={() => showSettings(false)} />}
    </>
  );
}
