import { useEffect, useState } from "react";
import { api } from "./api/client";
import type { Health } from "./api/types";
import { Link, usePath } from "./lib/router";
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
      timer = window.setTimeout(() => void check(), next ? 30_000 : 3000);
    };
    void check();
    return () => {
      closed = true;
      clearTimeout(timer);
    };
  }, []);
  return health;
}

export function App() {
  const path = usePath();
  const health = useHealth();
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
      </header>
      {health === null && <p className="offline" role="status">{t.app.offline}</p>}
      {jobId ? (
        <JobPage key={jobId} id={decodeURIComponent(jobId)} />
      ) : path === "/" ? (
        <HomePage device={health?.device} />
      ) : (
        <main className="page notice">
          <h1>{t.app.notFound}</h1>
          <Link href="/" className="button">{t.app.allJobs}</Link>
        </main>
      )}
    </>
  );
}
