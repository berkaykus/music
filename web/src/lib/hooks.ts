import { useCallback, useEffect, useState } from "react";
import { ApiError, api, streamUrlOnline } from "../api/client";
import type { Job } from "../api/types";

export const isActive = (job: Job) => job.status === "queued" || job.status === "running";

const RETRY_MS = 3000;

/** Follows one job: first a plain read, then the event stream for as long as the job is active. */
export function useJob(id: string) {
  const [job, setJob] = useState<Job | null>(null);
  const [missing, setMissing] = useState(false);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let closed = false;
    let stream: EventSource | null = null;
    let retry = 0;

    const again = () => {
      if (closed) return;
      setOffline(true);
      clearTimeout(retry);
      retry = window.setTimeout(connect, RETRY_MS);
    };

    async function connect() {
      try {
        const current = await api.job(id);
        if (closed) return;
        setJob(current);
        setOffline(false);
        if (!isActive(current)) return;
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) setMissing(true);
        else again();
        return;
      }
      if (__ONLINE__) {
        const url = await streamUrlOnline(api.eventsUrl(id)).catch(() => null);
        if (closed) return;
        if (!url) return again();
        stream = new EventSource(url);
      } else stream = new EventSource(api.eventsUrl(id));
      stream.addEventListener("job", (event) => {
        const next = JSON.parse((event as MessageEvent<string>).data) as Job;
        setJob(next);
        // The server ends the stream after the last event; without this the browser would reconnect.
        if (!isActive(next)) stream?.close();
      });
      stream.onerror = () => {
        stream?.close();
        again();
      };
    }

    void connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      stream?.close();
    };
  }, [id]);

  return { job, setJob, missing, offline };
}

/** Job list, refreshed while any job is active. */
export function useJobs() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [failed, setFailed] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setJobs(await api.jobs());
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }, []);

  const poll = failed || (jobs?.some(isActive) ?? false);
  useEffect(() => void refresh(), [refresh]);
  useEffect(() => {
    if (!poll) return;
    const timer = setInterval(() => void refresh(), RETRY_MS);
    return () => clearInterval(timer);
  }, [poll, refresh]);

  return { jobs, failed, refresh };
}

/** Current time, updated every second while `running`. */
export function useNow(running: boolean) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!running) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [running]);
  return now;
}

export function useTitle(title: string) {
  useEffect(() => {
    document.title = title;
    return () => void (document.title = "stemlab");
  }, [title]);
}

/** Asks before the tab is closed while a transfer is under way. */
export function useLeaveWarning(active: boolean) {
  useEffect(() => {
    if (!active) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    addEventListener("beforeunload", warn);
    return () => removeEventListener("beforeunload", warn);
  }, [active]);
}
