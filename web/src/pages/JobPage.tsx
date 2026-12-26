import { useState, type ReactNode } from "react";
import { api } from "../api/client";
import type { Job } from "../api/types";
import { DeleteJob } from "../components/DeleteJob";
import { Mixer } from "../components/Mixer";
import { Icon } from "../components/ui";
import { clock, errorText, percent } from "../lib/format";
import { isActive, useJob, useNow, useTitle } from "../lib/hooks";
import { Link, navigate } from "../lib/router";
import { t } from "../strings";

const BackLink = () => (
  <Link href="/" className="back">
    <Icon name="back" />
    {t.app.allJobs}
  </Link>
);

export function JobPage({ id }: { id: string }) {
  const { job, setJob, missing, offline } = useJob(id);
  useTitle(!job ? "stemlab" : isActive(job) ? `${percent(job.progress)} ${job.title}` : `${job.title} – stemlab`);

  if (missing)
    return (
      <main className="page notice">
        <h1>{t.failed.missing}</h1>
        <Link href="/" className="button">{t.app.allJobs}</Link>
      </main>
    );
  if (!job)
    return (
      <main className="page">
        <BackLink />
        <p className="muted">{t.progress.loading}</p>
      </main>
    );
  if (job.status === "done") return <Mixer job={job} back={<BackLink />} />;
  return (
    <main className="page job">
      <BackLink />
      {isActive(job) ? <Progress job={job} offline={offline} onChange={setJob} /> : <Ended job={job} />}
    </main>
  );
}

function Progress({ job, offline, onChange }: { job: Job; offline: boolean; onChange: (job: Job) => void }) {
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const now = useNow(true);
  const queued = job.status === "queued";
  // There is no stage for the first-use model download; the engine's message is the only sign of it.
  const downloading = !queued && /^Model indiriliyor/i.test(job.message);
  const stages = ["decode", "separate", "split_drums", "split_vocals", "finalize"].filter(
    (s) => !s.startsWith("split_") || s === job.stage || job.options[s as "split_drums" | "split_vocals"],
  );
  // With extra splits the engine reports "finalize" twice: once after writing the main stems, before
  // the splits, and once at the end. Only the last 3 % is the real end, so steps never run backwards.
  const early = job.stage === "finalize" && stages.length > 3 && job.progress < 0.97;
  const reached = stages.indexOf(early ? "separate" : job.stage);

  async function cancel() {
    setCancelling(true);
    setError(null);
    try {
      // A running job usually comes back still "running"; "cancelled" follows on the event stream,
      // which unmounts this view. Until then the button stays busy.
      onChange(await api.cancel(job.id));
    } catch (e) {
      setError(errorText(e));
      setCancelling(false);
    }
  }

  return (
    <section className="progress-view">
      <h1>{job.title}</h1>
      <p className="progress-message" role="status">
        {queued ? t.progress.queued(job.queue_position) : job.message}
        {downloading && <small>{t.progress.download}</small>}
      </p>
      <div className="progress-figure" aria-hidden="true">{queued ? t.status.queued : percent(job.progress)}</div>
      <progress max={1} value={queued ? 0 : job.progress} aria-label={t.progress.label} />
      <ol className="stages">
        {stages.map((stage, i) => (
          <li key={stage} data-state={queued ? undefined : i < reached ? "past" : i === reached ? "now" : undefined}>
            {t.progress.stages[stage] ?? stage}
          </li>
        ))}
      </ol>
      <div className="progress-foot">
        <span>
          {t.progress.elapsed} <b className="num">{clock((now - Date.parse(job.started_at ?? job.created_at)) / 1000)}</b>
        </span>
        <button type="button" className="button" onClick={() => void cancel()} disabled={cancelling}>
          {cancelling ? t.progress.cancelling : t.progress.cancel}
        </button>
      </div>
      {error && <p className="error-box" role="alert">{error}</p>}
      <p className="muted" role="status">{offline ? t.progress.reconnecting : t.progress.safe}</p>
    </section>
  );
}

function Ended({ job }: { job: Job }): ReactNode {
  const [deleting, setDeleting] = useState(false);
  const failed = job.status === "error";
  return (
    <section className="ended">
      <p className="ended-title">{job.title}</p>
      <h1>{failed ? t.failed.heading : t.failed.cancelled}</h1>
      {failed ? (
        <p className="error-box" role="alert">{job.error ?? t.failed.unknown}</p>
      ) : (
        <p className="muted">{t.failed.cancelledBody}</p>
      )}
      <div className="actions">
        <Link href="/" className="button primary">{t.failed.again}</Link>
        <button type="button" className="button" onClick={() => setDeleting(true)}>{t.failed.remove}</button>
      </div>
      {deleting && <DeleteJob job={job} onClose={() => setDeleting(false)} onDeleted={() => navigate("/", true)} />}
    </section>
  );
}
