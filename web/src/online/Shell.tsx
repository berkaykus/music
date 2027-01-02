import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { goOnline } from "../api/client";
import { Dialog } from "../components/ui";
import { Link, navigate, usePath } from "../lib/router";
import { online as o, t } from "../strings";
import { AccountMenu } from "./Account";
import { AuthError } from "./auth";
import type { EngineState } from "./engine";
import { useStore } from "./store";
import { engine, forgetAccount, getAuth, plan, searchEngine, send, signedUrl, upgrade, uploadTarget } from "./transport";
import "./online.css";

goOnline({ send, signedUrl, uploadTarget });
// Two texts of the app are about the local program.
t.app.offline = o.offline;
t.notes.models = o.models;

const DOWNLOAD = String(import.meta.env.VITE_STEMLAB_ENGINE_DOWNLOAD ?? "");
const SEARCH_MS = 5000;

/** Lets the app run only for a signed-in account with a working engine on this computer. */
export function Shell({ children }: { children: ReactNode }) {
  const auth = getAuth();
  const session = useStore(auth.session);
  const state = useStore(engine);
  const path = usePath();
  const [resumed, setResumed] = useState(false);
  const [linkError, setLinkError] = useState<string | null>(null);
  const account = session?.email;

  useEffect(() => {
    auth.resume().catch((e: Error) => setLinkError(e.message)).finally(() => setResumed(true));
  }, [auth]);
  useEffect(() => {
    if (account === undefined) return;
    void searchEngine();
    return forgetAccount;
  }, [account]);

  if (path === "/abonelik") return <Subscription />;
  if (!session) return resumed ? <SignIn notice={linkError} /> : null;
  if (state.kind !== "ready") return <EngineScreen state={state} />;
  return (
    <>
      {children}
      <AccountInBar />
      <UpgradePrompt />
    </>
  );
}

/** Placed into the app's own bar from here, so the app needs no knowledge of accounts. */
function AccountInBar() {
  const [bar, setBar] = useState<Element | null>(null);
  useEffect(() => setBar(document.querySelector(".app-bar")), []);
  return bar && createPortal(<AccountMenu />, bar);
}

const Gate = ({ children }: { children: ReactNode }) => (
  <main className="gate">
    <span className="wordmark">stemlab</span>
    {children}
  </main>
);

function SignIn({ notice }: { notice: string | null }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(notice);
  const [sentTo, setSentTo] = useState<string | null>(null);

  async function run(work: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setSentTo(null);
    try {
      await work();
    } catch (e) {
      setError(e instanceof AuthError ? e.message : o.signIn.failed);
    } finally {
      setBusy(false);
    }
  }
  const sendLink = () => {
    const address = email.trim();
    if (!address) return setError(o.signIn.needEmail);
    void run(async () => {
      await getAuth().sendLink(address);
      setSentTo(address);
    });
  };

  return (
    <Gate>
      <h1>{o.signIn.heading}</h1>
      <p className="muted">{o.signIn.lead}</p>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void run(() => getAuth().signIn(email.trim(), password));
        }}
      >
        <label className="field">
          <span className="field-label">{o.signIn.email}</span>
          <input type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label className="field">
          <span className="field-label">{o.signIn.password}</span>
          <input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        </label>
        {error && <p className="error-box" role="alert">{error}</p>}
        <button type="submit" className="button primary" disabled={busy}>{o.signIn.submit}</button>
        <span className="gate-or">{o.signIn.or}</span>
        <button type="button" className="button" disabled={busy} onClick={sendLink}>{o.signIn.link}</button>
        {sentTo ? <p role="status">{o.signIn.linkSent(sentTo)}</p> : <p className="hint">{o.signIn.linkHint}</p>}
      </form>
    </Gate>
  );
}

function EngineScreen({ state }: { state: Exclude<EngineState, { kind: "ready" }> }) {
  const [trying, setTrying] = useState(false);
  const { kind } = state;
  // Once the user starts the engine, the page goes on by itself.
  useEffect(() => {
    if (kind !== "missing" && kind !== "outdated") return;
    const timer = setInterval(() => document.hidden || void searchEngine(), SEARCH_MS);
    return () => clearInterval(timer);
  }, [kind]);

  if (kind === "searching")
    return (
      <Gate>
        <h1>{o.engine.searching}</h1>
        <p className="muted">{o.engine.allow}</p>
      </Gate>
    );

  const retry = (
    <button
      type="button"
      className="button primary"
      disabled={trying}
      onClick={() => {
        setTrying(true);
        void searchEngine().finally(() => setTrying(false));
      }}
    >
      {trying ? o.engine.trying : o.engine.retry}
    </button>
  );
  const download = <a className="button" href={DOWNLOAD}>{o.engine.download}</a>;

  if (kind === "outdated")
    return (
      <Gate>
        <h1>{o.engine.outdated}</h1>
        <p>{o.engine.outdatedHint(state.version)}</p>
        <div className="actions">{retry}{download}</div>
      </Gate>
    );
  if (kind === "denied")
    return (
      <Gate>
        <h1>{o.engine.denied}</h1>
        <p>{o.engine.deniedHint}</p>
        <ol>{o.engine.deniedSteps.map((step) => <li key={step}>{step}</li>)}</ol>
        <div className="actions">{retry}</div>
      </Gate>
    );
  return (
    <Gate>
      <h1>{o.engine.missing}</h1>
      <p>{o.engine.what}</p>
      <div className="gate-steps">
        <section>
          <h2>{o.engine.installed}</h2>
          <p>{o.engine.installedHint}</p>
        </section>
        <section>
          <h2>{o.engine.notInstalled}</h2>
          <p>{o.engine.notInstalledHint}</p>
        </section>
      </div>
      <div className="actions">{retry}{download}</div>
      <p className="hint">{o.engine.allow}</p>
    </Gate>
  );
}

function UpgradePrompt() {
  const wanted = useStore(upgrade);
  if (!wanted) return null;
  const close = () => upgrade.set(null);
  const limit = wanted.reason === "limit";
  return (
    <Dialog title={limit ? o.upgrade.limit : o.upgrade.plan} className="confirm" onClose={close}>
      <p>{limit ? o.upgrade.limitBody(wanted.limit) : o.upgrade.planBody(o.upgrade.features[wanted.feature])}</p>
      <div className="dialog-actions">
        <button type="button" className="button" onClick={close}>{o.upgrade.later}</button>
        <button type="button" className="button primary" onClick={() => (close(), navigate("/abonelik"))}>{o.upgrade.go}</button>
      </div>
    </Dialog>
  );
}

/** Placeholder until a payment provider is chosen. */
function Subscription() {
  const current = useStore(plan);
  return (
    <Gate>
      <h1>{o.subscription.heading}</h1>
      {current && <p>{o.subscription.current(current.label)}</p>}
      <p>{o.subscription.body}</p>
      <div className="actions"><Link href="/" className="button">{o.subscription.back}</Link></div>
    </Gate>
  );
}
