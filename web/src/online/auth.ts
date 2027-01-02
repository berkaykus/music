import { online as o } from "../strings";
import { Store } from "./store";

export interface Session {
  email: string;
  token: string;
  refreshToken: string | null;
  /** ms since 1970; null: does not end */
  expiresAt: number | null;
}

/** `message` is shown to the user. */
export class AuthError extends Error {}

/** What the sign-in screen and the permit manager need from an account service. */
export interface Auth {
  readonly session: Store<Session | null>;
  /** Completes a sign-in that returned through an e-mail link. */
  resume(): Promise<void>;
  signIn(email: string, password: string): Promise<void>;
  sendLink(email: string): Promise<void>;
  signOut(): Promise<void>;
  /** A token the site accepts now, or null when the user has to sign in again. `renew` skips the kept one. */
  token(renew?: boolean): Promise<string | null>;
}

const SESSION_KEY = "stemlab.session";
const VERIFIER_KEY = "stemlab.link";
const RENEW_BEFORE_MS = 60_000;

const readSession = (storage: Storage): Session | null => {
  try {
    return JSON.parse(storage.getItem(SESSION_KEY) ?? "null") as Session | null;
  } catch {
    return null;
  }
};

/** In the browser only, for development and tests: every password but "yanlis" is accepted. */
export class FakeAuth implements Auth {
  readonly session: Store<Session | null>;
  constructor(private readonly storage: Storage) {
    this.session = new Store(readSession(storage));
  }
  async resume() {}
  async signIn(email: string, password: string) {
    if (password === "yanlis") throw new AuthError(o.signIn.wrong);
    const session = { email, token: `fake:${email}`, refreshToken: null, expiresAt: null };
    this.storage.setItem(SESSION_KEY, JSON.stringify(session));
    this.session.set(session);
  }
  async sendLink() {}
  async signOut() {
    this.storage.removeItem(SESSION_KEY);
    this.session.set(null);
  }
  async token() {
    return this.session.get()?.token ?? null;
  }
}

interface TokenAnswer {
  access_token: string;
  refresh_token: string;
  expires_in: number;
  user?: { email?: string };
}

const base64url = (bytes: Uint8Array) =>
  btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");

/**
 * Supabase Auth over its REST endpoints. Five calls are needed, so the official client is not added.
 * E-mail links use PKCE: the link alone is worthless in another browser.
 */
export class SupabaseAuth implements Auth {
  readonly session: Store<Session | null>;
  private renewing: Promise<string | null> | null = null;

  constructor(
    private readonly url: string,
    private readonly key: string,
    private readonly storage: Storage,
    private readonly now: () => number = Date.now,
  ) {
    this.session = new Store(readSession(storage));
  }

  private async call(path: string, body: unknown, token?: string): Promise<unknown> {
    if (!this.url || !this.key) throw new AuthError(o.signIn.notConfigured);
    let response: Response;
    try {
      response = await fetch(`${this.url.replace(/\/+$/, "")}/auth/v1/${path}`, {
        method: "POST",
        headers: { apikey: this.key, "content-type": "application/json", ...(token ? { authorization: `Bearer ${token}` } : {}) },
        body: JSON.stringify(body),
      });
    } catch {
      throw new AuthError(o.signIn.unreachable);
    }
    const answer = (await response.json().catch(() => null)) as { error_code?: string; error?: string } | null;
    if (response.ok) return answer;
    const code = answer?.error_code ?? answer?.error;
    if (response.status === 429) throw new AuthError(o.signIn.tooMany);
    if (code === "invalid_credentials" || code === "invalid_grant") throw new AuthError(o.signIn.wrong);
    if (code === "email_not_confirmed") throw new AuthError(o.signIn.notConfirmed);
    throw new AuthError(o.signIn.failed);
  }

  private keep(answer: TokenAnswer, email = ""): string {
    const session: Session = {
      email: answer.user?.email ?? email,
      token: answer.access_token,
      refreshToken: answer.refresh_token,
      expiresAt: this.now() + answer.expires_in * 1000,
    };
    this.storage.setItem(SESSION_KEY, JSON.stringify(session));
    this.session.set(session);
    return session.token;
  }

  private forget() {
    this.storage.removeItem(SESSION_KEY);
    this.session.set(null);
  }

  async resume() {
    const query = new URLSearchParams(location.search);
    const code = query.get("code");
    if (!code && !query.has("error_code")) return;
    history.replaceState(null, "", location.pathname);
    const verifier = this.storage.getItem(VERIFIER_KEY);
    this.storage.removeItem(VERIFIER_KEY);
    if (!code || !verifier) throw new AuthError(o.signIn.badLink);
    try {
      this.keep((await this.call("token?grant_type=pkce", { auth_code: code, code_verifier: verifier })) as TokenAnswer);
    } catch {
      throw new AuthError(o.signIn.badLink);
    }
  }

  async signIn(email: string, password: string) {
    this.keep((await this.call("token?grant_type=password", { email, password })) as TokenAnswer, email);
  }

  async sendLink(email: string) {
    const verifier = base64url(crypto.getRandomValues(new Uint8Array(48)));
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier));
    await this.call(`otp?redirect_to=${encodeURIComponent(location.origin)}`, {
      email,
      create_user: true,
      code_challenge: base64url(new Uint8Array(digest)),
      code_challenge_method: "s256",
    });
    this.storage.setItem(VERIFIER_KEY, verifier);
  }

  async signOut() {
    const token = this.session.get()?.token;
    this.forget();
    if (token) await this.call("logout?scope=local", {}, token).catch(() => undefined);
  }

  token(renew = false): Promise<string | null> {
    const session = this.session.get();
    if (!session) return Promise.resolve(null);
    if (!renew && this.now() < (session.expiresAt ?? Infinity) - RENEW_BEFORE_MS) return Promise.resolve(session.token);
    return (this.renewing ??= this.renew(session).finally(() => (this.renewing = null)));
  }

  private async renew(session: Session): Promise<string | null> {
    // Another tab may have renewed it already; a refresh token is valid only once.
    const stored = readSession(this.storage);
    if (stored && stored.token !== session.token && this.now() < (stored.expiresAt ?? 0) - RENEW_BEFORE_MS) {
      this.session.set(stored);
      return stored.token;
    }
    try {
      return this.keep((await this.call("token?grant_type=refresh_token", { refresh_token: session.refreshToken })) as TokenAnswer, session.email);
    } catch (error) {
      // No connection is not a reason to sign the user out.
      if (error instanceof AuthError && [o.signIn.unreachable, o.signIn.tooMany].includes(error.message)) throw error;
      this.forget();
      return null;
    }
  }
}
