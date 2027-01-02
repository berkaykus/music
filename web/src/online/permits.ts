export type Feature = "separate" | "studio" | "notes" | "pitch";

export interface IssuedPermit {
  permit: string;
  expiresIn: number;
}

/** Renewed this long before the end, so a request does not arrive with a permit that just ended. */
const MARGIN_MS = 60_000;

/**
 * Keeps the permits of the signed-in account. `null` is the plain one, enough for reading. One with a
 * feature starts a single job; it is kept until a job really started, since the site counts each one.
 */
export class PermitManager {
  private readonly kept = new Map<Feature | null, { permit: string; until: number }>();
  private readonly asking = new Map<Feature | null, Promise<string>>();
  private epoch = 0;

  constructor(
    private readonly issue: (feature: Feature | null) => Promise<IssuedPermit>,
    private readonly now: () => number = Date.now,
  ) {}

  get(feature: Feature | null): Promise<string> {
    const known = this.kept.get(feature);
    if (known && this.now() < known.until) return Promise.resolve(known.permit);
    const running = this.asking.get(feature);
    if (running) return running;
    const epoch = this.epoch;
    const request: Promise<string> = this.issue(feature)
      .then(({ permit, expiresIn }) => {
        if (epoch === this.epoch) this.kept.set(feature, { permit, until: this.now() + expiresIn * 1000 - MARGIN_MS });
        return permit;
      })
      .finally(() => {
        if (this.asking.get(feature) === request) this.asking.delete(feature);
      });
    this.asking.set(feature, request);
    return request;
  }

  /** The permit was used up or refused; the next request asks for a new one. */
  drop(feature: Feature | null) {
    this.kept.delete(feature);
  }

  /** Another account or another engine: an answer still on its way is not kept either. */
  clear() {
    this.epoch++;
    this.kept.clear();
    this.asking.clear();
  }
}
