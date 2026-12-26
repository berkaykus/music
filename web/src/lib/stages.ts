import type { Job } from "../api/types";

const SPLITS = ["split_drums", "split_vocals", "split_other"] as const;
const isSplit = (stage: string) => stage.startsWith("split_");

/**
 * Steps shown for a job and the one it is in (-1 = unknown).
 *
 * With automatic splitting nobody knows in advance which stems will be divided, so those stages
 * share one step; naming each would tick off splits that never ran.
 */
export function jobStages(job: Pick<Job, "stage" | "progress" | "options">): { stages: string[]; reached: number } {
  const { stage, options } = job;
  const splits = options.auto_split ? ["split"] : SPLITS.filter((s) => s === stage || options[s]);
  const stages = ["decode", "separate", ...splits, "finalize"];
  // With extra splits the engine reports "finalize" twice: once after writing the main stems, before
  // the splits, and once at the end. Only the last 3 % is the real end, so steps never run backwards.
  const early = stage === "finalize" && splits.length > 0 && job.progress < 0.97;
  const current = early ? "separate" : options.auto_split && isSplit(stage) ? "split" : stage;
  return { stages, reached: stages.indexOf(current) };
}
