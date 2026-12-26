import { describe, expect, it } from "vitest";
import { filenameFrom, warningsFrom } from "../src/api/client";
import type { System } from "../src/api/types";
import { gpuState } from "../src/lib/system";

const pack = (over: Partial<System["gpu_pack"]>, state: System["gpu_pack"]["task"]["state"] = "idle") =>
  ({
    gpu_pack: {
      supported: true, nvidia_detected: true, gpu_name: "RTX", installed: false, active: false, needs_restart: false,
      version: null, download_mb: 2600, ...over, task: { state, progress: 0, message: "" },
    },
  }) as System;

describe("gpuState", () => {
  it.each([
    [pack({}), "available"],
    [pack({}, "cancelled"), "available"],
    [pack({}, "running"), "installing"],
    [pack({}, "error"), "error"],
    [pack({ nvidia_detected: false }), "no-card"],
    [pack({ supported: false, nvidia_detected: false }), "unsupported"],
    [pack({ installed: true, needs_restart: true }, "done"), "restart"],
    [pack({ installed: true, active: true }, "done"), "active"],
    [pack({ installed: true, broken: true }), "broken"],
    [pack({ installed: true, broken: true, cuda_unavailable: true }, "error"), "broken"],
    [pack({ installed: true, broken: true }, "running"), "installing"],
    [pack({ installed: true, cuda_unavailable: true }), "unusable"],
    [pack({ installed: true, cuda_unavailable: true }, "error"), "unusable"],
    [pack({ installed: true, cuda_unavailable: true }, "running"), "installing"],
    [pack({ installed: true, active: true }, "running"), "installing"],
    [pack({ installed: true, nvidia_detected: false }), "no-card"],
  ] as const)("%#", (system, expected) => expect(gpuState(system)).toBe(expected));
});

describe("response headers", () => {
  it("reads warnings and never throws", () => {
    expect(warningsFrom(encodeURIComponent(JSON.stringify(["kırpıldı, %5"])))).toEqual(["kırpıldı, %5"]);
    expect([null, "%", "{}", "x"].map(warningsFrom)).toEqual([[], [], [], []]);
  });
  it("prefers the UTF-8 file name", () => {
    expect(filenameFrom("attachment; filename=\"a.wav\"; filename*=UTF-8''G%C3%BCn.wav")).toBe("Gün.wav");
    expect(filenameFrom('attachment; filename="a b.wav"')).toBe("a b.wav");
  });
});
