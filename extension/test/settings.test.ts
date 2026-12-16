import { afterEach, describe, expect, it } from "vitest";
import { DEFAULTS, getSettings, setSettings } from "../src/shared/settings";

/** Just enough of chrome.storage.local for getSettings and setSettings. */
function fakeStorage(initial: Record<string, unknown> = {}) {
  const data: Record<string, unknown> = { ...initial };
  (globalThis as unknown as { chrome: unknown }).chrome = {
    storage: {
      local: {
        get: async (key: string) => (key in data ? { [key]: data[key] } : {}),
        set: async (items: Record<string, unknown>) => void Object.assign(data, items),
      },
    },
  };
  return data;
}

afterEach(() => {
  delete (globalThis as unknown as { chrome?: unknown }).chrome;
});

describe("hiddenVerdicts", () => {
  it("shows every verdict by default", async () => {
    expect(DEFAULTS.hiddenVerdicts).toEqual([]);
    fakeStorage();
    expect((await getSettings()).hiddenVerdicts).toEqual([]);
  });

  it("defaults to none hidden for settings saved before it existed", async () => {
    fakeStorage({ settings: { port: 8787, alwaysSpans: true } });
    const s = await getSettings();
    expect(s.hiddenVerdicts).toEqual([]);
    expect(s.alwaysSpans).toBe(true);
  });

  it("is kept alongside the other settings", async () => {
    const data = fakeStorage({ settings: { alwaysSpans: true } });
    await setSettings({ hiddenVerdicts: ["human", "unsure"] });
    expect((data.settings as typeof DEFAULTS).alwaysSpans).toBe(true);
    expect((await getSettings()).hiddenVerdicts).toEqual(["human", "unsure"]);
  });
});
