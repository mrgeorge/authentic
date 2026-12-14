// Where the in-browser engine runs, in Chrome and Edge: an offscreen document (src/offscreen/main.ts), since a
// service worker has no WebGPU. build.mjs swaps in ./engine-inline.ts for Firefox. Both export the same three
// functions.

import type { ToOffscreen } from "../shared/types";

let creating: Promise<void> | null = null;

/** Whether the engine's host is up (it may still be loading the model). */
export async function engineOpen(): Promise<boolean> {
  const docs = await chrome.runtime.getContexts({ contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT] });
  return docs.length > 0;
}

async function ensureOffscreen() {
  if (await engineOpen()) return;
  creating ??= chrome.offscreen
    .createDocument({
      url: "offscreen.html",
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: "Runs the scoring model on this device with WebGPU, so text is not sent anywhere.",
    })
    .finally(() => (creating = null));
  await creating;
}

/** One request to the engine, starting its host if needed. */
export async function callEngine<T>(msg: ToOffscreen): Promise<T> {
  await ensureOffscreen();
  return chrome.runtime.sendMessage(msg) as Promise<T>;
}

/** Lets the model go, which frees its GPU memory. */
export async function closeEngine(): Promise<void> {
  if (await engineOpen()) await chrome.offscreen.closeDocument();
}
