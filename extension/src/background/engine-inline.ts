// Where the in-browser engine runs, in Firefox: the background page itself. Firefox has no offscreen documents, but
// its background page has a DOM and WebGPU, and the Firefox build keeps it loaded (a persistent Manifest V2 page,
// build.mjs), so the model stays in GPU memory between batches as it does in Chrome's offscreen document. build.mjs
// puts this file in place of ./engine-offscreen.ts; both export the same three functions.

import { handleEngine, unloadEngine } from "../engine/host";
import type { ToOffscreen } from "../shared/types";

let used = false;

export async function engineOpen(): Promise<boolean> {
  return used;
}

export async function callEngine<T>(msg: ToOffscreen): Promise<T> {
  used = true;
  return (await handleEngine(msg)) as T;
}

export async function closeEngine(): Promise<void> {
  used = false;
  await unloadEngine();
}

// The engine's raw outputs, asked for by tools that check a build (e2e/check-engine.mjs), which message the engine
// directly as they do Chrome's offscreen document.
chrome.runtime.onMessage.addListener((msg: ToOffscreen, _sender, reply) => {
  if (msg?.target !== "offscreen") return false;
  used = true;
  handleEngine(msg).then(reply);
  return true;
});
