// Chrome's offscreen document: hosts the in-browser engine (src/engine/host.ts) and answers the background's
// messages to it. Firefox has no offscreen documents and runs the engine in its background page instead.

import { handleEngine } from "../engine/host";
import type { ToOffscreen } from "../shared/types";

chrome.runtime.onMessage.addListener((msg: ToOffscreen, _sender, reply) => {
  if (msg?.target !== "offscreen") return false;
  handleEngine(msg).then(reply);
  return true;
});
