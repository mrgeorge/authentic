// Service worker (Firefox: a persistent background page): receives wanted units from content scripts over ports, batches them to the scorer, caches
// results by text hash, and sends results back. The scorer is the local /score server (text goes only to
// http://127.0.0.1:<port>) or, with the "browser" backend, the model itself, in an offscreen document of this
// extension in Chrome and in this page in Firefox (text never leaves the browser). The shareable build (src/shared/flavor.d.ts) has only the second.

import { addEvents, bucketOf, type ActivityEvent } from "../shared/activity";
import { getSettings, type Settings } from "../shared/settings";
import type { EngineStatus, Health, Request, ScoreResponse, ToBackground, ToContent } from "../shared/types";
import { loadingTitle } from "../shared/wording";
// ./engine-inline in the Firefox build (build.mjs)
import { callEngine, closeEngine, engineOpen } from "./engine-offscreen";
import { Scheduler } from "./scheduler";
import { syncSiteScripts } from "./sites";

const scheduler = new Scheduler();
const ports = new Map<string, chrome.runtime.Port>();
let nextClient = 0;
let pumping = false;
let timer: ReturnType<typeof setTimeout> | undefined;
let offlineUntil = 0;

const BATCH_DELAY_MS = 60; // let wants from one scroll settle into one batch
const OFFLINE_BACKOFF_MS = 5000;

async function serverUrl(path: string): Promise<string> {
  const { port } = await getSettings();
  return `http://127.0.0.1:${port}${path}`;
}

function send(client: string, msg: ToContent) {
  try {
    ports.get(client)?.postMessage(msg);
  } catch {
    // the tab went away mid-request
  }
}

// ------------------------------------------------------------------------------------------ browser engine

async function engineStatus(s: Settings, load: boolean): Promise<EngineStatus> {
  if (!load && !(await engineOpen())) return { state: "idle", progress: 0, text: "not loaded" };
  return callEngine<EngineStatus>({ target: "offscreen", type: "status", modelUrl: s.modelUrl, load });
}

// The engine holds the model in GPU memory; let it go when scoring moves back to the server.
chrome.storage.onChanged.addListener((changes) => {
  const next = changes.settings?.newValue as Settings | undefined;
  if (next && next.backend !== "browser") {
    closeEngine().catch(() => {});
  }
  if (next) {
    offlineUntil = 0;
    if (scheduler.pending) schedule(0);
  }
});

async function scoreBatch(items: { id: string; text: string }[]): Promise<ScoreResponse> {
  const s = await getSettings();
  if (!__SHARE__ && s.backend !== "browser") return scoreOnServer(items, s.port);
  void watchLoad();
  const res = await callEngine<ScoreResponse | { error: string } | undefined>({
    target: "offscreen",
    type: "score",
    modelUrl: s.modelUrl,
    items,
  });
  if (!res || "error" in res) throw new Error(res?.error ?? "the in-browser engine did not reply");
  return res;
}

async function scoreOnServer(items: { id: string; text: string }[], port: number): Promise<ScoreResponse> {
  const res = await fetch(`http://127.0.0.1:${port}/score`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ items }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as ScoreResponse;
}

// ------------------------------------------------------------------------------------------ batching

// The toolbar button: `action` in Manifest V3, `browserAction` in the Firefox build's V2.
const action = chrome.action ?? chrome.browserAction;

let offline = false;

function setOffline(off: boolean) {
  offline = off;
  if (!off && loading !== null) return; // the load percentage stays until the model is in
  action.setBadgeText({ text: off ? "off" : "" })?.catch(() => {});
  if (off) action.setBadgeBackgroundColor({ color: "#888" })?.catch(() => {});
}

// ------------------------------------------------------------------------------------------ load progress

// While the in-browser model loads, the toolbar button shows how far it has got, and the pages' waiting chips show a
// bar (src/content/overlay.ts). Loading starts with the first text to score, or when the popup opens. In Firefox and
// Edge the first load downloads the model first: the chips say so, and so does the button's tooltip.
let loading: number | null = null;
let downloading = false;
let watching = false;

const loadingMessage = (progress: number | null): ToContent =>
  __DOWNLOAD__ && downloading ? { type: "loading", progress, download: true } : { type: "loading", progress };

function setLoading(progress: number | null, download = false) {
  const shown = progress === null ? null : Math.floor(progress * 100);
  if (shown === (loading === null ? null : Math.floor(loading * 100)) && download === downloading) return;
  if (__DOWNLOAD__ && (download || downloading)) {
    // back to the manifest's title: `action` in Edge's Manifest V3, `browser_action` in Firefox's V2
    const m = chrome.runtime.getManifest() as { action?: { default_title?: string }; browser_action?: { default_title?: string } };
    const title = download && progress !== null ? loadingTitle(progress, true) : (m.action ?? m.browser_action)?.default_title;
    action.setTitle({ title: title ?? "Authentic" })?.catch(() => {});
  }
  loading = progress;
  downloading = progress !== null && download;
  for (const c of ports.keys()) send(c, loadingMessage(progress));
  if (progress !== null) {
    action.setBadgeText({ text: `${shown}%` })?.catch(() => {});
    action.setBadgeBackgroundColor({ color: "#2563eb" })?.catch(() => {});
  } else if (!offline) {
    action.setBadgeText({ text: "" })?.catch(() => {});
  }
}

/** Follows the engine's load until it is ready or has failed. One at a time. */
async function watchLoad() {
  if (watching) return;
  watching = true;
  try {
    for (;;) {
      const s = await getSettings();
      if (!__SHARE__ && s.backend !== "browser") break;
      const st = await engineStatus(s, true);
      if (st.state !== "loading") break;
      setLoading(st.progress, st.download);
      await new Promise((r) => setTimeout(r, 400));
    }
  } catch {
    // the engine's host went away (the backend changed): nothing is loading
  } finally {
    watching = false;
    setLoading(null);
  }
}

function schedule(delay = BATCH_DELAY_MS) {
  if (timer) return;
  timer = setTimeout(() => {
    timer = undefined;
    void pump();
  }, Math.max(delay, offlineUntil - Date.now()));
}

/** One batch at a time: either scorer runs one model, so concurrent batches would only queue there instead. */
async function pump() {
  if (pumping || !scheduler.pending) return;
  pumping = true;
  const batch = scheduler.nextBatch();
  try {
    const body = await scoreBatch(batch.map((b) => ({ id: b.hash, text: b.text })));
    const byId = new Map(body.results.map((r) => [r.id, r]));
    for (const { hash } of batch) {
      const r = byId.get(hash);
      if (r) for (const c of scheduler.complete(hash, r)) send(c, { type: "result", hash, result: r });
      else for (const c of scheduler.fail(hash)) send(c, { type: "error", hash, error: "missing" });
    }
    offlineUntil = 0;
    setOffline(false);
  } catch (e) {
    const error = e instanceof TypeError ? "unreachable" : String((e as Error).message ?? e);
    for (const { hash } of batch) for (const c of scheduler.fail(hash)) send(c, { type: "error", hash, error });
    offlineUntil = Date.now() + OFFLINE_BACKOFF_MS;
    setOffline(true);
  } finally {
    pumping = false;
    if (scheduler.pending) schedule(0);
  }
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== "authentic") return;
  const client = String(nextClient++);
  ports.set(client, port);
  if (loading !== null) send(client, loadingMessage(loading));
  port.onMessage.addListener((msg: ToBackground) => {
    if (msg.type === "want") {
      const hit = scheduler.want(client, msg.hash, msg.text, msg.priority);
      if (hit) send(client, { type: "result", hash: msg.hash, result: hit });
      else schedule();
    } else if (msg.type === "priority") {
      scheduler.setPriority(client, msg.hash, msg.priority);
    } else if (msg.type === "drop") {
      scheduler.drop(client, msg.hash);
    } else if (msg.type === "seen") {
      logActivity({ t: Date.now(), site: msg.site, h: msg.hash.slice(0, 16), words: msg.words, v: bucketOf(msg.verdict) });
    }
  });
  port.onDisconnect.addListener(() => {
    // Read, or Chrome reports it as unchecked: the tab closed, navigated, or went into the back/forward cache
    // ("the message channel is closed"). Its content script reconnects if the page comes back.
    void chrome.runtime.lastError;
    ports.delete(client);
    scheduler.dropClient(client);
  });
});

chrome.runtime.onMessage.addListener((msg: Request, _sender, reply) => {
  if (msg.type === "health") {
    getSettings().then(async (s) => {
      if (!__SHARE__ && s.backend !== "browser") return health(reply);
      try {
        const engine = await engineStatus(s, true);
        const h: Health = {
          status: "ok",
          backend: "browser",
          model: engine.model ?? "in-browser engine",
          version: engine.version ?? "in-browser (WebGPU)",
          min_words: 75,
          max_items: 8,
          max_chars: 60_000,
        };
        if (engine.state === "error") setOffline(true);
        if (engine.state === "loading") void watchLoad();
        reply(engine.state === "error" ? { ok: false, error: engine.error, engine } : { ok: true, health: h, engine });
      } catch (e) {
        reply({ ok: false, error: String((e as Error)?.message ?? e) });
      }
    });
    return true; // async reply
  }
  if (msg.type === "stats") {
    reply({ cached: scheduler.cache.size, pending: scheduler.pending, inflight: scheduler.busy });
  }
  return false;
});

function health(reply: (r: unknown) => void) {
  serverUrl("/health")
    .then((u) => fetch(u))
    .then((r) => (r.ok ? (r.json() as Promise<Health>) : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((h) => {
      setOffline(false);
      reply({ ok: true, health: h });
    })
    .catch((e) => reply({ ok: false, error: String(e?.message ?? e) }));
}

// ------------------------------------------------------------------------------------------ activity

// Rows for the options page's activity view (src/shared/activity.ts), written a second after the last one
// arrives, one write at a time.
let unsaved: ActivityEvent[] = [];
let saveTimer: ReturnType<typeof setTimeout> | undefined;
let saving = Promise.resolve();

function logActivity(e: ActivityEvent) {
  unsaved.push(e);
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    const batch = unsaved;
    unsaved = [];
    saving = saving.then(async () => {
      if (!(await getSettings()).activity) return;
      const { activity } = await chrome.storage.local.get("activity");
      await chrome.storage.local.set({ activity: addEvents((activity as ActivityEvent[]) ?? [], batch, Date.now()) });
    }).catch((err) => console.warn("activity:", err));
  }, 1000);
}

// Earlier versions kept texts marked "this is wrong" here. That feature is gone, so the texts go too.
chrome.runtime.onInstalled.addListener(() => void chrome.storage.local.remove("feedback"));

// ------------------------------------------------------------------------------------------ sites (shareable build)

if (__SHARE__) {
  const sync = () => void syncSiteScripts().catch((e) => console.warn("site scripts:", e));
  chrome.permissions.onAdded.addListener(sync);
  chrome.permissions.onRemoved.addListener(sync);
  chrome.runtime.onInstalled.addListener(sync);
  chrome.runtime.onStartup.addListener(sync);
}
