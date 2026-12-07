"use strict";
// authentic viewer: one page, no build step. State lives in the URL hash so a view can be reloaded or bookmarked.

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const num = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));

const CHIP = { ai: "Reads as AI", mixed: "Reads as AI · mixed", unsure: "Unclear", human: "Reads as human",
  not_enough_signal: "Too short to tell", unscored: "Not scored" };
const TONE = { ai: "ai", mixed: "ai", human: "human", unsure: "unsure", not_enough_signal: "idle", unscored: "none" };
const OUTCOME = { ok: "✓ correct", fp: "false positive", fn: "false negative", unsure: "unsure", short: "under 75 words", unscored: "unscored" };
const FACET_LABEL = { label: "Label", workflow: "Workflow", kind: "Kind", generator: "Generator", length: "Words", slice: "Slice" };

const S = { meta: null, set: "val", runs: [], filters: {}, ids: [], pos: 0, mode: "split", view: "spans", lane: 0, ex: null, setInfo: null };

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  return r.json();
}

// ------------------------------------------------------------------------------------------------ url state

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get("set")) S.set = h.get("set");
  if (h.get("runs") !== null) S.runs = h.get("runs").split(",").filter(Boolean);
  if (h.get("mode")) S.mode = h.get("mode");
  if (h.get("view")) S.view = h.get("view");
  try { S.filters = JSON.parse(h.get("f") || "{}"); } catch { S.filters = {}; }
  return h.get("id");
}

function writeHash() {
  const h = new URLSearchParams();
  h.set("set", S.set);
  h.set("runs", S.runs.join(","));
  h.set("mode", S.mode);
  h.set("view", S.view);
  const f = Object.fromEntries(Object.entries(S.filters).filter(([, v]) => v !== "" && v != null && v !== false));
  if (Object.keys(f).length) h.set("f", JSON.stringify(f));
  if (S.ids.length) h.set("id", S.ids[S.pos]);
  lastHash = "#" + h.toString();
  history.replaceState(null, "", lastHash);
}
let lastHash = "";

// --------------------------------------------------------------------------------------------------- top bar

function renderRuns() {
  $("#runs").innerHTML = S.runs.map((r) => `<span class="runchip">${esc(r)}<button data-rm="${esc(r)}" title="Remove">×</button></span>`).join("");
  const add = $("#addrun");
  add.innerHTML = `<option value="">+ run</option>` + S.meta.runs.filter((r) => !S.runs.includes(r)).map((r) => `<option>${esc(r)}</option>`).join("");
}

function sel(name, label, options, value, extra = "") {
  const opts = options.map(([v, t]) => `<option value="${esc(v)}" ${String(v) === String(value ?? "") ? "selected" : ""}>${esc(t)}</option>`).join("");
  return `<label>${esc(label)} <select data-f="${name}" ${extra}>${opts}</select></label>`;
}

function renderFilters() {
  const f = S.filters, info = S.setInfo;
  const parts = [];
  for (const [k, counts] of Object.entries(info.facets)) {
    const opts = [["", "all"], ...Object.entries(counts).map(([v, n]) => [v, `${k === "label" ? (v === "1" ? "AI (1)" : "human (0)") : v} · ${n}`])];
    parts.push(sel(k, FACET_LABEL[k] || k, opts, f[k]));
  }
  parts.push(sel("outcome", "Outcome", [["", "any"], ["error", "FP or FN"], ["fp", "false positive"], ["fn", "false negative"],
    ["unsure", "unsure"], ["short", "under 75 words"], ["unscored", "unscored"], ["ok", "correct"]], f.outcome));
  parts.push(sel("outcome_run", "of", [["any", "any run"], ["all", "all runs"], ...S.runs.map((r) => [r, r])], f.outcome_run || "any"));
  parts.push(`<label><input type="checkbox" data-f="disagree" ${f.disagree ? "checked" : ""}> runs disagree</label>`);
  parts.push(sel("spans", "Has spans of", [["", "—"], ...S.runs.map((r) => [r, r])], f.spans));
  const tags = S.meta.tags;
  parts.push(sel("tag", "Note", [["", "—"], ["*", "any note"], ...tags.map((t) => [t, `#${t}`])], f.tag));
  parts.push(sel("sort", "Order", [["order", "data order"], ["shuffle", "shuffled"], ["p_desc", "P(AI) high → low"], ["p_asc", "P(AI) low → high"],
    ["gap", "P(AI) gap between runs"]], f.sort || "order"));
  if (["p_desc", "p_asc", "gap"].includes(f.sort)) parts.push(sel("sort_run", "by", S.runs.map((r) => [r, r]), f.sort_run));
  parts.push(`<label>Search <input data-f="q" value="${esc(f.q || "")}" size="16" placeholder="id or text"></label>`);
  parts.push(`<button id="clear">Clear</button>`);
  $("#filters").innerHTML = parts.join("");
}

function renderSets() {
  $("#set").innerHTML = S.meta.sets.map((s) => `<option value="${esc(s.name)}" title="${esc(s.description)}" ${s.name === S.set ? "selected" : ""}>${esc(s.name)}</option>`).join("");
}

function renderMode() {
  for (const b of $("#mode").children) b.classList.toggle("on", b.dataset.mode === S.mode);
  for (const b of $("#view").children) b.classList.toggle("on", b.dataset.view === S.view);
}

// ---------------------------------------------------------------------------------------------- loading

async function loadSet(keepId) {
  S.setInfo = await api(`/api/set?set=${encodeURIComponent(S.set)}&runs=${encodeURIComponent(S.runs.join(","))}`);
  renderFilters();
  await runQuery(keepId);
}

async function runQuery(keepId) {
  const res = await api("/api/query", { set: S.set, runs: S.runs, filters: S.filters });
  S.ids = res.ids;
  const i = keepId ? S.ids.indexOf(keepId) : -1;
  S.pos = i >= 0 ? i : 0;
  const parts = Object.entries(res.outcomes).map(([r, c]) => {
    const fp = c.fp || 0, fn = c.fn || 0, un = c.unsure || 0, sc = c.unscored || 0;
    return `<b>${esc(r)}</b> ${fp} FP · ${fn} FN · ${un} unsure${sc ? ` · ${sc} unscored` : ""}`;
  });
  $("#summary").innerHTML = `${res.n.toLocaleString()} of ${S.setInfo.n.toLocaleString()} examples${parts.length ? " · " + parts.join(" &nbsp; ") : ""}`;
  await show();
}

async function show() {
  writeHash();
  $("#pos").textContent = S.ids.length ? `${S.pos + 1} / ${S.ids.length}` : "0 / 0";
  if (!S.ids.length) {
    $("#head").innerHTML = ""; $("#extra").innerHTML = "";
    $("#lanes").innerHTML = `<div class="empty">No examples match these filters.</div>`;
    return;
  }
  const id = S.ids[S.pos];
  const ex = await api(`/api/example?set=${encodeURIComponent(S.set)}&id=${encodeURIComponent(id)}&runs=${encodeURIComponent(S.runs.join(","))}`);
  if (S.ids[S.pos] !== id) return; // moved on meanwhile
  S.ex = ex;
  renderExample();
}

// -------------------------------------------------------------------------------------------- one example

function highlight(text, spans, cls = "") {
  const marks = (spans || []).filter((s) => s.cls !== "human").sort((a, b) => a.start - b.start);
  let out = "", at = 0;
  for (const s of marks) {
    if (s.start < at) continue;
    out += esc(text.slice(at, s.start));
    const tip = s.confidence != null ? ` title="${s.cls.replace("_", "-")} · ${num(s.confidence, 2)}"` : ` title="${s.cls.replace("_", "-")}"`;
    out += `<mark class="${s.cls} ${cls}"${tip}>${esc(text.slice(s.start, s.end))}</mark>`;
    at = s.end;
  }
  return out + esc(text.slice(at));
}

// Per-word heat: the colour of the likelier AI class, as strong as P(not human). Unscored words stay plain.
function heat(text, words) {
  let out = "", at = 0;
  for (const [a, b, pa, pg] of words) {
    out += esc(text.slice(at, a));
    const w = esc(text.slice(a, b));
    if (pa == null) { out += w; at = b; continue; }
    const p = pa + pg, alpha = Math.min(1, p) * 0.75;
    const rgb = pg >= pa ? "192, 38, 211" : "234, 160, 8";
    out += `<span class="heat" style="background: rgba(${rgb}, ${alpha.toFixed(3)})" title="P(not human) ${num(p, 2)} · generated ${num(pg, 2)} · assisted ${num(pa, 2)}">${w}</span>`;
    at = b;
  }
  return out + esc(text.slice(at));
}

function shares(text, spans) {
  const words = [...text.matchAll(/\S+/g)].map((m) => [m.index, m.index + m[0].length]);
  const n = words.length || 1, c = { ai_generated: 0, ai_assisted: 0 };
  for (const s of spans || []) {
    if (!(s.cls in c)) continue;
    c[s.cls] += words.filter(([a, b]) => a >= s.start && b <= s.end).length;
  }
  return { g: c.ai_generated / n, a: c.ai_assisted / n };
}

function mixbar(text, spans) {
  if (!spans) return "";
  const { g, a } = shares(text, spans);
  return `<div class="bar" title="AI-generated ${pct(g)} · AI-assisted ${pct(a)} · human ${pct(1 - g - a)}"><i class="g" style="width:${g * 100}%"></i><i class="a" style="width:${a * 100}%"></i></div>`;
}

function truthLane(ex) {
  const t = ex.truth;
  const lab = t.label === 1 ? `AI · ${t.workflow}` : "Human";
  const tone = t.label === 1 ? "ai" : "human";
  return {
    name: "Truth",
    header: `<div class="title"><span class="name">Truth</span><span class="badge tone-${tone}"><span class="dot"></span>${esc(lab)}</span>
      ${t.ai_share != null ? `<span class="nums">AI share ${pct(t.ai_share)}</span>` : ""}</div>
      ${mixbar(ex.text, t.spans)}<div class="src">${esc(t.spans_from || "")}</div>`,
    body: highlight(ex.text, t.spans),
  };
}

function runLane(ex, run) {
  const r = ex.runs[run];
  const tone = TONE[r.verdict] || "none";
  const weak = r.strength === "weak" ? " weak" : "";
  const st = r.strength ? `<span class="nums">${esc(r.strength)}</span>` : "";
  const bucket = r.bucket ? `${r.bucket[0]}${r.bucket[1] ? "–" + r.bucket[1] : "+"} words` : "";
  const edges = r.edges ? (r.edges[0] === r.edges[1] ? `t ${num(r.edges[0], 4)}` : `human < ${num(r.edges[0])} · AI > ${num(r.edges[1])}`) : "";
  const pnote = r.p_ai != null && r.p_raw != null && Math.abs(r.p_ai - r.p_raw) > 1e-6 ? ` (raw ${num(r.p_raw, 4)})` : "";
  const nums = r.p_raw == null ? "" :
    `<div class="nums">P(AI) ${num(r.p_ai ?? r.p_raw, 4)}${pnote} · involvement ${num(r.involvement)} ${bucket ? "· " + bucket : ""} ${edges ? "· " + edges : ""}</div>`;
  const needs = r.verdict === "unscored" || !r.spans;
  const scoreBtn = needs ? `<button data-score="${esc(run)}" title="Score this example with ${esc(run)} (MLX, cached under runs/viewer)">Score with ${esc(run)}</button>` : "";
  const src = [r.score_source ? `doc: ${r.score_source}${r.agg ? " (" + (r.agg === "max" ? "max over windows" : "first 512 tokens") + ")" : ""}` : "",
    r.spans_from ? `spans: ${r.spans_from}` : "no token spans cached"].filter(Boolean).join(" · ");
  return {
    name: run,
    header: `<div class="title"><span class="name">${esc(run)}</span><span class="badge tone-${tone}${weak}" title="${esc(r.operating_point)}"><span class="dot"></span>${esc(CHIP[r.verdict] || r.verdict)}</span>${st}
      <span class="outcome ${esc(r.outcome)}">${esc(OUTCOME[r.outcome] || r.outcome)}</span>${scoreBtn}</div>${nums}
      ${mixbar(ex.text, r.spans)}<div class="src">${esc(src)}</div>`,
    body: S.view === "heat" && r.words ? heat(ex.text, r.words) : r.spans ? highlight(ex.text, r.spans) : esc(ex.text),
  };
}

function renderExample() {
  const ex = S.ex, m = ex.meta, t = ex.truth;
  const chips = [m.kind, m.generator, `${ex.n_words} words (${m.length})`, m.slice ? `slice ${m.slice}` : null, m.style, m.edit_type,
    m.change != null ? `change ${num(m.change, 2)}` : null].filter(Boolean);
  const rows = Object.entries(m).filter(([, v]) => v != null && v !== "").map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("");
  $("#head").innerHTML = `<span class="badge truthbadge"><span class="dot"></span>${t.label === 1 ? "AI" : "Human"} · ${esc(t.workflow)}</span>
    ${chips.map((c) => `<span class="tag">${esc(c)}</span>`).join("")}
    <span class="exid">${esc(ex.id)}</span>
    <span class="legend"><span><i class="sw" style="background:var(--hl-gen)"></i>AI-generated</span><span><i class="sw" style="background:var(--hl-asst)"></i>AI-assisted</span><span>human unmarked</span></span>
    <details class="meta"><summary class="muted">all fields</summary><table>${rows}</table></details>`;

  const lanes = [truthLane(ex), ...S.runs.filter((r) => ex.runs[r]).map((r) => runLane(ex, r))];
  $("#lanes").className = S.mode;
  if (S.mode === "split") {
    $("#lanes").style.gridTemplateColumns = `repeat(${lanes.length}, minmax(0, 1fr))`;
    $("#lanes").innerHTML = lanes.map((l) => `<article class="lane"><header>${l.header}</header><div class="text">${l.body}</div></article>`).join("");
  } else {
    S.lane = Math.min(S.lane, lanes.length - 1);
    const l = lanes[S.lane];
    $("#lanes").style.gridTemplateColumns = "minmax(0, 1fr)";
    const tabs = lanes.map((x, i) => `<button data-lane="${i}" class="${i === S.lane ? "on" : ""}" title="${i + 1}">${i + 1} · ${esc(x.name)}</button>`).join("");
    const heads = lanes.map((x, i) => `<header ${i === S.lane ? "" : 'style="opacity:.55"'}>${x.header}</header>`).join("");
    $("#lanes").innerHTML = `<div><div class="tabs">${tabs}</div><article class="lane">${heads}<div class="text">${l.body}</div></article></div>`;
  }

  const n = ex.note || { note: "", tags: [] };
  const source = ex.source_text != null ? `<div class="box"><h3>Human source (${esc(m.source_id)})</h3><div class="source">${esc(ex.source_text)}</div></div>` : "";
  $("#extra").innerHTML = `<div class="box"><h3>Note <span class="saved" id="saved">${n.updated ? "saved " + esc(n.updated) : ""}</span></h3>
      <textarea id="note" placeholder="What's going on with this example? (n to focus, saved on blur)">${esc(n.note)}</textarea>
      <input id="tags" class="tags" placeholder="tags, comma separated (e.g. fp-list, boilerplate, label-wrong)" value="${esc((n.tags || []).join(", "))}">
    </div>${source}`;
  $("#extra").insertAdjacentHTML("beforeend", `<div>${$("#help").innerHTML}</div>`);
}

async function saveNote() {
  if (!S.ex) return;
  const note = $("#note").value, tags = $("#tags").value.split(",").map((s) => s.trim()).filter(Boolean);
  const old = S.ex.note || { note: "", tags: [] };
  if (note === (old.note || "") && tags.join(",") === (old.tags || []).join(",")) return;
  const saved = await api("/api/notes", { set: S.set, id: S.ex.id, note, tags });
  S.ex.note = saved;
  $("#saved").textContent = saved.updated ? `saved ${saved.updated}` : "cleared";
  const known = new Set(S.meta.tags);
  if (tags.some((t) => !known.has(t))) { S.meta = { ...S.meta, tags: [...new Set([...S.meta.tags, ...tags])].sort() }; renderFilters(); }
}

// ---------------------------------------------------------------------------------------------- scoring

let polling = null;
async function pollJobs() {
  const { jobs } = await api("/api/jobs");
  const live = jobs.filter((j) => !["done", "failed", "cancelled"].includes(j.state));
  const last = jobs[jobs.length - 1];
  const short = (m) => (!m ? "" : m.startsWith("GPU busy") ? "waiting for the GPU" : m.length > 40 ? m.slice(0, 40) + "…" : m);
  const one = (j) => {
    const what = `${esc((j.runs || []).join(", "))} on ${esc(j.set)} ${j.done}/${j.total} ${esc(j.state)}`;
    const cancel = j.where === "viewer" ? ` <button data-cancel="${j.id}">cancel</button>` : "";
    return `<span title="${esc(j.message || "")}">${what}${j.message ? " · " + esc(short(j.message)) : ""}</span>${cancel}`;
  };
  $("#jobs").innerHTML = live.length ? live.map(one).join(" &nbsp; ") : last ? `last job: ${one(last)}` : "";
  const wasLive = polling !== null;
  if (live.length) {
    polling = setTimeout(pollJobs, 3000);
  } else {
    polling = null;
    if (wasLive) await runQuery(S.ids[S.pos]); // new scores change outcomes and counts
  }
  if (live.length && S.ex) { // refresh the shown example as its scores land
    const ex = S.ex;
    const fresh = await api(`/api/example?set=${encodeURIComponent(S.set)}&id=${encodeURIComponent(ex.id)}&runs=${encodeURIComponent(S.runs.join(","))}`);
    if (S.ex && S.ex.id === fresh.id && JSON.stringify(fresh.runs) !== JSON.stringify(ex.runs)) { S.ex = fresh; renderExample(); }
  }
}

async function score(runs, ids) {
  await api("/api/score", { set: S.set, runs, ids });
  if (!polling) pollJobs();
}

// ----------------------------------------------------------------------------------------------- events

function go(delta) { if (!S.ids.length) return; S.pos = (S.pos + delta + S.ids.length) % S.ids.length; show(); }

function wire() {
  $("#set").onchange = (e) => { S.set = e.target.value; S.filters = {}; loadSet(); };
  $("#addrun").onchange = (e) => { if (e.target.value) { S.runs.push(e.target.value); renderRuns(); loadSet(S.ids[S.pos]); } };
  $("#runs").onclick = (e) => { const r = e.target.dataset.rm; if (r) { S.runs = S.runs.filter((x) => x !== r); renderRuns(); loadSet(S.ids[S.pos]); } };
  $("#view").onclick = (e) => { if (e.target.dataset.view) { S.view = e.target.dataset.view; renderMode(); writeHash(); renderExample(); } };
  $("#mode").onclick = (e) => { if (e.target.dataset.mode) { S.mode = e.target.dataset.mode; renderMode(); writeHash(); renderExample(); } };
  $("#filters").onchange = (e) => {
    const k = e.target.dataset.f; if (!k) return;
    S.filters[k] = e.target.type === "checkbox" ? e.target.checked : e.target.value;
    if (k === "sort") renderFilters();
    runQuery(S.ids[S.pos]);
  };
  $("#filters").onclick = (e) => { if (e.target.id === "clear") { S.filters = {}; renderFilters(); runQuery(S.ids[S.pos]); } };
  $("#prev").onclick = () => go(-1);
  $("#next").onclick = () => go(1);
  $("#random").onclick = () => { if (S.ids.length) { S.pos = Math.floor(Math.random() * S.ids.length); show(); } };
  $("#jump").onkeydown = (e) => {
    if (e.key !== "Enter") return;
    const v = e.target.value.trim();
    const m = v.match(/^#(\d+)$/);
    let i = m ? Number(m[1]) - 1 : S.ids.indexOf(v);
    if (i < 0) i = S.ids.findIndex((x) => x.includes(v));
    if (i >= 0 && i < S.ids.length) { S.pos = i; show(); e.target.blur(); } else e.target.style.borderColor = "var(--bad)";
  };
  $("#jump").oninput = (e) => { e.target.style.borderColor = ""; };
  $("#scoreall").onclick = () => {
    if (!S.runs.length || !S.ids.length) return;
    const n = Math.min(S.ids.length, 20000);
    if (confirm(`Score up to ${n.toLocaleString()} filtered examples with ${S.runs.join(", ")} (only what is missing; over 50 runs as its own process, authentic.eval.viewer_scores)? It uses the GPU and waits while a training or scoring job runs.`)) score(S.runs, S.ids.slice(0, 20000));
  };
  $("#jobs").onclick = (e) => { if (e.target.dataset.cancel) api(`/api/jobs/${e.target.dataset.cancel}/cancel`, {}); };
  $("#lanes").onclick = (e) => {
    if (e.target.dataset.lane) { S.lane = Number(e.target.dataset.lane); renderExample(); }
    if (e.target.dataset.score) { e.target.disabled = true; e.target.textContent = "queued…"; score([e.target.dataset.score], [S.ex.id]); }
  };
  $("#extra").addEventListener("focusout", (e) => { if (e.target.id === "note" || e.target.id === "tags") saveNote(); });
  document.addEventListener("keydown", (e) => {
    const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
    if (e.key === "Escape" && typing) { document.activeElement.blur(); return; }
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowRight" || e.key === "j") go(1);
    else if (e.key === "ArrowLeft" || e.key === "k") go(-1);
    else if (e.key === "r") $("#random").click();
    else if (e.key === "s") { S.mode = S.mode === "split" ? "single" : "split"; renderMode(); writeHash(); renderExample(); }
    else if (e.key === "h") { S.view = S.view === "heat" ? "spans" : "heat"; renderMode(); writeHash(); renderExample(); }
    else if (e.key === "n") { e.preventDefault(); $("#note")?.focus(); }
    else if (/^[1-9]$/.test(e.key) && S.mode === "single") { S.lane = Number(e.key) - 1; renderExample(); }
    else return;
    e.preventDefault();
  });
}

async function main() {
  S.meta = await api("/api/meta");
  S.runs = S.meta.default_runs.filter((r) => S.meta.runs.includes(r));
  const id = readHash();
  S.runs = S.runs.filter((r) => S.meta.runs.includes(r));
  renderSets(); renderRuns(); renderMode(); wire();
  await loadSet(id);
  pollJobs();
  window.addEventListener("hashchange", () => { // a pasted or edited link
    if (location.hash === lastHash) return;
    const want = readHash();
    renderSets(); renderRuns(); renderMode(); loadSet(want);
  });
}

main().catch((e) => { document.body.insertAdjacentHTML("beforeend", `<pre class="empty">${esc(e.stack || e)}</pre>`); });
