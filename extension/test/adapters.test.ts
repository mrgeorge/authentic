import { readFileSync } from "node:fs";
import { join } from "node:path";
import { JSDOM } from "jsdom";
import { describe, expect, it } from "vitest";
import { article, arxiv, facebook, github, hackernews, linkedin, linkedinHeaderRow, notion, pickAdapter, reddit, sections, SPLIT_ABOVE, threads, x } from "../src/content/adapters";
import { extract } from "../src/content/text";
import { countWords, MIN_WORDS } from "../src/shared/settings";

const load = (name: string) =>
  new JSDOM(readFileSync(join(process.cwd(), "fixtures", name), "utf8")).window.document;

const texts = (doc: Document, adapter = pickAdapter(doc, "127.0.0.1")) =>
  adapter.find(doc).map((u) => extract(u.els, u.skip).text);

describe("feed fixture (LinkedIn adapter)", () => {
  const doc = load("feed.html");

  it("is recognized by DOM shape and by hostname", () => {
    expect(pickAdapter(doc, "127.0.0.1")).toBe(linkedin);
    expect(pickAdapter(new JSDOM("<p>empty</p>").window.document, "www.linkedin.com")).toBe(linkedin);
  });

  it("finds one unit per post text, including a reshared post, and no comments", () => {
    const t = texts(doc);
    expect(t).toHaveLength(6);
    expect(t[0]).toMatch(/^We finally retired the spreadsheet/);
    expect(t[0]).toContain("\n\nSome honest notes".slice(2)); // <br><br> becomes a line break
    expect(t.some((x) => x.includes("Friday column is the best"))).toBe(false);
    expect(t[4]).toBe("Worth reading, especially the second half.");
    expect(t[5]).toMatch(/^In today's rapidly evolving business landscape/);
    expect(t.every((x) => !x.includes("see more") && !x.includes("Like"))).toBe(true);
  });

  it("leaves collapsed text out until 'see more' expands it", () => {
    const d = load("feed.html");
    const before = texts(d)[3];
    expect(before).not.toContain("wrong half of the room");
    expect(countWords(before)).toBeLessThan(MIN_WORDS);
    (d.querySelector(".more") as HTMLElement).hidden = false;
    d.querySelector(".see-more")!.remove();
    const after = texts(d)[3];
    expect(after).toContain("wrong half of the room");
    expect(countWords(after)).toBeGreaterThanOrEqual(MIN_WORDS);
  });

  it("puts the inline badge after the author's name, including on a reshared post", () => {
    const units = linkedin.find(doc);
    const names = units.map((u) => linkedinHeaderRow(u.els[0])?.textContent);
    expect(names).toEqual(["Alex Example", "Sam Placeholder", "Jordan Fixture", "Riley Sample", "Casey Demo", "Morgan Testcase"]);
  });

  it("keeps short posts as units (they get a 'too short' chip, by word count)", () => {
    expect(countWords(texts(doc)[2])).toBeLessThan(MIN_WORDS);
    expect(countWords(texts(doc)[0])).toBeGreaterThanOrEqual(MIN_WORDS);
  });
});

describe("2026 feed fixture (LinkedIn adapter, current markup)", () => {
  const doc = load("feed-2026.html");

  const posts = (d: Document) => linkedin.find(d).filter((u) => u.kind === "linkedin-post");
  const postTexts = (d: Document) => posts(d).map((u) => extract(u.els, u.skip).text);

  it("finds post text boxes by test id inside the main feed, and each comment on its own", () => {
    expect(pickAdapter(doc, "127.0.0.1")).toBe(linkedin);
    const t = postTexts(doc);
    expect(t).toHaveLength(4);
    expect(t[0]).toMatch(/^Three months ago we stopped closing support tickets/);
    expect(t[1]).toMatch(/^In an era defined by constant disruption/);
    expect(t.some((x) => x.includes("hardest part was getting people"))).toBe(false);
    const comments = linkedin.find(doc).filter((u) => u.kind === "linkedin-comment");
    expect(comments.map((u) => extract(u.els, u.skip).text.split(" ").slice(0, 3).join(" "))).toEqual(["We tried something"]);
    expect(comments[0].quietShort).toBe(true); // no "too short" chip under every one-line comment
  });

  it("puts a comment's badge after the commenter's name, not under their headline", () => {
    const comment = linkedin.find(doc).find((u) => u.kind === "linkedin-comment")!;
    const row = comment.inline!() as Element;
    expect(row.className).toBe("x4r");
    expect(row.querySelector(".x4f")!.textContent).toBe("Sam Placeholder");
  });

  it("reads the whole post while it is clamped, without the 'more' button", () => {
    const t = postTexts(doc);
    expect(t[0]).toContain("I would make the same trade again.");
    expect(t.every((x) => !x.includes("… more"))).toBe(true);
    expect(t.map(countWords).map((n) => n >= MIN_WORDS)).toEqual([true, true, true, false]);
  });

  it("puts the inline badge in the author's name row, after the name and degree", () => {
    const rows = posts(doc).map((u) => u.inline!() as Element | null);
    expect(rows.map((r) => r?.className)).toEqual(["x4r", "x4r", "x4r", "x4r"]);
    expect(rows.map((r) => r!.querySelector(".x4f")!.textContent)).toEqual([
      "Quinn Sample",
      "Avery Testcase",
      "Drew Mockup", // not the "Promoted by" link under the name
      "Robin Standin",
    ]);
    expect(rows[0]!.closest("a")!.getAttribute("href")).toBe("/in/quinn-sample/"); // not the "likes this" line
  });

  it("keeps the same row while our chip sits in it and while a hover card's focus guards are in the link", () => {
    const d = load("feed-2026.html");
    const unit = linkedin.find(d)[0];
    const row = unit.inline!() as Element;
    row.append(d.createElement("authentic-chip"));
    expect(unit.inline!()).toBe(row);
    // what the hover card does: guard spans around the link's content, which made the chain look two wide
    const wrapper = row.parentElement!;
    for (const where of ["before", "after"] as const) {
      const g = d.createElement("span");
      g.setAttribute("data-floating-ui-focus-guard", "");
      g.setAttribute("tabindex", "0");
      g.setAttribute("aria-hidden", "true");
      wrapper[where === "before" ? "prepend" : "append"](g);
    }
    const owns = d.createElement("span");
    owns.setAttribute("aria-owns", "hovercard-1");
    owns.setAttribute("data-floating-ui-inert", "");
    row.before(owns);
    expect(unit.inline!()).toBe(row);
  });

  it("finds posts outside the main feed, e.g. a person's recent activity, and their comments on their own", () => {
    const post = (n: number, comment = "") => `
      <div componentkey="expanded${n}FeedType_"><div role="listitem" componentkey="update-card-focus${n}">
        <a href="/in/alex-r/"><img alt=""></a><a href="/in/alex-r/"><span>Alex R.</span><span>• 1st</span></a>
        <p><span data-testid="expandable-text-box">${"post words ".repeat(40)}${n}</span></p>
        ${comment}
      </div></div>`;
    const comment = `<div componentkey="replaceableComment_urn:li:comment:(activity:1,2)">
      <span data-testid="expandable-text-box">${"comment words ".repeat(40)}</span></div>`;
    const d = new JSDOM(`<div role="list" data-testid="ProfileRecentActivityComments-alex-r">
      ${post(1)}${post(2, comment)}</div>`).window.document;
    expect(pickAdapter(d, "127.0.0.1").name).toBe("linkedin");
    const units = linkedin.find(d);
    expect(units.map((u) => extract(u.els, u.skip).text.trim().split(" ").at(-1))).toEqual(["1", "2", "words"]);
    expect(units.map((u) => u.kind)).toEqual(["linkedin-post", "linkedin-post", "linkedin-comment"]);
    expect((units[0].inline!() as Element | null)?.textContent).toContain("Alex R.");
  });

  it("finds the post on its own page, where the comment list's container wraps the post too, and its comments", () => {
    const d = new JSDOM(`<div data-testid="abc-commentListxyzFeedType_FEED_DETAIL">
      <div componentkey="expandedxyz"><div role="listitem" componentkey="update-card-focusxyz">
        <a href="/in/alex-r/"><img alt=""></a><a href="/in/alex-r/"><span>Alex R.</span><span>• 1st</span></a>
        <p><span data-testid="expandable-text-box">${"post words ".repeat(40)}end</span></p>
      </div></div>
      <div componentkey="replaceableComment_urn:li:comment:(activity:1,2)">
        <a href="/in/kit-m/"><img alt=""></a><a href="/in/kit-m/"><span>Kit M.</span><span>• 2nd</span></a>
        <span data-testid="expandable-text-box">${"comment words ".repeat(40)}</span></div>
    </div>`).window.document;
    const units = linkedin.find(d);
    expect(units.map((u) => extract(u.els, u.skip).text.trim().split(" ").at(-1))).toEqual(["end", "words"]);
    expect(units.map((u) => u.kind)).toEqual(["linkedin-post", "linkedin-comment"]);
    expect((units[0].inline!() as Element | null)?.textContent).toContain("Alex R.");
    expect((units[1].inline!() as Element | null)?.textContent).toContain("Kit M."); // its own name, not the post's
  });

  it("ignores text boxes outside a feed post", () => {
    const d = new JSDOM(`<div data-testid="mainFeed"></div>
      <aside><span data-testid="expandable-text-box">${"word ".repeat(100)}</span></aside>`).window.document;
    expect(linkedin.find(d)).toEqual([]);
  });
});

describe("badges in the post's header, after the author's name", () => {
  const at = (u: { inline?: () => unknown }) => u.inline?.() as Element | { follow: Element } | null;

  it("Facebook signed in: no role=article, the post's own profile_name, the name's line", () => {
    const post = (name: string, w: string) => `<div><div data-ad-rendering-role="profile_name"><h4><div><span>
        <a href="/${name}">${name}</a></span></div></h4></div>
      <div><div data-ad-rendering-role="story_message"><div dir="auto">${words(w, 80)}</div></div></div></div>`;
    const d = dom(`<div role="main"><div>${post("Group", "one")}${post("Other", "two")}</div></div>`);
    const spots = facebook.find(d).map((u) => at(u) as Element);
    expect(spots.map((e) => e.textContent!.trim())).toEqual(["Group", "Other"]);
    expect(spots.every((e) => e.localName === "div" && e.parentElement!.localName === "h4")).toBe(true);
  });

  it("X: the post's own name row, a quoted post its own", () => {
    const d = dom(`<article><div class="x-middot-group"><div><a href="/a">Ana</a></div><span>@ana · 2h</span></div>
      <div dir="auto" lang="en">${words("outer", 90)}</div>
      <article><div class="x-middot-group"><div><span>Ben</span></div></div>
        <div dir="auto" lang="en">${words("quoted", 20)}</div></article></article>`);
    const units = x.find(d);
    expect(units.map((u) => (at(u) as Element).querySelector("a, span")!.textContent)).toEqual(["Ana", "Ben"]);
    expect(units.every((u) => u.quietShort)).toBe(true);
  });

  it("Threads: right after the username, before the time", () => {
    const d = dom(`<div data-pressable-container="true"><div class="row"><span class="who"><a href="/@ana">ana</a></span>
      <div class="when"><time datetime="2026-12-01">2h</time><button>…</button></div></div>
      <div><span dir="auto">${words("alpha", 80)}</span></div></div>`);
    const spot = at(threads.find(d)[0]) as { follow: Element };
    expect(spot.follow.className).toBe("who");
  });

  it("Reddit: a post's credit bar, each comment's own meta row", () => {
    const d = dom(`<shreddit-post><div slot="credit-bar">u/poster · 3h</div><div slot="text-body"><p>${words("post", 90)}</p></div></shreddit-post>
      <shreddit-comment><div slot="commentMeta">parent-author</div><div slot="comment"><p>${words("parent", 80)}</p></div>
        <shreddit-comment><div slot="commentMeta">reply-author</div><div slot="comment"><p>${words("reply", 10)}</p></div></shreddit-comment>
      </shreddit-comment>`);
    expect(reddit.find(d).map((u) => (at(u) as Element).textContent!.trim().split(" ")[0])).toEqual(["u/poster", "parent-author", "reply-author"]);
  });

  it("Hacker News: a submission's text after its title, each comment at the end of its header line", () => {
    // the item page's markup, checked 2026-12-15 (trimmed)
    const d = dom(`<table class="fatitem"><tr class="athing submission"><td class="title"><span class="titleline">
        <a href="https://example.com">Show HN: Something</a><span class="sitebit comhead"> (example.com)</span></span></td></tr>
      <tr><td class="subtext"><span class="subline">2 points by <a href="user?id=ana">ana</a></span></td></tr>
      <tr><td><div class="toptext">${words("post", 40)}<p>${words("more", 40)}</div></td></tr>
      <tr><td><form action="comment"><textarea name="text"></textarea></form></td></tr></table>
      <table class="comment-tree"><tr class="athing comtr"><td><table><tr><td class="default">
        <div><span class="comhead"><a href="user?id=ben">ben</a> <span class="age"><a href="item?id=2">1 hour ago</a></span></span></div><br>
        <div class="comment"><div class="commtext c00">${words("comment", 90)}</div><div class="reply"><p>reply</p></div></div>
      </td></tr></table></td></tr></table>`);
    expect(pickAdapter(d, "127.0.0.1").name).toBe("hackernews");
    expect(pickAdapter(dom("<p>x</p>"), "news.ycombinator.com").name).toBe("hackernews");
    const units = hackernews.find(d);
    expect(units.map((u) => u.kind)).toEqual(["hn-post", "hn-comment"]);
    expect(texts(d, hackernews).map((t) => t.split(/\s+/).length)).toEqual([80, 90]);
    expect(texts(d, hackernews)[1]).not.toContain("reply");
    expect((at(units[0]) as { follow: Element }).follow.className).toBe("titleline");
    const head = at(units[1]) as Element;
    expect(head.className).toBe("comhead");
    expect(head.textContent).toContain("ben");
    expect(units[1].quietShort).toBe(true);
    // a link submission: an empty .toptext is no unit
    d.querySelector(".toptext")!.textContent = "";
    expect(hackernews.find(d).map((u) => u.kind)).toEqual(["hn-comment"]);
  });

  it("arXiv: each listing entry's abstract, its badge at the end of the title", () => {
    // a /list/<cat>/new page, checked 2026-12-15 (trimmed): the heading and the metadata lines are not read
    const entry = (id: string, w: string, n: number) => `<dt><a name="item1">[1]</a>
        <a href="/abs/${id}" title="Abstract" id="${id}">arXiv:${id}</a> [<a href="/pdf/${id}">pdf</a>, <a href="/format/${id}">other</a>]</dt>
      <dd><div class="meta"><div class="list-title mathjax"><span class="descriptor">Title:</span> A title for ${w}</div>
        <div class="list-authors"><a href="/a/ana_1">Ana Author</a>, <a href="/a/ben_1">Ben Author</a></div>
        <div class="list-comments mathjax"><span class="descriptor">Comments:</span> 15 pages, 4 figures</div>
        <div class="list-subjects"><span class="descriptor">Subjects:</span> <span class="primary-subject">Astrophysics of Galaxies (astro-ph.GA)</span></div>
        <p class="mathjax">${words(w, n)} the radius <span class="MathJax_Preview" style="display: none;"></span><span class="MathJax" tabindex="0"><nobr>R1.4</nobr></span><script type="math/tex">R_{1.4}</script> ends.</p></div></dd>`;
    const d = dom(`<div id="dlpage"><h3>Showing new listings for Tuesday, 15 December 2026</h3><dl id="articles">
      <h3>New submissions (showing 2 of 2 entries)</h3>${entry("2612.00001", "first", 90)}${entry("2612.00002", "second", 20)}</dl></div>`);
    expect(pickAdapter(d, "127.0.0.1")).toBe(arxiv);
    expect(pickAdapter(dom("<p>x</p>"), "arxiv.org")).toBe(arxiv);
    const units = arxiv.find(d);
    expect(units.map((u) => u.kind)).toEqual(["arxiv-abstract", "arxiv-abstract"]);
    const [first] = texts(d, arxiv);
    expect(first).toBe(`${words("first", 90)} the radius R1.4 ends.`);
    const spots = units.map((u) => at(u) as Element);
    expect(spots.every((e) => e.classList.contains("list-title"))).toBe(true);
    expect(spots.map((e) => e.textContent!.replace("Title:", "").trim())).toEqual(["A title for first", "A title for second"]);
    // /list/<cat>/recent: the same entries without abstracts, so nothing is read (and no badge on the heading)
    for (const p of d.querySelectorAll(".meta > p")) p.remove();
    expect(arxiv.find(d)).toEqual([]);
  });

  it("arXiv: an abstract page's abstract after its title; other arXiv pages go to the generic reader", () => {
    const d = dom(`<div id="abs"><div class="dateline">[Submitted on 15 Dec 2026]</div>
      <h1 class="title mathjax"><span class="descriptor">Title:</span>Identifying Two Branches</h1>
      <div class="authors"><span class="descriptor">Authors:</span><a href="/a/uno_k_1">Kohki Uno</a></div>
      <blockquote class="abstract mathjax"><span class="descriptor">Abstract:</span>${words("abstract", 120)}</blockquote>
      <div class="metatable"><table><tr><td>Comments:</td><td>22 pages</td></tr></table></div></div>`);
    expect(pickAdapter(d, "127.0.0.1")).toBe(arxiv);
    expect(texts(d, arxiv)).toEqual([words("abstract", 120)]);
    expect((at(arxiv.find(d)[0]) as Element).localName).toBe("h1");
    // an HTML paper view (arxiv.org/html/<id>): no listing or abstract, so the generic article reader
    const paper = dom(`<article class="ltx_document"><p>${words("paper", 120)}</p></article>`);
    expect(pickAdapter(paper, "arxiv.org")).toBe(arxiv);
    expect(arxiv.find(paper).map((u) => u.kind)).toEqual(["article"]);
  });

  it("GitHub: after the comment author's name", () => {
    const d = dom(`<div class="timeline-comment"><div class="timeline-comment-header"><h3><div class="d-flex">
        <strong><a class="author" href="/octo">octo</a></strong> commented <relative-time>2 days ago</relative-time></div></h3></div>
      <table><tbody><tr><td class="comment-body markdown-body"><p>${words("comment", 80)}</p></td></tr></tbody></table></div>`);
    const spot = at(github.find(d)[0]) as Element;
    expect(spot.localName).toBe("strong");
    expect(spot.textContent).toBe("octo");
  });

  it("GitHub: right after the author's name on a React pull request's description", () => {
    const d = dom(`<div class="card__abc"><h2>Description</h2><div class="header__abc"><div class="identity__abc">
        <span class="attribution__abc"><span>Created</span> by <span class="actorLogin__x1y2">octo</span>
        <relative-time>Jul 10</relative-time></span></div></div>
      <div class="body__abc"><div><div class="markdown-body"><p>${words("desc", 80)}</p></div></div></div></div>`);
    const spot = at(github.find(d)[0]) as { follow: Element };
    expect(spot.follow.textContent).toBe("octo");
  });

  it("GitHub: after the author's name on a React issue page's comment, not its avatar", () => {
    const d = dom(`<div data-testid="timeline-row-border-1"><div class="Header"><a class="avatarLink" href="/octo"><img alt=""></a>
        <div class="TitleContainer"><a data-testid="avatar-link" href="/octo">octo</a></div>
        <a class="HeaderLink" href="#issuecomment-1"><relative-time>3 weeks ago</relative-time></a><span>Member</span></div>
      <div data-testid="comment-viewer-outer-box-1"><div><div data-testid="markdown-body" class="markdown-body"><p>${words("comment", 80)}</p></div></div></div></div>`);
    const spot = at(github.find(d)[0]) as Element;
    expect(spot.textContent).toBe("octo"); // the name's line, not the avatar or the "Member" label
    expect(spot.querySelector('[data-testid="avatar-link"]')).not.toBeNull();
  });
});

describe("Notion-like fixture (Notion adapter)", () => {
  const doc = load("notion.html");

  it("splits the page into sections at headings, leaving out code blocks and the title", () => {
    expect(pickAdapter(doc, "127.0.0.1")).toBe(notion);
    expect(pickAdapter(new JSDOM("").window.document, "acme.notion.site")).toBe(notion);
    const t = texts(doc);
    expect(t.map((x) => x.split("\n")[0])).toEqual(["Background", "Goals", "Proposed approach", "Risks", "Rollout"]);
    expect(t.join("\n")).not.toContain("POST /visits");
    expect(t.join("\n")).not.toContain("Field app redesign: proposal");
    expect(t[1]).toContain("•\nLog a routine visit"); // bullets come through as text; the server normalizes them
    expect(t.map(countWords).map((n) => n >= MIN_WORDS)).toEqual([true, false, true, false, true]);
  });

  it("uses every block of a section as one unit, anchored on its first block", () => {
    const units = notion.find(doc);
    expect(units[0].els.map((e) => e.getAttribute("data-block-id"))).toEqual(["b01", "b02", "b03"]);
    expect(units[2].els.map((e) => e.getAttribute("data-block-id"))).toEqual(["b08", "b09", "b10", "b12"]);
  });
});

describe("article fixture (generic reader)", () => {
  const doc = load("article.html");

  it("reads the main article and leaves out page chrome, asides, captions and comments", () => {
    expect(pickAdapter(doc, "news.example")).toBe(article);
    const t = texts(doc);
    expect(t).toHaveLength(1);
    expect(t[0]).toMatch(/^For eleven years the Route 4 bus/); // the body: the headline is not part of it
    expect(t[0]).toContain("That never happened at 6:15");
    for (const absent of ["A small town's bus line", "The Fixture Gazette", "Business", "By Staff Reporter", "Illustration placeholder",
      "Related:", "Good to see a survey", "Most read", "Library extends"]) {
      expect(t[0]).not.toContain(absent);
    }
  });

  it("reads a page with no article as passages, leaving out labels", () => {
    const d = new JSDOM(`<div class="nav"><p>Home</p></div><div class="body">
      <p>${"word ".repeat(40)}</p><p>${"more ".repeat(40)}</p></div><div><p>${"side ".repeat(10)}</p></div>`).window.document;
    const units = article.find(d);
    expect(units.map((u) => u.kind)).toEqual(["passage"]);
    expect(extract(units[0].els, units[0].skip).text.split(" ")[0]).toBe("word");
  });

  it("splits a long page with no article into passages of nearby text, each of enough words", () => {
    const post = (w: string, n: number) => `<div class="post"><div class="meta">user · 2h</div><p>${(w + " ").repeat(n)}</p></div>`;
    const d = new JSDOM(`<main>${post("aa", 120)}${post("bb", 120)}${post("cc", 20)}${post("dd", 90)}</main>`).window.document;
    const units = article.find(d);
    expect(units.every((u) => u.kind === "passage")).toBe(true);
    const words = units.map((u) => extract(u.els, u.skip).text.split(/\s+/).length);
    expect(words.every((n) => n >= 75)).toBe(true);
    expect(units.length).toBeGreaterThanOrEqual(2);
  });

  it("gives a section front's cards no passages", () => {
    const cardLi = (w: string) => `<li><a href="/story" aria-label="story"></a><div>Kicker</div><div>${(w + " ").repeat(14)}</div><p>${(w + "x ").repeat(22)}</p></li>`;
    const d = new JSDOM(`<main><section><ul>${["a", "b", "c", "d", "e", "f"].map(cardLi).join("")}</ul></section></main>`).window.document;
    expect(article.find(d)).toEqual([]);
  });

  it("gives a calendar's event chips no passages: their text is a control's label", () => {
    // Google Calendar's week view (2026-12-16): each chip a <div role="button"> with its title hidden from screen
    // readers and a longer description for them in a span clipped to 1px.
    const chip = (i: number) =>
      `<div role="gridcell"><div role="presentation"><div role="button" tabindex="0">` +
      `<span aria-hidden="true"><span>Event ${i}</span></span>` +
      `<span class="sr">All day, Event ${i}, Calendar: Family, Accepted, December 21, 2026 to December 26, 2026, ` +
      `location not set, no description</span></div></div></div>`;
    const d = new JSDOM(`<div role="main"><div role="grid"><div role="row">${[1, 2, 3, 4, 5, 6].map(chip).join("")}` +
      `</div></div></div>`).window.document;
    expect(article.find(d)).toEqual([]);
    // the same descriptions in plain divs would be read: it is the role that leaves them out
    const plain = new JSDOM(d.body.innerHTML.replaceAll('role="button"', "")).window.document;
    expect(article.find(plain)).not.toEqual([]);
  });

  it("reads forum comments whose first paragraph is bare text", () => {
    const c = (w: string) => `<tr><td><span class="commtext">${(w + " ").repeat(50)}<p>${(w + "2 ").repeat(40)}</p></span></td></tr>`;
    const d = new JSDOM(`<table>${c("first")}${c("second")}</table>`).window.document;
    const t = texts(d, article).join(" ");
    expect(t).toContain("first first");
    expect(t).toContain("second2");
  });

  it("reads a news page's body paragraphs, not its headline, ads, captions or teasers", () => {
    const para = (w: string) => `<p>${(w + " ").repeat(30)}</p>`;
    const ad = `<div data-testid="StandardAd"><p>Advertisement</p><a href="#after">SKIP ADVERTISEMENT</a></div>`;
    const d = new JSDOM(`<div id="app"><header><nav><a href="/">Home</a></nav></header>
      <main><div>${ad}</div><article id="story">
        <header><h1>Headline here</h1><p id="summary">A short summary of the story for readers.</p></header>
        <section name="articleBody">
          <div class="col">${para("alpha")}${para("beta")}</div>${ad}
          <figure><img alt=""><figcaption>${"caption ".repeat(20)}</figcaption></figure>
          <div class="col"><h2>A subhead</h2>${para("gamma")}<ul><li>${"listed ".repeat(8)}</li></ul></div>
          <div class="col"><p><a href="/other">${"Read more about another story ".repeat(4)}</a></p></div>
        </section></article></main></div>`).window.document;
    const units = article.find(d);
    expect(units).toHaveLength(1);
    const t = extract(units[0].els, units[0].skip).text;
    expect(t.split("\n").map((l) => l.split(" ")[0])).toEqual(["alpha", "beta", "A", "gamma", "listed"]);
  });

  it("does not take a page-wide class for an ad slot", () => {
    const d = new JSDOM(`<body class="has-ads ad-ready"><main class="ads"><div><p>${"word ".repeat(80)}</p></div></main></body>`)
      .window.document;
    expect(article.find(d)).toHaveLength(1);
  });

  it("finds nothing on a homepage of linked teasers, or where there is too little text", () => {
    const card = (i: number) =>
      `<article><a href="/story/${i}"><h3>Story ${i}</h3><p>${"teaser words for a story ".repeat(8)}</p></a></article>`;
    const home = new JSDOM(`<main>${[1, 2, 3, 4, 5, 6].map(card).join("")}</main>`).window.document;
    expect(article.find(home)).toEqual([]);
    const front = new JSDOM(`<main>${"<div><a href='/s' aria-label='Story'></a><h3>A headline on this story</h3><p>A teaser of ten words for a story on the page.</p></div>".repeat(12)}</main>`).window.document;
    expect(article.find(front)).toEqual([]); // headlines as headings, with empty overlay links (the Guardian's front)
    const short = new JSDOM(`<article><p>${"word ".repeat(MIN_WORDS - 1)}</p></article>`).window.document;
    expect(article.find(short)).toEqual([]);
  });

  it("reads text that is not in paragraphs, as on older personal sites, but not a homepage's teasers", () => {
    const essay = new JSDOM(`<table><tr><td><a href="/">Home</a></td><td><font>${"one line of the essay ".repeat(10)}<br><br>
      ${"another line ".repeat(30)}<br><br><a href="/x">a link</a> ${"end ".repeat(10)}</font></td></tr></table>
      <p>Footer note.</p>`).window.document;
    const units = article.find(essay);
    expect(units.map((u) => u.els[0].localName)).toEqual(["td"]); // the cell holding the essay's own text
    const home = new JSDOM(`<main>${"<div><h3><a href='/s'>A headline of about nine words on this story</a></h3><p>A teaser of ten words for a story on the page.</p></div>".repeat(12)}
      <div>${"some loose words ".repeat(20)}</div></main>`).window.document;
    expect(article.find(home)).toEqual([]);
  });

  it("still reads an article written in short sections under many subheads", () => {
    const d = new JSDOM(`<article>${[1, 2, 3, 4, 5, 6].map((i) => `<h2>Tip ${i}</h2><p>${"advice words ".repeat(18)}</p>`).join("")}</article>`).window.document;
    expect(article.find(d)).toHaveLength(1);
  });

  it("gives each article on the page with enough text its own unit", () => {
    const d = new JSDOM(`<main><article><p>${"first ".repeat(80)}</p></article>
      <article><p>${"second ".repeat(80)}</p></article><article><p>${"third ".repeat(5)}</p></article></main>`).window.document;
    expect(texts(d, article).map((t) => t.split(" ")[0])).toEqual(["first", "second"]);
  });
});

// Synthetic markup in the shape each site served on 2026-12-02 (Reddit's from its documented custom elements).
const dom = (html: string) => new JSDOM(html).window.document;
const words = (w: string, n: number) => `${w} `.repeat(n).trim();

describe("long articles and live blogs", () => {
  const para = (w: string, n: number) => `<p>${words(w, n)}</p>`;
  const first = (d: Document) => article.find(d).map((u) => extract(u.els, u.skip).text.split(/\s+/)[0]);
  const lengths = (d: Document) => article.find(d).map((u) => countWords(extract(u.els, u.skip).text));

  it("keeps an article up to SPLIT_ABOVE words whole", () => {
    const d = dom(`<article>${para("a", 100)}${para("b", 100)}${para("c", 100)}${para("d", 100)}${para("e", SPLIT_ABOVE - 400)}</article>`);
    expect(lengths(d)).toEqual([SPLIT_ABOVE]);
  });

  it("scores a longer one in sections of about a window, each ending at a paragraph", () => {
    const d = dom(`<article>${Array.from({ length: 12 }, (_, i) => para(`p${i}`, 100)).join("")}</article>`);
    expect(lengths(d)).toEqual([300, 300, 300, 300]);
    expect(first(d)).toEqual(["p0", "p3", "p6", "p9"]);
  });

  it("breaks at a heading once a section has some length, and a short tail joins the section before", () => {
    const d = dom(`<article>${para("a", 120)}<h2>Early heading</h2>${para("b", 100)}${para("c", 100)}
      <h2>Next part</h2>${para("d", 340)}${para("e", 60)}</article>`);
    // the first heading comes at 120 words (too soon to break), the second at 322; "e" would start a section
    // of 60 words, so it joins the one before
    expect(first(d)).toEqual(["a", "Next"]);
    expect(lengths(d)).toEqual([322, 402]);
  });

  it("splits one long paragraph run but never inside a paragraph", () => {
    const blocks = [400, 400, 30].map((n) => ({ el: dom(`<p>x</p>`).querySelector("p")!, words: n }));
    expect(sections(blocks).map((s) => s.map((b) => b.words))).toEqual([[400], [400, 30]]);
  });

  it("reads each post of a live blog as its own text, and the summary above them", () => {
    const post = (w: string, ...ns: number[]) => `<div data-testid="live-blog-post"><h2>${w} headline</h2>
      <div class="byline">By Someone</div>${ns.map((n) => para(w, n)).join("")}</div>`;
    const d = dom(`<article>${para("summary", 90)}<div>${post("one", 120)}</div><div>${post("two", 40)}</div>
      <div>${post("three", 350, 350)}</div></article>`);
    // "two" is under the minimum, kept to show as "too short"; "three" is long, so it comes in sections
    expect(first(d)).toEqual(["summary", "one", "two", "three", "three"]);
    expect(lengths(d)[1]).toBe(122);
    expect(article.find(d).map((u) => !!u.shortPill)).toEqual([false, true, true, true, true]);
  });
});

describe("LinkedIn articles (/pulse/)", () => {
  const para = (w: string, n: number) => `<p><span>${words(w, n)}</span></p>`;
  it("reads the article body only when signed in: not the title, author or comments", () => {
    const d = dom(`<main><article><h1>A title for the piece</h1>
        <div><a href="/in/someone">Sam Author</a><p>${words("byline", 12)}</p></div>
        <div class="reader-content-blocks-container">${para("body", 60)}<h3>A heading</h3>${para("more", 60)}</div>
      </article>
      <article class="comments-comment-entity"><span>${words("comment", 120)}</span></article></main>`);
    expect(pickAdapter(d, "www.linkedin.com")).toBe(linkedin);
    const units = linkedin.find(d);
    expect(units.map((u) => u.kind)).toEqual(["article"]);
    const text = extract(units[0].els, units[0].skip).text;
    expect(text.split(/\s+/)[0]).toBe("body");
    expect(text).toContain("A heading");
    expect(text).not.toMatch(/byline|comment|Sam Author/);
  });

  it("reads the article body when signed out", () => {
    const d = dom(`<article class="article-main pulse"><header><h1>A title</h1><h3>Sam Author</h3></header>
      <div data-test-id="article-content-blocks"><div class="article-main__content">${para("body", 50)}</div>
        <div class="article-main__content">${para("more", 50)}</div></div></article>`);
    const units = linkedin.find(d);
    expect(units).toHaveLength(1);
    expect(extract(units[0].els, units[0].skip).text.split(/\s+/)[0]).toBe("body");
  });

  it("leaves a short article unlabeled", () => {
    expect(linkedin.find(dom(`<div class="reader-content-blocks-container">${para("short", 30)}</div>`))).toEqual([]);
  });
});

describe("X adapter", () => {
  it("reads each post's text in either markup, skipping names and links, and a quoted post on its own", () => {
    const d = dom(`<main>
      <article class="flex"><div class="x-middot-group"><a href="/a">Ana</a><span>@ana</span></div>
        <div dir="auto" lang="en" class="whitespace-pre-wrap"><span>${words("first", 90)}</span></div>
        <a href="/b/status/1"><article class="flex"><div dir="auto" lang="en"><span>${words("quoted", 20)}</span></div></article></a>
        <article class="flex"><div dir="auto" lang="en"><span>${words("inner", 12)}</span></div></article></article>
      <article data-testid="tweet"><div data-testid="User-Name"><div dir="ltr">Ben</div></div>
        <div data-testid="tweetText" dir="auto" lang="en">${words("old", 30)}</div></article></main>`);
    expect(pickAdapter(d, "x.com")).toBe(x);
    expect(pickAdapter(d, "127.0.0.1")).toBe(x); // the older markup's test ids
    expect(texts(d, x).map((t) => t.split(" ")[0])).toEqual(["first", "inner", "old"]);
  });

  it("on a post's own page, which has no name row, puts the chip on the name's line", () => {
    const d = load("x-post.html");
    const [main, reply] = x.find(d).map((u) => u.inline!() as Element);
    expect(main.id).toBe("name-line");
    expect(reply.className).toBe("x-middot-group");
  });
});

describe("Threads adapter", () => {
  it("reads each post's own text: not names, dates, counts or a quoted post's text", () => {
    const post = (body: string, quote = "") => `<div data-pressable-container="true">
      <a href="/@ana"><span dir="auto">ana</span></a><a href="/t/topic"><span dir="auto">Some topic</span></a>
      <time datetime="2026-12-01"><span dir="auto">12/01/26</span></time>
      <div><span dir="auto"><span>${body}</span></span></div>${quote}
      <div><span dir="auto">1.2K</span><span dir="auto">34</span></div></div>`;
    const quote = `<div data-pressable-container="true"><a href="/@ben"><span dir="auto">ben</span></a><time>x</time>
      <span dir="auto">${words("quoted", 40)}</span></div>`;
    const d = dom(`<div>${post(words("alpha", 80), quote)}${post(words("beta", 8))}</div>`);
    expect(pickAdapter(d, "www.threads.com")).toBe(threads);
    expect(texts(d, threads).map((t) => t.split(" ")[0])).toEqual(["alpha", "quoted", "beta"]);
  });
});

describe("Facebook adapter", () => {
  it("reads a post's message once, with the author's name for the chip", () => {
    const d = dom(`<div role="feed"><div role="article"><h2 data-ad-rendering-role="profile_name"><a href="/p">Page</a></h2>
      <div data-ad-rendering-role="story_message"><div data-ad-preview="message" data-ad-comet-preview="message">
        <div dir="auto">${words("post", 80)}</div></div></div>
      <div role="article" aria-label="Comment"><div dir="auto">${words("comment", 20)}</div></div></div></div>`);
    expect(pickAdapter(d, "www.facebook.com")).toBe(facebook);
    const units = facebook.find(d);
    expect(units.map((u) => extract(u.els).text.split(" ")[0])).toEqual(["post"]);
    expect((units[0].inline?.() as Element | null)?.textContent).toBe("Page");
  });
});

describe("Reddit adapter", () => {
  it("reads posts and comments, each comment on its own, in both markups", () => {
    const d = dom(`<shreddit-post><div slot="title">Title</div><div slot="text-body"><p>${words("post", 90)}</p></div></shreddit-post>
      <shreddit-comment><div slot="comment"><p>${words("parent", 80)}</p></div>
        <shreddit-comment><div slot="comment"><p>${words("reply", 10)}</p></div></shreddit-comment></shreddit-comment>
      <div class="usertext-body"><div class="md"><p>${words("old", 20)}</p></div></div>
      <form><div class="usertext-body"><div class="md">${words("draft", 5)}</div></div></form>`);
    expect(pickAdapter(d, "old.reddit.com")).toBe(reddit);
    expect(pickAdapter(d, "127.0.0.1")).toBe(reddit);
    expect(texts(d, reddit).map((t) => t.split(" ")[0])).toEqual(["post", "parent", "reply", "old"]);
  });
});

describe("GitHub adapter", () => {
  it("reads every Markdown body (description, comments, README), not the editor's preview or a commit's title", () => {
    const d = dom(`<div data-testid="issue-body"><div data-testid="markdown-body" class="markdown-body"><div class="markdown-body"><p>${words("desc", 80)}</p></div></div></div>
      <div class="timeline-comment"><table><tbody><tr><td class="comment-body markdown-body js-comment-body"><p>${words("comment", 20)}</p></td></tr></tbody></table></div>
      <article class="markdown-body entry-content"><h1>Readme</h1><p>${words("readme", 100)}</p></article>
      <form><div class="js-preview-body markdown-body"><p>${words("draft", 10)}</p></div></form>
      <div><span>added a commit that references this issue</span><div class="commitMessageText">
        <a class="commitHashLink" href="/o/r/commit/abc"><div class="markdown-body"><p>fix #12</p></div></a></div></div>`);
    expect(pickAdapter(d, "github.com")).toBe(github);
    expect(texts(d, github).map((t) => t.split(/\s/)[0])).toEqual(["desc", "comment", "Readme"]);
  });
});
