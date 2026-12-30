// Site adapters: split a page into units (a post, a doc section, an article body).
//
// Each adapter recognizes its site by hostname or by DOM shape, so the synthetic fixture pages (served from
// 127.0.0.1) exercise the same code as the real sites. Real markup changes often. Checked against the live
// sites: LinkedIn 2026-11-24 and 2026-12-01; X, Threads, Facebook (logged out) and GitHub 2026-12-02; Hacker News
// and GitHub issue and pull request pages 2026-12-15; arXiv 2026-12-15. Reddit
// (its "shreddit" markup) and Notion are untested on the live sites. Substack and Medium need no adapter of
// their own: the generic article reader reads their posts.

import { MIN_WORDS, countWords } from "../shared/settings";
import type { SkipFn } from "./text";

export type Placement = "above-right" | "right-gutter";

export interface UnitCandidate {
  kind: "linkedin-post" | "linkedin-comment" | "x-post" | "threads-post" | "facebook-post" | "reddit-post" | "github-comment" |
    "hn-post" | "hn-comment" | "arxiv-abstract" | "notion-section" | "article" | "passage";
  els: Element[]; // read in order and joined; els[0] identifies the unit across rescans
  skip?: SkipFn; // elements inside els to leave out of the text
  placement: Placement; // where a floating badge goes when there is no inline spot
  /** Where to put the badge as a chip in the page's own header: an element to append it to (the author's name
   * line), or one to put it right after, or null to float it. */
  inline?: () => Inline | null;
  /** Show the muted "too short" badge even when it floats (normally only inline chips show it): for posts on a
   * page of posts, so a short one reads as skipped on purpose rather than missed. */
  shortPill?: boolean;
  /** Never show "too short" (sites where nearly every post is: a chip on each would be noise). */
  quietShort?: boolean;
}

export type Inline = Element | { follow: Element };

export interface Adapter {
  name: string;
  matches(doc: Document, hostname: string): boolean;
  find(doc: Document): UnitCandidate[];
}

const hostIs = (hostname: string, site: string) => hostname === site || hostname.endsWith("." + site);

/** The last element matching `sel` that comes before `text`, from the nearest of `text`'s ancestors (at most
 * `levels` up) that holds one: the header of the post or comment `text` belongs to. */
export function headerBefore(text: Element, sel: string, levels = 8): Element | null {
  let e = text.parentElement;
  for (let up = 0; e && up < levels; e = e.parentElement, up++) {
    const found = [...e.querySelectorAll(sel)].filter(
      (h) => h.compareDocumentPosition(text) & Node.DOCUMENT_POSITION_FOLLOWING && !h.contains(text),
    );
    if (found.length) return found.at(-1)!;
  }
  return null;
}

/** The line a name sits on: its nearest ancestor (or itself) that is not laid out inline, so a chip appended
 * there follows the name on the same line. Never above `stop`. */
export function lineOf(name: Element, stop: Element): Element {
  let e = name;
  while (e !== stop && e.parentElement && /^(?:inline|contents)$/.test(getComputedStyle(e).display)) e = e.parentElement;
  return e;
}

/** The first link with text inside `el` (a name rather than an avatar), or null. */
const nameLink = (el: Element) => [...el.querySelectorAll("a")].find((a) => a.textContent?.trim()) ?? null;

/** Keep only elements with no ancestor in the list. */
function outermost(els: Element[]): Element[] {
  const set = new Set(els);
  return els.filter((el) => {
    for (let p = el.parentElement; p; p = p.parentElement) if (set.has(p)) return false;
    return true;
  });
}

// ----------------------------------------------------------------------------------------------- LinkedIn
//
// Two markups. The current feed (checked on linkedin.com on 2026-11-24) has hashed class names, so it is read
// by test ids and roles: the feed is [data-testid="mainFeed"], each post a [role="listitem"] with a
// componentkey, and every post or comment text a <span data-testid="expandable-text-box">. "…more" is a CSS
// line clamp over the full text plus a <button> inside the box, which extraction skips, so the whole post is
// read even while collapsed. Outside the home feed (a person's "recent activity" pages, checked on 2026-12-01)
// there is no mainFeed: the list has its own test id, but each post is still a [role="listitem"] whose
// componentkey starts "update-card", as most home-feed posts are too. Comments sit under a componentkey containing "li:comment" or a
// data-testid containing "commentList", each one under a componentkey containing "li:comment". On a post's own page (/feed/update/urn:li:activity:…, checked on
// 2026-12-06) the post is the same listitem, but the comment list's container wraps it too. The older markup (.feed-shared-update-v2 / .update-components-text)
// is kept for pages that still serve it.

export const LINKEDIN_POST =
  '[data-testid="mainFeed"] [role="listitem"], [role="listitem"][componentkey^="update-card"], ' +
  'div.feed-shared-update-v2, div[data-urn^="urn:li:activity:"], div[data-id^="urn:li:activity:"]';
export const LINKEDIN_TEXT =
  '[data-testid="expandable-text-box"], ' +
  ".update-components-text, .feed-shared-update-v2__description, .feed-shared-inline-show-more-text, .feed-shared-text";
const LINKEDIN_COMMENT =
  '[componentkey*="li:comment"], [data-testid*="commentList"], ' +
  ".comments-comment-list, .comments-comments-list, .comments-comment-item";
/** One comment (or reply): its avatar, name row and text. */
const LINKEDIN_COMMENT_ITEM = '[componentkey*="li:comment"], .comments-comment-item, .comments-comment-entity';

// An article (linkedin.com/pulse/…, newsletters too; checked on 2026-12-02). Signed in, it is a bare <article>
// with the body in .reader-content-blocks-container and each comment an <article> of its own; signed out, the
// body is [data-test-id="article-content-blocks"] in an <article class="pulse">. The body alone is read, as the
// article reader reads one (in sections when long), without the title, author or comments (left out as on posts).
const LINKEDIN_ARTICLE = '.reader-content-blocks-container, article.pulse [data-test-id="article-content-blocks"]';

export const linkedin: Adapter = {
  name: "linkedin",
  matches: (doc, hostname) => hostIs(hostname, "linkedin.com") || !!doc.querySelector(LINKEDIN_POST),
  find(doc) {
    const body = doc.querySelector(LINKEDIN_ARTICLE);
    if (body) {
      return articleUnits(body);
    }
    // One unit per post text (the author's commentary, and separately the text of a post it reshares) and one
    // per comment or reply. A text is a comment's when its nearest comment container lies inside its post, or
    // when it has no post: a post's own page wraps the post itself in the comment list (so a comment container
    // around the whole post doesn't count), and its comments sit beside the post rather than in it.
    const texts = outermost(
      [...doc.querySelectorAll(LINKEDIN_TEXT)].filter((t) => t.closest(LINKEDIN_POST) || t.closest(LINKEDIN_COMMENT_ITEM)),
    );
    return texts.map((t) => {
      const post = t.closest(LINKEDIN_POST);
      const comment = t.closest(LINKEDIN_COMMENT);
      if (post && !(comment && post.contains(comment))) {
        return { kind: "linkedin-post", els: [t], placement: "above-right", inline: () => linkedinHeaderRow(t) };
      }
      // Most comments are a line or two: a "too short" chip under nearly every one would be noise.
      return { kind: "linkedin-comment", els: [t], placement: "above-right", quietShort: true, inline: () => linkedinHeaderRow(t) };
    });
  },
};

const PROFILE_LINK = 'a[href*="/in/"], a[href*="/company/"], a[href*="/school/"], a[href*="/showcase/"]';

/** The row holding the author's name (and "• 2nd") for the post or comment that `text` belongs to.
 *
 * Current markup: the author's avatar is an image link, and the link right after it with the same href is the
 * name. That pairing skips the "X likes this" line above (its name link has its own small avatar, but an
 * earlier one) and the "Promoted by" link below the name. Inside the name link a chain of single-child wrappers
 * leads to a flex row of [name, degree]: the first element with two or more children that are laid out. A
 * comment's name link holds a column of [name row, headline] on the way: the chain goes on through its first
 * child, so the chip follows the name rather than landing under the headline.
 * Older markup: `.update-components-actor__name` (a comment's `.comments-post-meta__name-text`). */
export function linkedinHeaderRow(text: Element): Element | null {
  const item = text.closest(LINKEDIN_COMMENT_ITEM);
  const within = text.closest(LINKEDIN_POST);
  const post = item && (!within || within.contains(item)) ? item : within;
  if (!post) return null;
  const old = post.querySelector(".update-components-actor__name, .comments-post-meta__name-text");
  if (old && old.compareDocumentPosition(text) & Node.DOCUMENT_POSITION_FOLLOWING) return old;
  const links = [...post.querySelectorAll(PROFILE_LINK)].filter((a) => {
    if (text.contains(a) || !(a.compareDocumentPosition(text) & Node.DOCUMENT_POSITION_FOLLOWING)) return false;
    const r = a.getBoundingClientRect();
    return !(r.width > 0 && r.height === 0); // collapsed duplicates
  });
  const hasText = (a: Element) => !!a.textContent?.trim();
  const path = (a: Element) => (a.getAttribute("href") ?? "").split(/[?#]/)[0];
  const paired = links.filter((a, i) => i > 0 && hasText(a) && !hasText(links[i - 1]) && path(a) === path(links[i - 1]));
  const name = paired.at(-1) ?? links.filter(hasText).at(-1);
  if (!name) return null;
  let row: Element = name;
  for (let kids = layoutChildren(row); kids.length === 1 || (kids.length >= 2 && isColumn(row)); kids = layoutChildren(row)) {
    row = kids[0];
  }
  return layoutChildren(row).length >= 2 ? row : name;
}

function isColumn(el: Element): boolean {
  const s = getComputedStyle(el);
  return /flex/.test(s.display) && s.flexDirection.startsWith("column");
}

/** Children that hold something: not our own chip, and not the empty spans a hover card puts around the
 * link's content while it is open (focus guards and an aria-owns span). Counting those made the chip jump
 * into the name's own cell, over the name. */
function layoutChildren(el: Element): Element[] {
  return [...el.children].filter(
    (c) =>
      c.localName !== "authentic-chip" &&
      !c.hasAttribute("data-floating-ui-focus-guard") &&
      !c.hasAttribute("data-floating-ui-inert") &&
      (!!c.textContent?.trim() || !!c.querySelector("img, svg")),
  );
}

// ------------------------------------------------------------------------------------------------------ X
//
// Two markups. The one served logged out on 2026-12-02 uses utility classes and no test ids: each post is an
// <article>, its text a <div dir="auto" lang="…">, and the name row a ".x-middot-group". The older one (still
// what many logged-in timelines get) has article[data-testid="tweet"], [data-testid="tweetText"] and
// [data-testid="User-Name"]. On a post's own page (/status/…, checked logged out on 2026-12-30) the main post has no
// ".x-middot-group": the name and the handle are two lines, so the chip ends the name's line.
// Every post is read: the timeline, profiles, a thread's replies, and a quoted post on its own. Long posts and X's
// long-form articles are the ones with enough words for a verdict.

const X_POST = 'article[data-testid="tweet"], article';
const X_NAME_ROW = '[data-testid="User-Name"], .x-middot-group';
const X_TEXT =
  '[data-testid="tweetText"], [data-testid="twitterArticleRichTextView"], [data-testid="longformRichTextComponent"], ' +
  'div[dir="auto"][lang]';

/** The line with the author's name, for a post with no name row: the parent of the last profile link before the
 * text that isn't an @handle (the avatar's link has no text, and "Name reposted" comes before the name). */
function xNameLine(post: Element, text: Element): Element | null {
  const links = [...post.querySelectorAll('a[href^="/"]')].filter(
    (a) =>
      /^\/\w+$/.test(a.getAttribute("href")!) &&
      /^[^@]/.test(a.textContent?.trim() ?? "") &&
      a.closest(X_POST) === post &&
      !text.contains(a) &&
      a.compareDocumentPosition(text) & Node.DOCUMENT_POSITION_FOLLOWING,
  );
  return links.at(-1)?.parentElement ?? null;
}

export const x: Adapter = {
  name: "x",
  matches: (doc, hostname) =>
    hostIs(hostname, "x.com") || hostIs(hostname, "twitter.com") || !!doc.querySelector('article[data-testid="tweet"]'),
  find(doc) {
    const texts = [...doc.querySelectorAll(X_TEXT)].filter((t) => t.closest(X_POST) && !t.closest("a, button"));
    // The badge ends the post's own name row (name, handle, time). Most posts are under MIN_WORDS, and a "too
    // short" chip on nearly every one would be noise, so short ones show nothing.
    return outermost(texts).map((t) => ({
      kind: "x-post",
      els: [t],
      placement: "above-right",
      quietShort: true,
      inline: () => {
        const post = t.closest(X_POST);
        if (!post) return null;
        return [...post.querySelectorAll(X_NAME_ROW)].find((r) => r.closest(X_POST) === post) ?? xNameLine(post, t);
      },
    }));
  },
};

// ---------------------------------------------------------------------------------------------- Threads
//
// Hashed class names only (checked 2026-12-02). A post is the innermost [data-pressable-container] holding a
// <time>; a quoted post is a container inside it. The text is the post's own <span dir="auto"> with the most
// words that is not a link (the author's name, a topic tag), not the date, and not a count (likes, replies).

const THREADS_POST = "[data-pressable-container]";

export const threads: Adapter = {
  name: "threads",
  matches: (_doc, hostname) => hostIs(hostname, "threads.com") || hostIs(hostname, "threads.net"),
  find(doc) {
    const out: UnitCandidate[] = [];
    for (const post of doc.querySelectorAll(THREADS_POST)) {
      const own = (el: Element) => el.closest(THREADS_POST) === post;
      if (![...post.querySelectorAll("time")].some(own)) continue;
      let best: Element | null = null;
      let most = 2; // at least three words: never a count or a name
      for (const sp of post.querySelectorAll('span[dir="auto"]')) {
        if (!own(sp) || sp.parentElement?.closest('span[dir="auto"]') || sp.closest("a") || sp.querySelector("time")) continue;
        const n = countWords(sp.textContent ?? "");
        if (n > most) [best, most] = [sp, n];
      }
      if (!best) continue;
      // right after the username, before the time (whose box stretches to the post's right edge); short posts,
      // most of them, show nothing
      const user = [...post.querySelectorAll('a[href^="/@"]')].find((a) => own(a) && a.textContent?.trim() && !a.querySelector("img"));
      const time = [...post.querySelectorAll("time")].find(own);
      out.push({
        kind: "threads-post",
        els: [best],
        placement: "above-right",
        quietShort: true,
        inline: () => {
          if (!user?.isConnected || !time) return null;
          let row = user.parentElement;
          while (row && !row.contains(time)) row = row.parentElement;
          const cell = row && [...row.children].find((c) => c.contains(user));
          return cell ? { follow: cell } : null;
        },
      });
    }
    return out;
  },
};

// --------------------------------------------------------------------------------------------- Facebook
//
// Hashed class names, but the post's message keeps data attributes that ad tooling reads (checked on a public
// page, logged out, 2026-12-02): [data-ad-rendering-role="story_message"] around [data-ad-preview="message"],
// and the author's name in [data-ad-rendering-role="profile_name"]. Comments are left out (mostly short).
// Signed in (checked 2026-12-02) there is no [role="article"] around a post; its profile_name is the last one
// before the message, two levels up. The badge ends the name's line (the author, or the group).

const FB_MESSAGE =
  '[data-ad-rendering-role="story_message"], [data-ad-preview="message"], [data-ad-comet-preview="message"]';

export const facebook: Adapter = {
  name: "facebook",
  matches: (_doc, hostname) => hostIs(hostname, "facebook.com"),
  find(doc) {
    return outermost([...doc.querySelectorAll(FB_MESSAGE)]).map((m) => ({
      kind: "facebook-post",
      els: [m],
      placement: "above-right",
      inline: () => {
        const name = headerBefore(m, '[data-ad-rendering-role="profile_name"]', 6);
        const link = name && nameLink(name);
        return name && link ? lineOf(link, name) : name;
      },
    }));
  },
};

// ----------------------------------------------------------------------------------------------- Reddit
//
// Reddit's current markup ("shreddit", custom elements with light-DOM slots): a post's text in
// shreddit-post [slot="text-body"], a comment's in shreddit-comment [slot="comment"]; old.reddit.com puts both
// in .usertext-body .md. Posts and comments alike: long comments are much of what people read there. Not
// checked on the live site (it is closed to the browsers this was built with).

const REDDIT_TEXT =
  'shreddit-post [slot="text-body"], shreddit-comment [slot="comment"], .usertext-body .md, [data-post-click-location="text-body"]';

export const reddit: Adapter = {
  name: "reddit",
  matches: (doc, hostname) => hostIs(hostname, "reddit.com") || !!doc.querySelector("shreddit-post, shreddit-comment"),
  find(doc) {
    // the badge ends the author line: a post's credit bar, a comment's meta row, old Reddit's tagline
    return outermost([...doc.querySelectorAll(REDDIT_TEXT)].filter((t) => !t.closest("form, textarea"))).map((t) => ({
      kind: "reddit-post",
      els: [t],
      placement: "above-right",
      inline: () => headerBefore(t, '[slot="credit-bar"], [slot="commentMeta"], .tagline', 4),
    }));
  },
};

// ----------------------------------------------------------------------------------------------- GitHub
//
// Everything written in Markdown is a .markdown-body (checked 2026-12-02): an issue's or pull request's
// description, every comment and review comment, discussions, READMEs and release notes. The new React issue
// pages and the older pull request pages both use it. Each outermost one is a unit; the comment editor's
// preview is left out, and so is one inside a link: in a timeline row like "added a commit that references this
// issue", the commit's one-line title is a .markdown-body inside the commit link (checked 2026-12-15). It is a
// label, not something anyone posted, and its badge could only say "too short", floating over the next row.

// The author's name link: a.author on the older pages; on the React issue pages, issue-body-header-author for the
// description and avatar-link for each comment (checked 2026-12-15). Without the last, comment badges floated at
// the comment's top right instead of following the name as the description's does.
const GITHUB_AUTHOR = 'a.author, a[data-testid="issue-body-header-author"], a[data-testid="avatar-link"]';
// A pull request's description (React pages, checked 2026-12-15) heads it "Created by name on date", where the
// name is a plain span with a hashed class. The chip follows that span, so it reads "name [badge] on date" as the
// comments do. Every comment, review and review-thread reply on those pages has an avatar-link.
const GITHUB_PR_AUTHOR = '[class*="actorLogin"]';

export const github: Adapter = {
  name: "github",
  matches: (_doc, hostname) => hostIs(hostname, "github.com"),
  find(doc) {
    const bodies = [...doc.querySelectorAll(".markdown-body")].filter(
      (b) => !b.closest('form, textarea, .js-preview-body, [data-testid="markdown-editor"], a'),
    );
    // the badge follows the comment author's name ("name [badge] commented 2 days ago")
    return outermost(bodies).map((b) => ({
      kind: "github-comment",
      els: [b],
      placement: "above-right",
      inline: () => {
        const author = headerBefore(b, `${GITHUB_AUTHOR}, ${GITHUB_PR_AUTHOR}`, 5);
        if (!author?.textContent?.trim()) return null;
        return author.matches(GITHUB_PR_AUTHOR) ? { follow: author } : lineOf(author, author.parentElement ?? author);
      },
    }));
  },
};

// ------------------------------------------------------------------------------------------------- Notion

const NOTION_CONTENT = ".notion-page-content";
const NOTION_HEADING = /\bnotion-(?:header|sub_header|sub_sub_header)-block\b/;
// Blocks that are not prose: their text would only add noise to a section.
const NOTION_NON_PROSE = /\bnotion-(?:code|equation|table_of_contents|divider|image|embed|bookmark|callout_icon)-block\b/;

export const notion: Adapter = {
  name: "notion",
  matches: (doc, hostname) =>
    hostIs(hostname, "notion.so") || hostIs(hostname, "notion.site") || !!doc.querySelector(NOTION_CONTENT),
  find(doc) {
    const out: UnitCandidate[] = [];
    for (const content of doc.querySelectorAll(NOTION_CONTENT)) {
      let section: Element[] = [];
      const flush = () => {
        if (section.length) out.push({ kind: "notion-section", els: section, placement: "right-gutter" });
        section = [];
      };
      for (const block of content.children) {
        if (!block.hasAttribute("data-block-id")) continue;
        if (NOTION_HEADING.test(block.className)) flush();
        if (NOTION_NON_PROSE.test(block.className)) continue;
        section.push(block);
      }
      flush();
    }
    return out;
  },
};

// ------------------------------------------------------------------------------------------- Hacker News
//
// Checked 2026-12-15. An item page is a table: the submission's title row (.titleline: the link and the site),
// its subtext row, then its text, if it has one (.toptext: Ask HN, Show HN); the comments are rows of their
// own, each a .comhead line (author, age, links) above a .commtext. The badge follows the title, as it follows
// the author's name on other sites, and ends each comment's header line. Without this adapter the generic
// passage reader floats the badge beside the text, on the right edge of the page. Most comments are under
// MIN_WORDS, so they get no "too short" chip.

export const hackernews: Adapter = {
  name: "hackernews",
  matches: (doc, hostname) =>
    hostIs(hostname, "news.ycombinator.com") || !!doc.querySelector("table.fatitem .titleline, .comment-tree .commtext"),
  find(doc) {
    const out: UnitCandidate[] = [];
    for (const t of doc.querySelectorAll("table.fatitem .toptext")) {
      // a link submission has an empty .toptext: no unit, or its title would get a "too short" chip
      if (t.closest("form") || !t.textContent?.trim()) continue;
      out.push({
        kind: "hn-post",
        els: [t],
        placement: "above-right",
        inline: () => {
          const title = t.closest("table.fatitem")?.querySelector(".titleline");
          return title ? { follow: title } : null;
        },
      });
    }
    for (const t of doc.querySelectorAll(".commtext")) {
      if (t.closest("form")) continue;
      out.push({
        kind: "hn-comment",
        els: [t],
        placement: "above-right",
        inline: () => headerBefore(t, ".comhead", 3),
        quietShort: true,
      });
    }
    return out;
  },
};

// ------------------------------------------------------------------------------------------------ arXiv
//
// Checked 2026-12-15. A listing page (/list/<category>/new) is a <dl id="articles"> per section (new, cross-lists,
// replacements): each paper a <dt> (its number and the abs, pdf and html links) and a <dd> holding div.meta with
// the title (.list-title), authors, comments, subjects and then the abstract, a bare <p class="mathjax">. Only
// the abstract is read: the metadata lines are names and category codes. The badge ends the title, as it follows
// the author's name on other sites. Without this adapter the generic passage reader ran entries together in
// passages, so badges landed partway into abstracts or on the "Showing new listings" heading. /list/<cat>/recent
// has the same entries without abstracts: nothing to read, so no badges. An abstract page (/abs/<id>) has
// h1.title and blockquote.abstract. Both start with a label hidden by the stylesheet (span.descriptor: "Title:",
// "Abstract:"), which is left out. Math typeset by MathJax reads as its rendered characters (the TeX source is a
// <script>). Other arXiv pages (search, the HTML paper view, help) go to the generic reader.

const ARXIV_LISTING = "dl#articles dd";
const ARXIV_ABS = "#abs blockquote.abstract";
const skipDescriptor = (el: Element) => el.matches(".descriptor");

export const arxiv: Adapter = {
  name: "arxiv",
  matches: (doc, hostname) =>
    hostIs(hostname, "arxiv.org") || !!doc.querySelector(`${ARXIV_LISTING} .list-title, ${ARXIV_ABS}`),
  find(doc) {
    const out: UnitCandidate[] = [];
    for (const dd of doc.querySelectorAll(ARXIV_LISTING)) {
      const abstract = dd.querySelector(".meta > p");
      const title = dd.querySelector(".list-title");
      if (!abstract || !title) continue;
      out.push({ kind: "arxiv-abstract", els: [abstract], skip: skipDescriptor, placement: "above-right", inline: () => title });
    }
    for (const abstract of doc.querySelectorAll(ARXIV_ABS)) {
      const title = abstract.parentElement?.querySelector("h1.title");
      out.push({
        kind: "arxiv-abstract",
        els: [abstract],
        skip: skipDescriptor,
        placement: "above-right",
        inline: () => title ?? null,
      });
    }
    if (out.length || doc.querySelector("dl#articles")) return out;
    return article.find(doc);
  },
};

// ------------------------------------------------------------------------------------- generic main article
//
// For any other site the user switches on. A unit is an article's own prose: its paragraphs, list items,
// quotes and subheads, read in order. Reading those rather than the whole container leaves out what news
// pages put between paragraphs (ads and their "Advertisement" labels, captions, share buttons, sign-up
// boxes), and the badge sits beside the text column rather than at the edge of a full-width wrapper.
//
// Text that is mostly link text is not prose: it is navigation, or a homepage's teasers for other pages, so a
// homepage usually has no unit (teaserPage below). A page gets a badge only where the reader finds at least MIN_WORDS words.

const ARTICLE_ROOTS =
  'article, [itemprop="articleBody"], .post-content, .entry-content, .article-body, .article-content';
const NOT_ARTICLE =
  'nav, aside, footer, figure, figcaption, [role="navigation"], [role="complementary"], [role="contentinfo"], ' +
  '[role="dialog"], .comments, #comments, .comment, .related, .newsletter, .share, .social, .byline, ' +
  '.references, .reflist, .footnotes, [role="doc-endnotes"], [role="doc-bibliography"]';
// Site furniture: never text, on any page. On a page with no article, comments are the text (a forum, a Q&A
// page), so passages leave out only this.
const NOT_TEXT =
  'nav, aside, footer, figure, figcaption, [role="navigation"], [role="complementary"], [role="contentinfo"], ' +
  '[role="dialog"], .newsletter, .share, .social, .references, .reflist, .footnotes, [role="doc-endnotes"], ' +
  '[role="doc-bibliography"], .navbox';
const PROSE = "p, li, blockquote, h2, h3, h4";
// Controls: text inside one is a label for something to click, not prose, whether the page uses a real <a> or
// <button> or a <div> with an ARIA role. Google Calendar's event chips are <div role="button">, each with a
// screen-reader description of 15 to 25 words ("All day, <title>, Calendar: <name>, Accepted, <dates>"), so
// a week's chips read as a passage of short paragraphs (2026-12-16).
const CONTROL =
  'a, button, [role="button"], [role="link"], [role="menuitem"], [role="menuitemcheckbox"], ' +
  '[role="menuitemradio"], [role="option"], [role="tab"], [role="switch"], [role="checkbox"], [role="radio"]';

// Ad slots, by a whole word in an id, class or test id ("story-ad-1-wrapper", "StandardAd", "sponsored-post"),
// and the label paragraphs ads leave behind.
const AD_WORD = /^(?:ads?|advert|advertisement|advertising|sponsor|sponsored|promo|promoted|dfp|gpt)$/i;
const AD_LABEL = /^(?:advertisement|skip advertisement|sponsored(?: content)?|ad)$/i;

/** In an ad slot: a few levels up at most, so a page-wide class such as <body class="has-ads"> doesn't count. */
function adSlot(el: Element, root: Element | null): boolean {
  let e: Element | null = el;
  for (let up = 0; e && e !== root && up < 6 && !/^(?:body|html|main|article)$/.test(e.localName); e = e.parentElement, up++) {
    const names = [e.id, e.getAttribute("class") ?? "", e.getAttribute("data-testid") ?? ""].join(" ");
    if (!names.trim()) continue;
    const words = names.replace(/([a-z])([A-Z])/g, "$1 $2").split(/[^A-Za-z]+/);
    if (words.some((w) => AD_WORD.test(w))) return true;
  }
  return false;
}

/** Prose blocks under `root` (or the whole page), outermost first, in document order. A block inside
 * something that is not article text is left out, unless that something is `root` itself or holds it. */
function proseBlocks(scope: ParentNode, root: Element | null, notText = NOT_ARTICLE): Block[] {
  const out: Block[] = [];
  let last: Element | null = null;
  for (const el of scope.querySelectorAll(PROSE)) {
    if (last?.contains(el)) continue;
    const not = el.closest(notText);
    if (not && !(root && not.contains(root))) continue;
    if (el.closest(CONTROL)) continue;
    const text = el.textContent?.trim() ?? "";
    const n = countWords(text);
    if (!n || AD_LABEL.test(text) || adSlot(el, root)) continue;
    let linked = 0;
    for (const a of el.querySelectorAll("a")) linked += countWords(a.textContent ?? "");
    if (linked > n / 2) continue;
    out.push({ el, words: n });
    last = el;
  }
  return out;
}

/** Prose words under each ancestor of the blocks, up to `top`. */
function wordsByAncestor(blocks: { el: Element; words: number }[], top: Element): Map<Element, number> {
  const m = new Map<Element, number>();
  for (const b of blocks) {
    for (let e = b.el.parentElement; e; e = e.parentElement) {
      m.set(e, (m.get(e) ?? 0) + b.words);
      if (e === top) break;
    }
  }
  return m;
}

/** From `from`, go down while one child holds most of the prose: the tightest element around the text. */
function narrow(from: Element, byEl: Map<Element, number>): Element {
  let el = from;
  for (;;) {
    const total = byEl.get(el) ?? 0;
    const child = [...el.children].find((c) => (byEl.get(c) ?? 0) >= total * 0.8);
    if (!child || !(byEl.get(child) ?? 0)) return el;
    el = child;
  }
}

/** A page of headlines and teasers (a homepage, a section front) rather than an article: short paragraphs,
 * each a summary of a different story, between headlines that are links or headings. Read as one text they
 * mean nothing. Short paragraphs alone are not enough (some articles are written that way), nor are links or
 * headings alone (a reference article is link-heavy, a listicle is heading-heavy). Words per paragraph, not
 * counting headings, measured on 2026-12-01:
 *   NYT homepage 11, with 59% of its words in links;  Guardian front 19, with 48% of blocks headings (its
 *   cards' links are empty overlays);  articles 37 to 75 (NYT, a Guardian listicle with 32% headings, Wikipedia
 *   with 42% links). */
function teaserPage(root: Element, blocks: { el: Element; words: number }[]): boolean {
  const isHeading = (b: { el: Element }) => /^h[2-4]$/.test(b.el.localName);
  const paras = blocks.filter((b) => !isHeading(b));
  if (!paras.length) return true;
  if (paras.reduce((n, b) => n + b.words, 0) / paras.length >= 25) return false;
  let linked = 0;
  for (const a of root.querySelectorAll("a")) linked += countWords(a.textContent ?? "");
  return linked > 0.3 * countWords(root.textContent ?? "") || blocks.length - paras.length > 0.25 * blocks.length;
}

type Block = { el: Element; words: number };
const sumWords = (blocks: Block[]) => blocks.reduce((n, b) => n + b.words, 0);

// A live blog: one article holding many posts, each with its own author and time (nytimes.com/live, checked on
// 2026-12-02: longer posts, and short reporter updates between them). Each post is a text of its own.
const LIVE_POST =
  '[data-testid="live-blog-post"], [data-testid="reporter-update"], [itemprop="liveBlogUpdate"], .live-blog-post';

// Long texts are scored in sections, so the part on screen is labeled in seconds instead of after the whole
// text has been read. A section is about one model window (512 tokens, roughly 380 words): it ends at a
// paragraph once it would pass SECTION_WORDS, or at a heading once it has SECTION_MIN words, and a shorter
// tail joins the section before it. Texts up to SPLIT_ABOVE words stay whole.
export const SPLIT_ABOVE = 500;
const SECTION_WORDS = 350;
const SECTION_MIN = 150;

export function sections(blocks: Block[]): Block[][] {
  if (sumWords(blocks) <= SPLIT_ABOVE) return [blocks];
  const out: Block[][] = [];
  let cur: Block[] = [];
  let n = 0;
  for (const b of blocks) {
    const heading = /^h[2-4]$/.test(b.el.localName);
    if (n >= SECTION_MIN && (heading || n + b.words > SECTION_WORDS)) {
      out.push(cur);
      cur = [];
      n = 0;
    }
    cur.push(b);
    n += b.words;
  }
  if (n < SECTION_MIN && out.length) out.at(-1)!.push(...cur);
  else if (cur.length) out.push(cur);
  return out;
}

/** An article's text as units: one, or its sections when it is long, or on a live blog each post (and the
 * text around the posts, such as a summary at the top) on its own, in sections when long. */
function articleUnits(root: Element): UnitCandidate[] {
  const blocks = proseBlocks(root, root);
  if (sumWords(blocks) < MIN_WORDS || teaserPage(root, blocks)) return [];
  const posts = outermost([...root.querySelectorAll(LIVE_POST)]);
  const texts: { blocks: Block[]; post: boolean }[] = [];
  if (posts.length >= 2) {
    // runs of blocks that share a post (or no post), in page order
    let key: Element | null | undefined;
    for (const b of blocks) {
      const k = posts.find((p) => p.contains(b.el)) ?? null;
      if (k !== key || !texts.length) texts.push({ blocks: [], post: !!k });
      texts.at(-1)!.blocks.push(b);
      key = k;
    }
  } else texts.push({ blocks, post: false });
  // a post too short to score is kept, to show as "too short"; other short text around the posts is dropped
  return texts
    .filter((t) => t.post || sumWords(t.blocks) >= MIN_WORDS)
    .flatMap((t) =>
      sections(t.blocks).map((sec) => ({
        kind: "article" as const,
        els: sec.map((b) => b.el),
        skip: (el: Element) => el.matches(NOT_ARTICLE),
        placement: "right-gutter" as const,
        shortPill: t.post,
      })),
    );
}

/** Pages whose text is not in paragraphs (lines broken with <br>, as on many older personal sites): the
 * element holding the most words of its own text, outside links, if that is more than all the page's
 * paragraphs hold (so a homepage's teasers in paragraphs never fall through to here). */
function bareText(doc: Document, proseWords: number): UnitCandidate | null {
  const own = new Map<Element, number>();
  const walker = doc.createTreeWalker(doc.body, 4 /* NodeFilter.SHOW_TEXT */);
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    const el = t.parentElement;
    if (!el || el.closest(CONTROL) || el.closest("script, style, noscript, template") || el.closest(NOT_ARTICLE)) continue;
    const n = countWords(t.textContent ?? "");
    if (n) own.set(el, (own.get(el) ?? 0) + n);
  }
  let best: Element | null = null;
  let most = 0;
  for (const [el, n] of own) if (n > most) [best, most] = [el, n];
  if (!best || most < MIN_WORDS || most <= proseWords) return null;
  const root = best;
  return { kind: "article", els: [root], skip: (el) => el !== root && el.matches(NOT_ARTICLE), placement: "right-gutter" };
}

// Text that is not in paragraphs: a <div> or <td> whose own text (its text nodes and inline children) is most of
// its text, as forum comments often are ("first paragraph as bare text, the rest in <p>"). Outside anything
// that is not article text, outside links, and not mostly link text.
const INLINE = new Set([
  "a", "abbr", "b", "bdi", "bdo", "cite", "code", "data", "dfn", "em", "font", "i", "kbd", "mark", "q", "s",
  "samp", "small", "span", "strong", "sub", "sup", "time", "u", "var", "label", "br", "wbr",
]);
const OWN_TEXT_WORDS = 12;

function ownTextBlocks(doc: Document): { el: Element; words: number }[] {
  const own = new Map<Element, number>();
  const walker = doc.createTreeWalker(doc.body, 4 /* NodeFilter.SHOW_TEXT */);
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    let el = t.parentElement;
    while (el && INLINE.has(el.localName)) el = el.parentElement;
    if (!el || el === doc.body || /^(?:script|style|noscript|template|textarea|pre|button)$/.test(el.localName)) continue;
    const n = countWords(t.textContent ?? "");
    if (n) own.set(el, (own.get(el) ?? 0) + n);
  }
  const out: { el: Element; words: number }[] = [];
  for (const [el, n] of own) {
    if (n < OWN_TEXT_WORDS || el.matches(PROSE) || el.closest(NOT_TEXT) || el.closest(CONTROL)) continue;
    const words = countWords(el.textContent ?? "");
    if (n < 0.4 * words || adSlot(el, null)) continue;
    let linked = 0;
    for (const a of el.querySelectorAll("a")) linked += countWords(a.textContent ?? "");
    if (linked > words / 2) continue;
    out.push({ el, words });
  }
  return out;
}

/** A teaser card: the whole block is one link laid over it, an <a> with no text or image of its own (the
 * Guardian's fronts, 2026-12-01). */
const card = (el: Element) =>
  [...el.querySelectorAll("a[href]")].some((a) => !a.textContent?.trim() && !a.querySelector("img, svg, picture"));

/** Prose blocks (comments included) and own-text blocks together, outermost only, in document order. */
function textBlocks(doc: Document): { el: Element; words: number }[] {
  const all = [...proseBlocks(doc, null, NOT_TEXT), ...ownTextBlocks(doc)].filter((b) => !card(b.el));
  const keep = new Set(outermost(all.map((b) => b.el)));
  return all
    .filter((b) => keep.has(b.el))
    .sort((a, b) => (a.el.compareDocumentPosition(b.el) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1));
}

// Passages: for a page with no article (a forum thread, a Q&A page, a docs page, a long-tail site whose text
// is not in an <article>), the text on the page in runs of nearby blocks, each scored on its own
// when it scrolls near. A passage ends at a heading, where the page's structure jumps (the next block is not a
// near relative), or once it reaches PASSAGE_WORDS. Runs shorter than MIN_WORDS join the passage before them
// when they sit beside it, else get no badge. Runs of short paragraphs (a homepage's story summaries) are
// left out, as teaserPage does for articles.

const PASSAGE_WORDS = 180;
const NEAR_LEVELS = 3; // a block within this many levels of the common ancestor with the one before

function depth(el: Element): number {
  let d = 0;
  for (let e = el.parentElement; e; e = e.parentElement) d++;
  return d;
}

function near(a: Element, b: Element): boolean {
  let lca: Element | null = a.parentElement;
  while (lca && !lca.contains(b)) lca = lca.parentElement;
  return !!lca && depth(b) - depth(lca) <= NEAR_LEVELS && depth(a) - depth(lca) <= NEAR_LEVELS;
}

export function passages(blocks: { el: Element; words: number }[]): UnitCandidate[] {
  const isHeading = (el: Element) => /^h[2-4]$/.test(el.localName);
  const runs: { el: Element; words: number }[][] = [];
  let cur: { el: Element; words: number }[] = [];
  let words = 0;
  const flush = () => {
    if (cur.length) runs.push(cur);
    cur = [];
    words = 0;
  };
  for (const b of blocks) {
    if (b.words < 4 && !isHeading(b.el)) continue; // "Home", "Reply", "Share": labels, not text
    const prev = cur.at(-1);
    if (prev && (!near(prev.el, b.el) || (isHeading(b.el) && words >= MIN_WORDS) || words >= PASSAGE_WORDS)) flush();
    cur.push(b);
    words += b.words;
  }
  flush();
  const out: { el: Element; words: number }[][] = [];
  for (const run of runs) {
    const n = run.reduce((k, b) => k + b.words, 0);
    const last = out.at(-1);
    if (n < MIN_WORDS && last && near(last.at(-1)!.el, run[0].el)) last.push(...run);
    else out.push(run);
  }
  return out
    .filter((run) => {
      const paras = run.filter((b) => !isHeading(b.el));
      const n = paras.reduce((k, b) => k + b.words, 0);
      if (n < MIN_WORDS || n / paras.length < 15) return false;
      // a run of headlines and their standfirsts (a section front's cards): short paragraphs between headings
      return n / paras.length >= 25 || run.length - paras.length <= 0.25 * run.length;
    })
    .map((run) => ({
      kind: "passage",
      els: run.map((b) => b.el),
      skip: (el: Element) => el.matches(NOT_TEXT),
      placement: "right-gutter",
    }));
}

export const article: Adapter = {
  name: "article",
  matches: () => true,
  find(doc) {
    if (!doc.body) return [];
    const blocks = proseBlocks(doc, null);
    const byEl = wordsByAncestor(blocks, doc.body);
    // Every article on the page with enough prose of its own (a blog index, or a news page that loads the
    // next story below), each read from the tightest element around its text.
    const roots = outermost([...doc.querySelectorAll(ARTICLE_ROOTS)].filter((el) => (byEl.get(el) ?? 0) >= MIN_WORDS));
    const units = roots.flatMap((r) => articleUnits(narrow(r, byEl)));
    if (units.length) return units;
    // No article: the page's text in passages, each scored as it scrolls near. A page with many authors (a
    // forum, a Q&A page) is then never read as one text.
    const runs = passages(textBlocks(doc));
    if (runs.length) return runs;
    const bare = bareText(doc, blocks.reduce((n, b) => n + b.words, 0));
    return bare ? [bare] : [];
  },
};

export const ADAPTERS = [linkedin, x, threads, facebook, reddit, github, hackernews, arxiv, notion, article];

/** The first adapter that recognizes the page (the generic reader always does). */
export function pickAdapter(doc: Document, hostname: string): Adapter {
  return ADAPTERS.find((a) => a.matches(doc, hostname)) ?? article;
}
