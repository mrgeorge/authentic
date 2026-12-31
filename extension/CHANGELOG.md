# Extension changelog

> Written with Claude Code.

What changed in each version of the Authentic extension, newest first. One version covers every build: Chrome,
Firefox and Edge. The popup and the options page show the version. Changes that have landed but aren't in a version
yet go under "Pending next release"; `npm run release -- prepare` turns that section into the next version's entry
([RELEASING.md](RELEASING.md)). Each version's packages, and whether the stores have it, are on its GitHub release,
tagged `extension-v<version>`.

Entries before 0.3.18 come from the development history, which isn't public. Dates are when the version was
committed, not when a store published it. When releases started going through GitHub, the Chrome Web Store had 0.3.20
and Firefox Add-ons had 0.3.18; 0.3.19 never reached a store.

## Pending next release

## 0.3.24 (2026-12-31)

- **X.** A post opened on its own page while logged out now gets its badge, next to the author's name. It had none:
  X's page removed the extension's layer as it loaded. On any site that does this, floating badges and cards now
  come back.

## 0.3.23 (2026-12-19)

- **No more Safari zip.** Releases no longer include the experimental Safari build, which is no longer made. Safari
  takes extensions only inside a signed macOS app, which needs Apple's paid developer program. Chrome, Firefox and
  Edge are unchanged.
- **Highlights follow sentences.** Highlights now cover whole sentences: each sentence takes the class its words
  lean toward on average, and stretches under 8 words join their neighbor. Scattered highlights of a few words are
  gone, and texts written by a person show stray highlights less than half as often. The cost: a short AI passage
  that the model is unsure about is now more often left unmarked. Verdicts and scores are unchanged.

## 0.3.22 (2026-12-17)

- **Safari: long texts no longer crash it.** The experimental Safari build lost its GPU on texts of about 385 tokens
  and more while another program was using the GPU. It now waits for each step of the model to finish before
  sending the next, so Safari's 3-second limit on queued GPU work isn't reached. Scores are unchanged.
- **Less memory on the first load.** Downloading the weights reuses its buffers instead of making new ones for
  every file. In Safari, the first load peaked at about 1.6 GB of memory instead of up to 4.4 GB, and no longer
  leaves up to 1.3 GB behind.
- **Lighter, quicker model load.** The weights now stream onto the GPU a piece at a time. In Safari, a load from the
  cache peaked at about 1.8 GB of memory instead of 6.4–6.8 GB, and took about 7.5 s instead of 11 s. Scores are
  unchanged.
- **No badges on calendar events.** Google Calendar and similar web apps no longer get badges beside their event
  chips. The text of a clickable control (a button, link, menu item or tab, however the page builds it) is a
  label, not something to score.
- **Choose which badges show.** A new "Show badges for" list in the options page lets you untick any verdict, for
  instance "Reads as human", "Unclear" and "Too short to tell" to see only the AI ones. Those texts are still
  scored and counted in Activity; they just get no badge and no highlights. All verdicts show by default.
- **Advanced settings.** The options page has an Advanced section with "Show badges for" and "Always show
  highlights". "Always show highlights" moved there from the popup.

Includes the test build 0.3.21, which wasn't released to the stores.

## 0.3.20 (2026-12-15)

- **GitHub.** Badges sit after the author's name everywhere on the current issue and pull request pages: on each
  comment, review and review-thread reply, as already on an issue's description, and on a pull request's
  description ("Created by name [badge] on date"). They used to float at the top right, under the "Member" or
  "Contributor" label.
- **GitHub.** A timeline row like "added a commit that references this issue" gets no badge. The commit's one-line
  title was read as a post and its "Too short to tell" badge overlapped the next row.
- **arXiv.** A listing of new papers is read paper by paper: each abstract is one unit, with its badge at the end
  of the paper's title. The title, authors, comments and subject lines aren't read, and the page heading no longer
  gets a badge. On an abstract page the badge follows the title. arXiv stays off until you switch it on.

## 0.3.19 (2026-12-15)

- **Hacker News.** A submission's text (Ask HN, Show HN) gets its badge after the title, and each comment's at the
  end of its header line. Link submissions get none. Hacker News stays off until you switch it on.
- The chip for a mixed verdict says "Reads as part AI", matching the card, instead of "Reads as AI".
- When a text reads as AI but no passage stands out, the card says so in place of a bar at 100% human.
- The popup and the options page show the version.
- **Edge.** A build for Microsoft Edge, and wording that fits any browser.
- **Firefox.** A build for Firefox that runs the model in the browser, as Chrome's does. It downloads the weights
  from Hugging Face on first use, checked against pinned checksums, since addons.mozilla.org takes packages of at
  most 200 MB.
- The model loads faster (it no longer waits on the GPU after every tensor), and its progress shows on the page and
  the toolbar button while it loads.
- Checking the weights cache frees each response it doesn't read. Safari kept them, about 1.1 GB.

## 0.3.16 to 0.3.18 (2026-12-06)

Two lines of work were numbered apart, so two different builds were called 0.3.16. 0.3.18 combines them:

- The in-browser model isn't retried where it can't run, and the popup gives one line saying why, with a hint for
  Linux. The weights' license is in `NOTICE`.
- **LinkedIn.** A post on its own page is labeled, and so are comments and replies, each on its own (0.3.17).

## 0.3.10 to 0.3.15 (2026-12-02)

- The product is called Authentic (0.3.15), and the store build "Authentic: Detect AI Text" (0.3.10).
- Passage highlights say they "carry more uncertainty than the document label" (0.3.14).
- Site logos in the popup and options page (0.3.13), with sites listed alphabetically (0.3.12).
- No "one site at a time" note in the popup (0.3.11).

## 0.3.0 to 0.3.9 (2026-12-02)

- More sites, passages labeled on other pages, highlights that can stay on, and an activity view (0.3.0).
- LinkedIn articles are labeled (0.3.1).
- "Reading…" on every pending badge, and pinned badges stay below a site's header bar (0.3.2).
- Long articles are read in sections, live blogs post by post, and each site has its own switch (0.3.3).
- "Other sites": all of them, or sites added one at a time (0.3.4).
- Highlights only over text that was read (0.3.5).
- "Too short to tell" on short live-blog posts (0.3.6).
- No "Unchecked runtime.lastError" when a page goes into the back/forward cache (0.3.7).
- Badges in the post's header on Facebook, X, Threads, Reddit and GitHub (0.3.8).
- A score scale with info tips in the card, and switches and site icons in the popup and options page (0.3.9).

## 0.2.0 and 0.2.1 (2026-12-01 and 2026-12-02)

- The main build runs v1-j (0.2.0), with its calibrated bands in the shareable build (0.2.1).

## 0.1.0 (2026-11-23)

- The first Chrome (Manifest V3) extension, labeling posts as you browse, with fixture pages and tests.
