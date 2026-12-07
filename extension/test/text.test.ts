import { beforeEach, describe, expect, it } from "vitest";
import { extract, stillValid, toRange, toRanges } from "../src/content/text";

const squash = (s: string) => s.replace(/\s+/g, "");

function mount(html: string): HTMLElement {
  document.body.innerHTML = `<div id="root">${html}</div>`;
  return document.getElementById("root")!;
}

/** Every [start, end) word span of `text`. */
function wordSpans(text: string): [number, number][] {
  return [...text.matchAll(/\S+/g)].map((m) => [m.index!, m.index! + m[0].length]);
}

describe("extract", () => {
  beforeEach(() => (document.body.innerHTML = ""));

  it("collapses whitespace, breaks blocks and <br>, skips hidden and non-text elements", () => {
    const root = mount(`
      <p>  Hello   <b>bold</b>
         world. </p>
      <p>Line one<br>line two</p>
      <script>var secret = 1;</script><style>p{}</style>
      <span hidden>hidden words</span><span aria-hidden="true">icon</span>
      <button>Like</button>
      <ul><li>first item</li><li>second</li></ul>`);
    expect(extract([root]).text).toBe("Hello bold world.\nLine one\nline two\nfirst item\nsecond");
  });

  it("joins several roots with line breaks and honours a skip predicate", () => {
    document.body.innerHTML = `<div id="a">Alpha <i class="x">skip me</i> beta</div><div id="b">Gamma</div>`;
    const ex = extract([document.getElementById("a")!, document.getElementById("b")!], (el) => el.matches(".x"));
    expect(ex.text).toBe("Alpha beta\nGamma");
  });

  it("keeps <pre> line breaks", () => {
    const root = mount(`<pre>a  b\nc</pre>`);
    expect(extract([root]).text).toBe("a  b\nc");
  });
});

describe("offsets to ranges", () => {
  it("maps every word back to exactly that word in the page", () => {
    const root = mount(`
      <p>The <a href="#">quick</a>   brown <em>fo</em>x jumps.</p>
      <div>Over the<br><span>lazy   dog</span>, twice&nbsp;again.</div>`);
    const ex = extract([root]);
    for (const [a, b] of wordSpans(ex.text)) {
      const r = toRange(ex, a, b)!;
      expect(r.toString()).toBe(ex.text.slice(a, b));
    }
  });

  it("maps multi-word spans across nodes and blocks", () => {
    const root = mount(`<p>First <b>para</b>graph ends.</p>\n   <p>Second   one starts here.</p>`);
    const ex = extract([root]);
    const start = ex.text.indexOf("paragraph"), end = ex.text.indexOf("starts") + "starts".length;
    const r = toRange(ex, start, end)!;
    expect(squash(r.toString())).toBe(squash(ex.text.slice(start, end)));
    expect(r.startContainer.textContent).toBe("para");
    expect(r.endContainer.textContent).toBe("Second   one starts here.");
  });

  it("snaps spans that start or end on separators to the nearest page text", () => {
    const root = mount(`<p>One two</p><p>three</p>`);
    const ex = extract([root]);
    expect(ex.text).toBe("One two\nthree");
    expect(squash(toRange(ex, 3, 9)!.toString())).toBe("twot");
    expect(toRange(ex, 7, 8)).toBeNull(); // just the "\n"
    expect(toRange(ex, 5, 5)).toBeNull();
  });

  it("highlight ranges: one per block a span runs through, never over what lies between unread", () => {
    const root = mount(`<p>Byline <a href="#">here</a></p><h2>A heading</h2>
      <figure><img alt=""><figcaption>A caption never read</figcaption></figure>
      <p>Body <a href="#">with a link</a> and <em>more</em> text.</p>`);
    const ex = extract([root], (el) => el.localName === "figure");
    expect(ex.text).not.toContain("caption");
    const rs = toRanges(ex, ex.text.indexOf("here"), ex.text.indexOf("more") + 4);
    expect(rs.map((r) => r.toString())).toEqual(["here", "A heading", "Body with a link and more"]);
    expect(rs.some((r) => r.intersectsNode(root.querySelector("figure")!))).toBe(false);
    expect(toRanges(ex, 5, 5)).toEqual([]);
  });

  it("random documents: every word-aligned span maps to the same characters", () => {
    let seed = 7;
    const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
    const words = ["alpha", "beta,", "gamma.", "delta", "x", "épsilon", "zeta—eta", "“theta”", "iota!"];
    for (let doc = 0; doc < 40; doc++) {
      let html = "";
      for (let i = 0; i < 25; i++) {
        const w = words[Math.floor(rnd() * words.length)];
        const r = rnd();
        html += r < 0.15 ? `<p>${w}</p>` : r < 0.3 ? `<b>${w}</b>` : r < 0.4 ? `<br>${w}` : r < 0.5 ? `\n   ${w}` : ` ${w}`;
      }
      const ex = extract([mount(html)]);
      const spans = wordSpans(ex.text);
      for (let k = 0; k < 20; k++) {
        const i = Math.floor(rnd() * spans.length);
        const j = Math.min(spans.length - 1, i + Math.floor(rnd() * 5));
        const [a, b] = [spans[i][0], spans[j][1]];
        expect(squash(toRange(ex, a, b)!.toString())).toBe(squash(ex.text.slice(a, b)));
      }
    }
  });

  it("knows when the page changed under stored offsets", () => {
    const root = mount(`<p>Some text here</p>`);
    const ex = extract([root]);
    expect(stillValid(ex)).toBe(true);
    root.querySelector("p")!.firstChild!.textContent = "Other text";
    expect(stillValid(ex)).toBe(false);
  });
});
