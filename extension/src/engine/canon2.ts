// canon-2, the text form v1 runs were trained on, and canon-3, what they read at inference (canon-2 after folding
// homoglyphs back to Latin): ports of `canonical2` and `canonical3` in src/authentic/data/canonical.py, which are
// the reference. test/engine.test.ts checks these against Python's output on synthetic fixtures; change both
// together.
//
// Python and JS disagree on what whitespace, \s, \w and \d mean, so they are spelled out here:
// - whitespace: Python's str.isspace() (also what its re module's \s matches), which unlike JS \s includes
//   U+001C..U+001F and U+0085 and excludes U+FEFF;
// - \w: Python's (letters, numbers, underscore; not combining marks);
// - \d: any Unicode decimal digit.

export const PY_WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const WS = `[${PY_WS}]`;
const NOT_WS = `[^${PY_WS}]`;
const W = "[\\p{L}\\p{N}_]";

/** Python's str.split(): split on runs of Python whitespace, dropping empty strings. */
export function pySplit(text: string): string[] {
  return text.split(SPLIT).filter((s) => s.length > 0);
}
const SPLIT = new RegExp(`${WS}+`, "u");

const join = (t: string) => pySplit(t).join(" ");

const INVISIBLE = /[​-‏⁠﻿­︎️]/gu;
const SINGLE_QUOTES = /[‘’‚‛′´]/gu;
const DOUBLE_QUOTES = /["“”„‟″«»]/gu;
const MARKUP = /[`*]|\[\p{Nd}{1,3}\]_?/gu;
const QUOTE_MARK = new RegExp(`(?<!${W})'+|'+(?!${W})`, "gu");
const SYMBOLS = /[•·▪●◦‣®©�|]/gu;
const HYPHEN = /[‐-–−]/gu;
const STOP_NO_SPACE = /([a-z0-9][.!?])([A-Z][a-z])/gu;
const BEFORE_PUNCT = / +([,.;:!?%)\]])/gu;
const AFTER_OPEN = /([(\[]) +/gu;
const REPEATED = new RegExp(`([.!?,])(?:${WS}*\\1)+`, "gu");
const DASH = new RegExp(
  `(?<!${NOT_WS})(?:[-*+\\u2010-\\u2013\\u2212]+|#{1,6})(?!${NOT_WS})|[\\u2014\\u2015]+|--+`,
  "gu",
);
const NUMBERING = new RegExp(`(?<!${NOT_WS})\\p{Nd}{1,2}[.)](?=${WS})`, "gu");
const CLITIC = new RegExp(`${" "}(n't|'(?:s|t|re|ve|ll|d|m))(?!${W})`, "giu");
const SYMBOL_CHAR = /[\p{So}\p{Sk}]/u;

/** Python's str.rstrip(chars) / lstrip(chars). */
function rstrip(t: string, chars: string): string {
  let e = t.length;
  while (e > 0 && chars.includes(t[e - 1])) e--;
  return t.slice(0, e);
}
function lstrip(t: string, chars: string): string {
  let s = 0;
  while (s < t.length && chars.includes(t[s])) s++;
  return t.slice(s);
}

export function canonical2(text: string): string {
  let t = join(text).replace(INVISIBLE, "");
  t = join(t.normalize("NFKC").replace(SINGLE_QUOTES, "'"));
  t = t.replace(DASH, " ").replace(NUMBERING, " ");
  t = join(t).replace(CLITIC, "$1");
  t = t.replace(MARKUP, "").replace(DOUBLE_QUOTES, "").replace(QUOTE_MARK, "");
  let out = "";
  for (const c of t) out += SYMBOL_CHAR.test(c) ? " " : c; // per code point, like Python's iteration
  t = out.replace(SYMBOLS, " ").replace(HYPHEN, "-");
  t = join(t).replace(STOP_NO_SPACE, "$1 $2");
  t = t.replace(REPEATED, "$1");
  t = t.replace(BEFORE_PUNCT, "$1").replace(AFTER_OPEN, "$1");
  return join(lstrip(rstrip(t.toLowerCase(), " .!?,;:"), " .!?,;:"));
}

// ------------------------------------------------------------------------------------------------- canon-3

// Greek and Cyrillic letters that render like Latin ones: the homoglyph attack (RAID) swaps them into words.
const LOOKALIKE = new Map<string, string>(
  [
    ["аеіјорсухѕԁһԛԝӏ", "aeijopcyxsdhqwl"],
    ["АВЕКМНОРСТХУІЈЅԚԜ", "ABEKMHOPCTXYIJSQW"],
    ["ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX"],
    ["οιναρκυ", "oivapku"],
  ].flatMap(([from, to]) => [...from].map((c, i) => [c, to[i]] as [string, string])),
);
const WORD = new RegExp(`${W}+`, "gu");
const LATIN = /[A-Za-z]/;
const GREEK_CYRILLIC = /[\u0370-\u03ff\u0400-\u04ff\u0500-\u052f]/u;
export const MIN_MIXED_WORDS = 2;
export const MIN_MIXED_SHARE = 0.1;

/** `fold_lookalikes`: in a text that shows the homoglyph attack (at least MIN_MIXED_WORDS words, and
 * MIN_MIXED_SHARE of all words, mix Latin letters with look-alikes), each word made only of Latin letters and
 * look-alikes goes back to Latin. Genuine Greek or Cyrillic words, and any other text, are left as they are. */
export function foldLookalikes(text: string): string {
  const words = text.match(WORD) ?? [];
  let mixed = 0;
  for (const w of words) if (LATIN.test(w) && [...w].some((c) => LOOKALIKE.has(c))) mixed++;
  if (mixed < MIN_MIXED_WORDS || mixed < MIN_MIXED_SHARE * words.length) return text;
  return text.replace(WORD, (w) => {
    let folded = "";
    for (const c of w) folded += LOOKALIKE.get(c) ?? c;
    return GREEK_CYRILLIC.test(folded) ? w : folded;
  });
}

/** canon-2 after `foldLookalikes`. On text without the attack it equals canon-2 exactly. */
export function canonical3(text: string): string {
  return canonical2(foldLookalikes(text));
}
