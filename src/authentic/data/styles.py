"""Edit types and writing styles for the AI side of the training pool.

The structure follows Greyscope's data pipeline (github.com/yaoandy107/greyscope, `greyscope/pipeline/`, MIT):
edit types ordered from light to heavy, several phrasings per type with phrasings kept apart across train,
validation and test, and a share of generations told to avoid AI-writing habits. The prompt text here is our
own, written for work documents.

- Each training-pool `polish` document gets one edit type and one phrasing, chosen by hashing its id, from
  the phrasings for its split. The test pool keeps its original polish prompts (`workdocs.POLISH_GOALS`), so the
  test phrasings below stay unused until an edit-type test slice is built.
- Each training-pool document also gets a style: plain (most), "humanizer" (avoid AI-writing patterns), or a
  persona. The styled share gives hard positives that read less like default model output.
"""

from __future__ import annotations

import hashlib

# Light to heavy. A copyedit barely changes the text, so its label is the trainer's decision (see gates.change).
EDIT_TYPES = (
    "copyedit",
    "polish",
    "tone",
    "simplify",
    "condense",
    "expand",
    "paraphrase",
    "restructure",
    "rewrite",
    "improve",
)

# Per type: four training phrasings, then one validation and one test phrasing.
_PHRASINGS = {
    "copyedit": (
        "Fix the spelling, grammar and punctuation. Don't change anything else.",
        "Proofread this and correct any typos or grammar mistakes, keeping my wording.",
        "Can you fix any errors in this? Just mistakes, please, not style.",
        "Correct mechanical errors only (spelling, punctuation, capitalization).",
        "Check this for typos and grammar slips and fix them, leaving the rest as is.",
        "Clean up any spelling or grammar errors without rewording anything.",
    ),
    "polish": (
        "Lightly edit this so it flows better. Keep it as close to my version as you can.",
        "Smooth out the awkward sentences but keep my voice.",
        "Give this a light polish: small fixes for clarity and flow, nothing drastic.",
        "Tidy this up a bit so it reads more smoothly.",
        "Make small improvements to readability without rewriting whole sentences.",
        "Do a light edit for clarity and flow, changing as little as possible.",
    ),
    "tone": (
        "Make this sound more professional without changing the content.",
        "Rewrite this in a warmer, friendlier tone. Same facts.",
        "Make this more confident and polished. It's going to senior leadership.",
        "Adjust the tone so it sounds more formal and businesslike.",
        "Make this sound more upbeat and engaging, keeping what it says.",
        "Change the tone to be more polished and professional, keeping the facts the same.",
    ),
    "simplify": (
        "Rewrite this in plain language that anyone can follow.",
        "Simplify this. Shorter sentences, fewer jargon words, same meaning.",
        "Make this easier to read for a non-expert audience.",
        "Cut the jargon and make this clearer for a general reader.",
        "Rewrite this so it's simple and direct, without losing any key points.",
        "Make this easier to understand for someone outside the field.",
    ),
    "condense": (
        "Tighten this up. Cut the wordiness but keep every point.",
        "Make this more concise, about a third shorter.",
        "Trim the filler and redundancy from this.",
        "Shorten this without dropping anything important.",
        "Edit this down so it's punchier and more to the point.",
        "Cut this down: remove repetition and padding, keep the substance.",
    ),
    "expand": (
        "Expand this with more detail and explanation, keeping what's already there.",
        "Flesh this out. It feels thin. Add supporting detail where it helps.",
        "Make this more thorough and add context where a reader might need it.",
        "Develop these points further and make the whole thing more complete.",
        "Add more depth and specifics to this while keeping its structure.",
        "Elaborate on this so it's more detailed and complete.",
    ),
    "paraphrase": (
        "Rewrite this in your own words, same meaning and about the same length.",
        "Reword this completely while keeping the content the same.",
        "Paraphrase this so none of the original sentences survive, but the meaning does.",
        "Say the same thing in different words.",
        "Restate this in fresh wording, keeping the length and meaning.",
        "Rephrase all of this while keeping every point intact.",
    ),
    "restructure": (
        "Reorganize this so it flows more logically. You can merge, split or reorder sentences and paragraphs.",
        "Restructure this with a clearer order: lead with the main point.",
        "Rework the structure of this so it's easier to follow.",
        "Reorder and regroup this into a more logical structure.",
        "Improve the organization of this; move things around as needed.",
        "Rearrange this into a clearer, better-ordered piece.",
    ),
    "rewrite": (
        "Rewrite this from scratch in a stronger style. Keep the topic and the key information.",
        "Completely rewrite this so it's more compelling. Same facts.",
        "Redo this in a different voice and style, keeping the key information.",
        "Take this and write a much better version of it.",
        "Rewrite this thoroughly, keeping only the facts and the purpose.",
        "Give me a full rewrite of this that keeps the key points.",
    ),
    "improve": (
        "Can you make this better?",
        "Improve this however you think it needs.",
        "Make this stronger. Do whatever it takes.",
        "Edit this so it's as good as it can be.",
        "Help me improve this.",
        "What would make this better? Just give me the improved version.",
    ),
}

SPLIT_SLOTS = {"train": (0, 1, 2, 3), "val": (4,), "test": (5,)}
EDIT_PROMPTS = [
    {
        "id": f"{t}-{i + 1}",
        "type": t,
        "split": next(s for s, slots in SPLIT_SLOTS.items() if i in slots),
        "text": p,
    }
    for t in EDIT_TYPES
    for i, p in enumerate(_PHRASINGS[t])
]

# Two framings, so the instruction's position isn't a constant.
_FRAMINGS = (
    "{instruction} Output only the revised text.\n\nHere's my {kind}:\n\n{text}",
    "Here's a {kind} I wrote.\n\n{text}\n\n{instruction} Reply with only the revised version.",
)

HUMANIZER = """Write the way a person writes at work, not the way an AI model writes. Avoid these habits:
- inflated significance ("pivotal", "a testament to", "plays a crucial role", "in today's fast-paced world")
- stock vocabulary ("delve", "leverage", "seamless", "robust", "elevate", "unlock", "navigate the landscape")
- sentences built as "It's not just X, it's Y" and lists of exactly three
- em dashes; use commas, periods or parentheses
- an opening that restates the task, and a closing summary or call to reflect
- vague attributions ("experts say", "many believe") and hedging on every claim
- bolded lead-ins on every bullet, and headings for short texts
- even rhythm: vary sentence length, and allow a short fragment now and then
Prefer specifics (names, numbers, dates) to generalities, and say plainly what you mean."""

STYLES = (
    ("plain", 12, ""),
    ("humanizer", 5, HUMANIZER),
    (
        "persona_busy",
        2,
        (
            "Write it the way a busy professional dashes something off between meetings: direct, plain, "
            "no preamble and no wrap-up."
        ),
    ),
    (
        "persona_casual",
        1,
        "Write it like a real person would, in first person and a bit informal, not like a polished template.",
    ),
)


def _hash(*parts: str) -> int:
    return int(hashlib.sha1("|".join(parts).encode()).hexdigest()[:12], 16)


def pick_style(doc_id: str) -> tuple[str, str]:
    """(style name, instruction to prepend; empty for plain), stable per document."""
    total = sum(w for _, w, _ in STYLES)
    r = _hash("style", doc_id) % total
    for name, w, text in STYLES:
        if r < w:
            return name, text
        r -= w
    raise AssertionError


def pick_edit(doc_id: str, split: str) -> dict:
    """One edit type (uniform) and one of its phrasings for `split`, stable per document."""
    t = EDIT_TYPES[_hash("edit", doc_id) % len(EDIT_TYPES)]
    options = [p for p in EDIT_PROMPTS if p["type"] == t and p["split"] == split]
    return options[_hash("phrasing", doc_id) % len(options)]


def edit_prompt(edit: dict, kind: str, text: str, doc_id: str) -> str:
    framing = _FRAMINGS[_hash("framing", doc_id) % len(_FRAMINGS)]
    return framing.format(instruction=edit["text"], kind=kind, text=text)


def with_style(prompt: str, style_text: str) -> str:
    return f"{style_text}\n\n{prompt}" if style_text else prompt
