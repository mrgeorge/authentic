from types import SimpleNamespace

import numpy as np

from authentic.data.mirrors import strip_markdown
from authentic.data.workdocs import PLACEHOLDER, _parse_json, build_prompt, is_doc_prose
from authentic.detectors.classifiers import editlens_clean

BRIEF = {
    "audience": "Potential clients.",
    "topic": "Introduce Acme Plumbing.",
    "key_points": ["24/7 service", "Licensed since 1998"],
    "tone": "friendly",
    "notes": "24/7\nlicensed 1998",
}


def test_parse_json_normalizes_lists():
    raw = 'Sure: {"audience": "a", "topic": "t", "key_points": "- x\\n- y", "tone": "z", "notes": ["n1", "n2"]}'
    d = _parse_json(raw)
    assert d["key_points"] == ["x", "y"]
    assert d["notes"] == "n1\nn2"
    assert _parse_json('{"audience": "a"}') is None
    assert _parse_json("no json") is None


def test_build_prompt_workflows():
    h = SimpleNamespace(kind="company announcement", n_words=287, text="Original text.")
    rng = np.random.default_rng(0)
    p = build_prompt("brief", h, BRIEF, rng)
    assert "clients.." not in p  # trailing period stripped from the audience
    assert "around 300 words" in p.lower() and "- Licensed since 1998" in p
    assert "licensed 1998" in build_prompt("notes", h, BRIEF, rng)
    assert build_prompt("polish", h, BRIEF, rng).endswith("Original text.")


def test_placeholder_regex():
    assert PLACEHOLDER.search("At [Company Name], we")
    assert PLACEHOLDER.search("served [number] people")
    assert not PLACEHOLDER.search("as cited [1] and quoted [sic]")


def test_strip_markdown_blockquote():
    assert strip_markdown('> "Great food."\n> — Tribune') == '"Great food."\n— Tribune'


def test_is_doc_prose_allows_bullets():
    doc = "Our objectives are:\n- Build capability across the public service\n- Advise government on policy design\n"
    assert is_doc_prose(doc)
    assert not is_doc_prose("Home\nAbout\nContact\nShop")


def test_editlens_clean_drops_chat_preamble():
    assert (
        editlens_clean("Sure! Here is your post:\n\nWe shipped it.") == "we shipped it."
    )
    assert (
        editlens_clean("Here at Acme we build things.")
        == "here at acme we build things."
    )


def test_clean_post_removes_scrape_artifacts():
    from authentic.data.workdocs import clean_post

    raw = "Great chat with  Tiffani Bova   on her podcast .  #AI   #future \n \n \n …see more"
    assert clean_post(raw) == "Great chat with Tiffani Bova on her podcast. #AI #future"


def test_linkedin_author_split(tmp_path, monkeypatch):
    import pandas as pd

    from authentic.data import workdocs

    rows = []
    for a in range(8):
        for i in range(20):
            words = " ".join(f"w{a}x{i}y{j}" for j in range(80 if i < 15 else 55))
            rows.append(
                {
                    "name": f"author {a}",
                    "content": words,
                    "time_spent": "1 year ago",
                    "media_type": "post",
                }
            )
    csv = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    monkeypatch.setattr(workdocs, "LINKEDIN_CSV", csv)
    monkeypatch.setattr(workdocs, "LINKEDIN_TEST_AUTHORS", 3)
    monkeypatch.setattr(workdocs, "LINKEDIN_PER_TEST_AUTHOR", 5)
    monkeypatch.setattr(workdocs, "LINKEDIN_PER_TRAIN_AUTHOR", 7)
    workdocs.linkedin_posts.cache_clear()
    try:
        posts = workdocs.linkedin_posts()
        by_author = posts.groupby("name").split.nunique()
        assert (by_author == 1).all()  # an author is on one side only
        test_authors = set(posts.name[posts.split == "test"])
        assert len(test_authors) == 3

        first = workdocs.select_linkedin()
        assert len(first) == 15  # 5 per test author
        assert set(first.doc_id) <= workdocs.linkedin_test_ids()
        assert (first.n_words >= 75).all()
        # Existing rows count toward the quota: nothing more to add.
        assert workdocs.select_linkedin(existing=set(first.doc_id)).empty
        # A partial pool is topped up to the quota.
        topped = workdocs.select_linkedin(existing=set(first.doc_id[:4]))
        assert len(topped) == 11

        train = workdocs.select_linkedin_train()
        assert not set(train.doc_id) & workdocs.linkedin_test_ids()
        assert len(train) == 5 * 7  # five training authors, capped at 7 each
        assert set(train.split) <= {"train", "val"}
        assert train.groupby("group").split.nunique().max() == 1
    finally:
        workdocs.linkedin_posts.cache_clear()
