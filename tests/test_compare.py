import numpy as np

from authentic.eval.compare import paired_diff, source


def test_source_groups_a_human_text_with_its_ai_versions():
    ids = ["work:human:enron:9724", "work:gpt-5.5:enron:9724"]
    assert len({source("work_docs", i) for i in ids}) == 1
    li = ["linkedin:human:linkedin:13367", "linkedin:gpt-5.5:linkedin:13367"]
    assert len({source("linkedin", i) for i in li}) == 1


def test_paired_diff_brackets_the_true_difference():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 300)
    noise = rng.normal(size=600)
    same = paired_diff(y, noise + y, noise + y, range(600), 200)
    assert same == (0.0, 0.0)
    lo, _ = paired_diff(y, noise + 5 * y, noise + y, range(600), 200)
    assert lo > 0.5
