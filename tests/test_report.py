from emo.report import build_rows


def test_missing_results_produce_no_rows():
    assert build_rows(None, None, None, None) == []


def test_rows_format_mean_std_and_zeroshot():
    rows = build_rows([0.4, 0.5], 0.22, [0.6, 0.6, 0.6], None)
    labels = [r[0] for r in rows]
    assert labels[0].startswith("Attune") and "0.600 ± 0.000 (3 seeds)" == rows[0][1]
    assert "0.450 ± 0.071 (2 seeds)" == rows[1][1]
    assert rows[2][1] == "0.220"


def test_single_run_shows_bootstrap_ci_and_says_so():
    rows = build_rows(None, None, [0.5], None, tuned_ci=(0.47, 0.53))
    assert rows == [["Attune emotion macro-F1 (GoEmotions test)", "0.500 (95% CI 0.470-0.530, 1 run, test-set bootstrap)"]]


def test_roberta_row_sits_after_distilbert_and_is_optional():
    rows = build_rows([0.4, 0.5], 0.22, [0.6], None, roberta_f1=[0.45, 0.47, 0.46])
    labels = [r[0] for r in rows]
    assert labels.index("RoBERTa-base baseline") == labels.index("DistilBERT baseline") + 1
    assert rows[labels.index("RoBERTa-base baseline")][1] == "0.460 ± 0.010 (3 seeds)"
    assert "RoBERTa-base baseline" not in [r[0] for r in build_rows([0.4], 0.22, [0.6], None)]


def test_nan_win_rate_is_skipped():
    assert build_rows(None, None, None, (float("nan"), float("nan"), float("nan"))) == []


def test_win_rate_row_reports_ci_and_ties():
    rows = build_rows(None, None, None, (0.6, 0.5, 0.7), ties=12)
    assert rows == [["Reply win rate vs untuned (LLM judge)", "60% (95% CI 50%-70%, 12 ties)"]]
