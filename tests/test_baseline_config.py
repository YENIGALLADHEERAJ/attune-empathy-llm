from emo.baseline_clf import config_for, tag_for


def test_distilbert_keeps_its_original_settings_and_run_names():
    cfg = config_for("distilbert-base-uncased")
    assert (cfg["lr"], cfg["epochs"], cfg["batch_size"], cfg["max_len"]) == (5e-5, 4, 32, 64)
    assert tag_for("distilbert-base-uncased") == "clf"  # existing runs/clf_seed* stay valid


def test_roberta_uses_a_smaller_learning_rate_and_its_own_tag():
    cfg = config_for("roberta-base")
    assert cfg["lr"] == 2e-5
    assert cfg["checkpoint"] == "roberta-base"
    assert tag_for("roberta-base") == "roberta"
