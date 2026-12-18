import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deploy_space import repo_id, space_url  # noqa: E402


def test_space_url_lowercases_and_joins_with_hyphen():
    assert space_url("YENIGALLADHEERAJ", "attune") == "https://yenigalladheeraj-attune.hf.space"


def test_space_url_replaces_underscores():
    assert space_url("some_user", "my_space") == "https://some-user-my-space.hf.space"


def test_repo_id_keeps_case():
    assert repo_id("YENIGALLADHEERAJ", "attune") == "YENIGALLADHEERAJ/attune"
