import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_space import assemble  # noqa: E402


def make_repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "emo").mkdir(parents=True)
    (root / "src" / "emo" / "server.py").write_text("x", encoding="utf-8")
    (root / "src" / "emo" / "__pycache__").mkdir()
    (root / "src" / "emo" / "__pycache__" / "junk.pyc").write_text("x", encoding="utf-8")
    (root / "web").mkdir()
    (root / "web" / "index.html").write_text("<html>", encoding="utf-8")
    (root / "space").mkdir()
    for name in ("Dockerfile", "requirements-space.txt", "NOTICE", "README.md"):
        (root / "space" / name).write_text(name, encoding="utf-8")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "training_args.bin").write_bytes(b"pickle")  # must never be uploaded
    return root, adapter


def test_assemble_builds_expected_bundle(tmp_path):
    root, adapter = make_repo(tmp_path)
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "LICENSE-QWEN").write_text("licence", encoding="utf-8")
    assemble(root, adapter, out)
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert {"Dockerfile", "NOTICE", "README.md", "LICENSE-QWEN", "requirements-space.txt", "web/index.html",
            "src/emo/server.py", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"} <= names
    assert not any("__pycache__" in n or n.endswith(".bin") for n in names)


def test_assemble_requires_the_licence_copy(tmp_path):
    root, adapter = make_repo(tmp_path)
    out = tmp_path / "bundle"
    out.mkdir()
    with pytest.raises(FileNotFoundError, match="LICENSE-QWEN"):
        assemble(root, adapter, out)


def test_assemble_is_idempotent_and_refuses_unsafe_output_dir(tmp_path):
    root, adapter = make_repo(tmp_path)
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "LICENSE-QWEN").write_text("licence", encoding="utf-8")
    assemble(root, adapter, out)
    assemble(root, adapter, out)  # second run must not fail or duplicate
    with pytest.raises(ValueError, match="inside"):
        assemble(root, adapter, tmp_path)  # would wipe a folder that is not a bundle dir under the repo/tmp rules
