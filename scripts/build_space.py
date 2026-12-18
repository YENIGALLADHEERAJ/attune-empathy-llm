"""Assemble the Hugging Face Space upload bundle in space_build/ (gitignored; never committed to GitHub)."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_FILES = ("Dockerfile", "requirements-space.txt", "NOTICE", "README.md")
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")  # never the pickled training_args.bin
MANAGED_DIRS = ("src", "web", "adapter")


def assemble(root: Path, adapter_dir: Path, out: Path) -> None:
    """Rebuild src/, web/ and adapter/ inside `out` and copy the Space files. Deletes only those three subfolders."""
    root, adapter_dir, out = root.resolve(), adapter_dir.resolve(), out.resolve()
    for source in (root, adapter_dir):
        if out == source or out in source.parents:
            raise ValueError(f"refusing to build into {out}: it would delete a source. Use a separate folder inside the project.")
    if not (out / "LICENSE-QWEN").is_file():
        raise FileNotFoundError(
            "LICENSE-QWEN is missing from the bundle folder. The Qwen licence requires shipping a copy; "
            "download it from the model page (https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)."
        )
    for sub in MANAGED_DIRS:
        shutil.rmtree(out / sub, ignore_errors=True)
    for name in SPACE_FILES:
        shutil.copy2(root / "space" / name, out / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(root / "src", out / "src", ignore=ignore)
    shutil.copytree(root / "web", out / "web", ignore=ignore)
    (out / "adapter").mkdir()
    for name in ADAPTER_FILES:
        shutil.copy2(adapter_dir / name, out / "adapter" / name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, default=ROOT / "runs" / "qlora_r16_seed0" / "adapter")
    p.add_argument("--out", type=Path, default=ROOT / "space_build")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assemble(ROOT, a.adapter, a.out)
    files = [f for f in a.out.rglob("*") if f.is_file()]
    print(f"bundle ready in {a.out}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
