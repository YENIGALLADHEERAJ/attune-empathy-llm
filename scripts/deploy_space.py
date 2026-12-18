"""Create the Hugging Face Space and upload space_build/. Dry run unless --confirm is given.

Needs you to be logged in already (run `hf auth login` in your own terminal); this script never asks for or stores a token.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def repo_id(user: str, name: str) -> str:
    return f"{user}/{name}"


def space_url(user: str, name: str) -> str:
    """Public address of a Space: <user>-<name>.hf.space, lowercase, underscores become hyphens."""
    return f"https://{user}-{name}.hf.space".lower().replace("_", "-")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="attune")
    p.add_argument("--bundle", type=Path, default=ROOT / "space_build")
    p.add_argument("--confirm", action="store_true", help="actually create the public Space and upload")
    a = p.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        print("Not logged in to Hugging Face. Run `hf auth login` in your own terminal, then run this again.", file=sys.stderr)
        return 2
    if not (a.bundle / "adapter" / "adapter_model.safetensors").is_file():
        print(f"No bundle in {a.bundle}. Run scripts/build_space.py first.", file=sys.stderr)
        return 2
    files = [f for f in a.bundle.rglob("*") if f.is_file()]
    print(f"Space: {repo_id(user, a.name)} (public) -> {space_url(user, a.name)}")
    print(f"Bundle: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")
    if not a.confirm:
        print("Dry run: nothing created. Add --confirm to publish.")
        return 0
    api.create_repo(repo_id(user, a.name), repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=str(a.bundle), repo_id=repo_id(user, a.name), repo_type="space",
        commit_message="Attune: live model (CPU)",
    )
    print(f"Uploaded. Build and start take several minutes: https://huggingface.co/spaces/{repo_id(user, a.name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
