"""Build data/processed/{train,val,test}.jsonl and manifest.json (fixed seed, recorded counts)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from emo.data import (  # noqa: E402
    ED_DATASET,
    GO_DATASET,
    SEED,
    ed_example,
    go_example,
    load_empathetic,
    load_goemotions,
    subsample,
)

ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def code_version() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def build(out: Path, seed: int, n_go: int, n_ed: int, n_go_eval: int, n_go_test: int, dry_run: bool) -> dict:
    go, ed = load_goemotions(), load_empathetic()
    sizes = {"train": (n_go, n_ed), "validation": (n_go_eval, n_go_eval), "test": (n_go_test, None)}
    files = {"train": "train.jsonl", "validation": "val.jsonl", "test": "test.jsonl"}
    manifest: dict = {
        "seed": seed,
        "go_dataset": GO_DATASET,
        "ed_dataset": ED_DATASET,
        "code_version": code_version(),
        "splits": {},
    }
    for split, (n_g, n_e) in sizes.items():
        go_rows = [go_example(r) for r in subsample(go[split], n_g, seed)]
        ed_all = [e for e in (ed_example(r) for r in ed[split]) if e is not None]
        ed_rows = subsample(ed_all, n_e, seed) if n_e is not None else ed_all
        rows = go_rows + ed_rows
        manifest["splits"][split] = {
            "goemotions": len(go_rows),
            "empathetic": len(ed_rows),
            "empathetic_unmapped_skipped": len(ed[split]) - len(ed_all),
        }
        if not dry_run:
            write_jsonl(out / files[split], rows)
    if not dry_run:
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-go", type=int, default=8000, help="GoEmotions train examples")
    p.add_argument("--n-ed", type=int, default=12000, help="EmpatheticDialogues train examples")
    p.add_argument("--n-eval", type=int, default=1000, help="per-source validation examples")
    p.add_argument("--n-go-test", type=int, default=2000, help="GoEmotions test cap")
    p.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    a = p.parse_args()
    manifest = build(a.out, a.seed, a.n_go, a.n_ed, a.n_eval, a.n_go_test, a.dry_run)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
