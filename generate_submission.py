#!/usr/bin/env python3
"""
Generate `submission.jsonl` across the 30 canonical test pairs (`challenge-brief.md` §7.2).

Automatically expands `dataset/` into `expanded/` if not present, loads all 30 pairs
from `expanded/test_pairs.json`, runs `bot.compose()`, and writes `submission.jsonl`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from bot import compose

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
EXPANDED_DIR = ROOT / "expanded"
OUT_FILE = ROOT / "submission.jsonl"


def ensure_expanded() -> None:
    if not (EXPANDED_DIR / "test_pairs.json").exists():
        subprocess.run(
            [sys.executable, str(DATASET_DIR / "generate_dataset.py"), "--seed-dir", str(DATASET_DIR), "--out", str(EXPANDED_DIR)],
            check=True,
        )


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ensure_expanded()
    pairs = load_json(EXPANDED_DIR / "test_pairs.json")["pairs"]

    categories = {
        f.stem: load_json(f)
        for f in (EXPANDED_DIR / "categories").glob("*.json")
    }

    lines: list[str] = []
    for pair in pairs:
        test_id = pair["test_id"]
        trigger = load_json(EXPANDED_DIR / "triggers" / f"{pair['trigger_id']}.json")
        merchant = load_json(EXPANDED_DIR / "merchants" / f"{pair['merchant_id']}.json")
        category = categories.get(merchant.get("category_slug", ""), {})
        customer = None
        if pair.get("customer_id"):
            c_path = EXPANDED_DIR / "customers" / f"{pair['customer_id']}.json"
            if c_path.exists():
                customer = load_json(c_path)

        res = compose(category=category, merchant=merchant, trigger=trigger, customer=customer)
        record = {
            "test_id": test_id,
            "body": res["body"],
            "cta": res["cta"],
            "send_as": res["send_as"],
            "suppression_key": res["suppression_key"],
            "rationale": res["rationale"],
        }
        lines.append(json.dumps(record, ensure_ascii=False))
        print(f"[{test_id}] ({res['send_as']}) {pair['trigger_id']} -> {len(res['body'])} chars")

    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {len(lines)} lines to {OUT_FILE}")


if __name__ == "__main__":
    main()
