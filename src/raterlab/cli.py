"""raterlab CLI: `raterlab run config.yaml` and `raterlab report <run_dir>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .datasets import load_attributes
from .llmgate import Gate
from .raters import Rater, run_grid


def cmd_run(config_path: str, only_attr: str | None = None,
            only_rater: str | None = None) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    gate = Gate(run_dir / "cache", run_dir / "traces.jsonl")
    attrs = load_attributes(cfg["data_dir"])
    if only_attr:
        attrs = [a for a in attrs if a.key == only_attr]
    raters = [
        Rater(m["backend"], m["model"], p)
        for m in cfg["models"]
        for p in cfg["personas"]
    ]
    if only_rater:
        raters = [r for r in raters if r.name == only_rater]
    print(f"{len(raters)} raters x {len(attrs)} attributes "
          f"({sum(len(a.items) for a in attrs)} items per rater)")
    records = run_grid(gate, raters, attrs,
                       batch_size=cfg.get("batch_size", 10),
                       concurrency=cfg.get("concurrency", 6))
    out = run_dir / "ratings.jsonl"
    existing = []
    if out.exists():
        seen_new = {(r["rater"], r["attr"], r["item"]) for r in records}
        existing = [
            json.loads(l) for l in out.read_text().splitlines() if l.strip()
        ]
        existing = [
            r for r in existing
            if (r["rater"], r["attr"], r["item"]) not in seen_new
        ]
    with out.open("w") as f:
        for r in existing + records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(records)} ratings -> {out}")
    print("cost meter:", json.dumps(gate.meter, indent=2))


def cmd_report(run_dir: str, data_dir: str = "data", n_boot: int = 1000) -> None:
    from .report import build_report

    build_report(Path(run_dir), Path(data_dir), n_boot=n_boot)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="raterlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run", help="run the rater grid from a config")
    pr.add_argument("config")
    pr.add_argument("--attr", help="only this attribute key, e.g. CES.ES")
    pr.add_argument("--rater", help="only this rater, e.g. gpt-5.5/neutral")
    pp = sub.add_parser("report", help="recompute stats + figures from a run dir")
    pp.add_argument("run_dir")
    pp.add_argument("--data-dir", default="data")
    pp.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args.config, args.attr, args.rater)
    elif args.cmd == "report":
        cmd_report(args.run_dir, args.data_dir, args.n_boot)


if __name__ == "__main__":
    sys.exit(main())
