"""Command line: fetch the originals, rebuild the shot table, and evaluate the model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from xglab import __version__, derive, model, source

TABLE = Path("data/shots.csv.gz")
PINNED = Path("data/shots.csv.sha256")
RAW = Path("data/raw")


def pinned_sha256(path: Path = PINNED) -> str:
    return path.read_text(encoding="utf-8").split()[0]


def parser() -> argparse.ArgumentParser:
    main_parser = argparse.ArgumentParser(
        prog="xglab",
        description="Train a distance-and-angle xG model on earlier matches and check its calibration on "
        "later ones, with Brier scores against a constant baseline. Data: the public Wyscout dataset "
        "(CC BY 4.0).",
    )
    main_parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = main_parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    evaluate = commands.add_parser("evaluate", help="fit on the earlier matches, evaluate on the later ones")
    evaluate.add_argument("--table", type=Path, default=TABLE)
    evaluate.add_argument(
        "--results", type=Path, default=Path("results"), help="folder for metrics and tables"
    )
    evaluate.add_argument("--plot", type=Path, default=Path("docs/calibration.png"))
    fetch = commands.add_parser("fetch", help="download the original files from figshare, checking SHA-256")
    fetch.add_argument("--raw", type=Path, default=RAW)
    rebuild = commands.add_parser("derive", help="rebuild the shot table from the original files")
    rebuild.add_argument("--raw", type=Path, default=RAW)
    rebuild.add_argument("--out", type=Path, default=TABLE)
    check = commands.add_parser("check-table", help="rebuild the table in memory and compare it with the pin")
    check.add_argument("--raw", type=Path, default=RAW)
    return main_parser


def _summary(result: model.Result, table: Path, shots: int) -> str:
    m = model.metrics(result)
    c = m["coefficients"]
    lines = [
        "Expected Goals Calibration Lab",
        f"Shot table: {table.as_posix()}, {shots:,} shots, content SHA-256 matches the pin",
        f"Split at {m['cutoff_utc'][:16]} UTC: {m['train']['shots']:,} league shots before it train the "
        f"model, {m['test']['shots']:,} after it test it",
        f"Model: logit(xG) = {m['intercept']:.4f} {c['distance_m']:+.4f} x distance [m] "
        f"{c['angle_rad']:+.4f} x angle [rad]",
        "",
        f"{'':28}{'shots':>8}{'goals':>8}{'sum of xG':>11}{'z':>7}{'Brier model':>13}{'Brier baseline':>16}"
        f"{'skill':>8}",
    ]
    for key, label in (
        ("train", "Training, before the cutoff"),
        ("test", "Test, from the cutoff on"),
        ("world_cup_2018", "World Cup 2018"),
    ):
        p = m[key]
        lines.append(
            f"{label:28}{p['shots']:>8,}{p['goals']:>8,}{p['expected_goals']:>11,.1f}"
            f"{p['goals_vs_xg_z']:>7.2f}{p['brier_model']:>13.5f}{p['brier_baseline']:>16.5f}"
            f"{p['brier_skill']:>8.3f}"
        )
    lines += [
        "",
        f"Baseline: the training goal rate {m['baseline_goal_rate']:.4f} for every shot. "
        "Skill = 1 - Brier model / Brier baseline.",
        "z: goals minus the sum of xG, in standard deviations of the model's own expectation.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "fetch":
        try:
            source.fetch(args.raw)
        except (OSError, source.SourceError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        return 0
    if args.command in ("derive", "check-table"):
        try:
            source.verify(args.raw)
        except source.SourceError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        text = derive.csv_text(derive.shot_rows(args.raw))
        digest = derive.content_sha256(text)
        rows = text.count("\n") - 1
        if args.command == "derive":
            derive.write_table(text, args.out)
            args.out.with_name("shots.csv.sha256").write_text(f"{digest}  shots.csv\n", encoding="utf-8")
            print(f"Wrote {args.out}: {rows:,} shots, content SHA-256 {digest}")
            return 0
        same = digest == pinned_sha256()
        print(f"Rebuilt {rows:,} shots from the original files: content SHA-256 {digest}")
        print(
            "Identical to the table in the repository." if same else f"DIFFERS from the pin {pinned_sha256()}"
        )
        return 0 if same else 1
    text = derive.read_text(args.table)
    if derive.content_sha256(text) != pinned_sha256():
        print(f"error: {args.table} does not match {PINNED}", file=sys.stderr)
        return 2
    shots = model.load(args.table)
    result = model.run(shots)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "metrics.json").write_text(
        json.dumps(model.metrics(result), indent=2) + "\n", encoding="utf-8"
    )
    for name, evaluation in (("test", result.test), ("world_cup_2018", result.world_cup)):
        evaluation.calibration.round(5).to_csv(args.results / f"calibration_{name}.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")  # files only, no window
    from xglab.plot import save

    save(result, args.plot)
    sys.stdout.write(_summary(result, args.table, len(shots)))
    metrics_file = (args.results / "metrics.json").as_posix()
    print(f"Wrote {metrics_file}, the calibration tables and {args.plot.as_posix()}")
    return 0
