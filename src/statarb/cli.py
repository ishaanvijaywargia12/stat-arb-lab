"""Command line: ``statarb {download,data,run,null,power,report,all}``."""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

from statarb.data import KAGGLE_URL, load_panel, save_panel

RAW = Path("data/raw/kaggle_n100_15m")
PROCESSED = Path("data/processed")
RESULTS = Path("results")


def cmd_download(_: argparse.Namespace) -> None:
    """Fetch the public CC0 dataset zip (no Kaggle token is used or needed)."""
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "dataset.zip"
    print(f"downloading {KAGGLE_URL}")
    urllib.request.urlretrieve(KAGGLE_URL, zpath)  # noqa: S310 - fixed https URL
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if "/" in name or name.startswith("."):
                raise ValueError(f"unexpected path in archive: {name}")
        z.extractall(RAW)
    zpath.unlink()
    print(f"extracted to {RAW}")


def cmd_data(_: argparse.Namespace) -> None:
    stats = save_panel(RAW, PROCESSED)
    (RESULTS).mkdir(exist_ok=True)
    (RESULTS / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print({k: stats[k] for k in ("n_symbols", "n_days", "start", "end")})


def cmd_run(a: argparse.Namespace) -> None:
    from statarb.experiments import run_period

    px, idx = load_panel(PROCESSED)
    res = run_period(px, idx, a.period, RESULTS / a.period)
    s = res["strategies"]
    print(
        f"{a.period}: naive Sharpe {s['naive']['sharpe']:.2f} "
        f"[{s['naive']['sharpe_ci_lo']:.2f}, {s['naive']['sharpe_ci_hi']:.2f}], "
        f"BH Sharpe {s['bh']['sharpe']:.2f}, DSR {res['grid']['dsr']:.3f}, "
        f"PBO {res['grid']['pbo']:.2f}"
    )


def cmd_null(a: argparse.Namespace) -> None:
    from statarb.experiments import PERIODS, permutation_study

    px, _ = load_panel(PROCESSED)
    df = permutation_study(px, PERIODS[a.period], n_perm=a.n_perm)
    (RESULTS / a.period).mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / a.period / "permutation_null.csv", index=False)
    print(df.to_string())


def cmd_power(_: argparse.Namespace) -> None:
    from statarb.experiments import power_curve

    df = power_curve()
    df.to_csv(RESULTS / "power_curve.csv", index=False)
    print(df.pivot(index="half_life", columns="T", values="power").to_string())


def cmd_report(_: argparse.Namespace) -> None:
    from statarb.report import build_report

    build_report(RESULTS)
    print(f"wrote {RESULTS / 'REPORT.md'}")


def cmd_all(a: argparse.Namespace) -> None:
    cmd_data(a)
    cmd_power(a)
    for p in ("dev", "holdout"):
        a.period = p
        cmd_null(a)
        cmd_run(a)
    cmd_report(a)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="statarb", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download the CC0 Kaggle dataset").set_defaults(f=cmd_download)
    sub.add_parser("data", help="build the daily panel").set_defaults(f=cmd_data)
    r = sub.add_parser("run", help="all pre-registered analyses for a period")
    r.add_argument("--period", choices=["dev", "holdout"], required=True)
    r.set_defaults(f=cmd_run)
    n = sub.add_parser("null", help="permutation null for pair discovery")
    n.add_argument("--period", choices=["dev", "holdout"], required=True)
    n.add_argument("--n-perm", type=int, default=100)
    n.set_defaults(f=cmd_null)
    sub.add_parser("power", help="Engle-Granger power curve").set_defaults(f=cmd_power)
    sub.add_parser("report", help="figures + REPORT.md").set_defaults(f=cmd_report)
    al = sub.add_parser("all", help="data -> power -> dev -> holdout -> report")
    al.add_argument("--n-perm", type=int, default=100)
    al.set_defaults(f=cmd_all)
    args = ap.parse_args(argv)
    args.f(args)


if __name__ == "__main__":
    main()
