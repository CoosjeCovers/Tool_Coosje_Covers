import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

import combinations as comb
import config as cfg
import make_input_table as mit
import run_combinations as rc

OUTPUT_ROOT = Path(__file__).resolve().parent / "output_ensemble"
MONTHLY_STARTS = [f"2017-{m:02d}-01" for m in range(2, 13)]


def _parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--networks", type=int, default=10)
    p.add_argument("--first-seed", type=int, default=101)
    p.add_argument("--workers", type=int, default=rc.WORKERS)
    p.add_argument("--label", default="Ensemble")
    p.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--resume", type=Path, help="continue this ensemble folder")
    p.add_argument("--gantt-png", action="store_true", help="draw Gantt charts (slower)")
    p.add_argument("--include-same-port", action=argparse.BooleanOptionalAction,
                   default=cfg.INCLUDE_SAME_PORT)
    p.add_argument("--max-d3-km", type=float, default=cfg.MAX_D3_KM,
                   help=f"integration ports at most this far from the site "
                        f"(default {cfg.MAX_D3_KM})")
    p.add_argument("--limit-factor", type=float, default=None,
                   help="multiply all weather limits (sensitivity: 0.8 and 1.2)")
    p.add_argument("--weather", choices=cfg.WEATHER_SETS,
                   help="weather records: ERA5 (default) or profiles (data/profiles)")
    p.add_argument("--monthly-starts", action="store_true",
                   help="also start every route on the first of every month "
                        "of 2017: P50/P90 of the installation time per route")
    return p.parse_args(argv)


def network_runs(out):
    done = {}
    for d in sorted((out / "networks").glob("N*_*")):
        if any(d.glob("totaal_*.xlsx")):
            done[int(d.name[1:3])] = d
    return done


def collect(out):
    frames = []
    for n, run in network_runs(out).items():
        df = pd.read_csv(next(run.glob("totaal_*.csv")))
        df.insert(0, "network", n)
        frames.append(df)
    if not frames:
        return None
    all_routes = pd.concat(frames, ignore_index=True)
    all_routes.to_csv(out / "ensemble_routes.csv", index=False)
    with pd.ExcelWriter(out / "ensemble_routes.xlsx", engine="openpyxl") as w:
        all_routes.to_excel(w, sheet_name="routes", index=False)
        rc._style_table(w.book["routes"], freeze="C2", autofilter=True)
    return all_routes


def main(argv=None):
    a = _parse_args(argv)
    if a.resume:
        out = a.resume
    else:
        out = a.output / f"{a.label}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    done = network_runs(out)

    for i in range(1, a.networks + 1):
        seed = a.first_seed + i - 1
        table = out / "tables" / f"network_{i:02d}.xlsx"
        if not table.exists():
            ports, sites, coast = mit.fill(cfg.INPUT_TEMPLATE, table, seed)
            ports, sites = comb.read_input_table(table)
            comb.plot_layout(ports, sites, table.with_suffix(".png"), coast_latlon=coast,
                             title=f"Network {i:02d} (seed {seed})")
        if i in done:
            print(f"Network {i:02d}: done, skipped")
            continue
        print(f"\n=== Network {i:02d} of {a.networks} (seed {seed}) ===")
        args = ["--table", str(table), "--label", f"N{i:02d}",
                "--output", str(out / "networks"), "--workers", str(a.workers)]
        args += [] if a.gantt_png else ["--no-gantt-png"]
        args += ["--include-same-port"] if a.include_same_port else []
        args += ["--max-d3-km", str(a.max_d3_km)] if a.max_d3_km else []
        args += ["--limit-factor", str(a.limit_factor)] if a.limit_factor else []
        args += ["--weather", a.weather] if a.weather else []
        if a.monthly_starts:
            args += ["--extra-starts", *MONTHLY_STARTS]
        rc.main(args)

    routes = collect(out)
    print(f"\nEnsemble: {out}\n  {0 if routes is None else len(routes)} routes in "
          f"{len(network_runs(out))} networks -> ensemble_routes.xlsx")
    return out


if __name__ == "__main__":
    sys.exit(main() and 0)
