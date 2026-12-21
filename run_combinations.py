import argparse
import datetime as dt
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

import config as cfg
import combinations as comb
import tow_windows
import cost_model

START_DATE = dt.datetime(2017, 1, 1, tzinfo=dt.timezone.utc)
LABEL = "PortCombinations"
OUTPUT_ROOT = Path(__file__).resolve().parent / "output_combinations"
GANTT_PNG = True
WORKERS = max(1, (os.cpu_count() or 2) - 1)

COLUMNS = [
    "combination", "route", "manufacturing_port", "integration_port",
    "project_site", "same_port", "d1_km", "d2_km", "d3_km", "d_total_km",
    "detour_d1", "detour_d3",
    "capacity_MF", "capacity_IP", *cost_model.INVESTMENT_COLUMNS, "N_BB1", "N_BB2", "N_BB3",
    "mf_n_pads", "mf_workability", "mf_production_d_per_unit", "mf_float_offs",
    "ip_quay_berths", "ip_supply_berths", "ip_integration_lines",
    "ip_cold_commissioning_lines", "ip_landside_ha", "ip_integration_slowdown",
    "mf_nominal_ftu_per_year", "mf_realised_ftu_per_year", "ip_realised_ftu_per_year",
    "weather_MF", "weather_WS", "weather_IP", "weather_site",
    "tow_start_share_d1", "tow_start_share_d2", "tow_start_share_d3",
    "limiting_leg", "limiting_share",
    "total_installation_d", "ratio_to_best", "rating",
    "total_installation_jaar", "projectduur_d",
    "gem_doorlooptijd_d", "duur_per_turbine_d", "integration_idle_d",
    *cost_model.COST_COLUMNS,
    *cost_model.RELATIVE_COLUMNS,
    *cost_model.WEATHER_RISK_COLUMNS,
    "start_date", "einddatum", "valid",
    "zero_shift_events", "weather_no_window", "weather_beyond_data",
    "error", "runtime_s",
]
FORMATS = {
    "d1_km": "0.0", "d2_km": "0.0", "d3_km": "0.0", "d_total_km": "0.0",
    "total_installation_d": "0", "total_installation_jaar": "0.00",
    "projectduur_d": "0", "gem_doorlooptijd_d": "0",
    "duur_per_turbine_d": "0", "integration_idle_d": "0", "runtime_s": "0.0",
    "tow_start_share_d1": "0.0%", "tow_start_share_d2": "0.0%",
    "tow_start_share_d3": "0.0%", "limiting_share": "0.0%", "ratio_to_best": "0.00",
    "mf_workability": "0.000", "mf_production_d_per_unit": "0.00",
    "mf_nominal_ftu_per_year": "0", "mf_realised_ftu_per_year": "0",
    "ip_realised_ftu_per_year": "0",
    **cost_model.NUMBER_FORMATS,
}
BEST_COSTS = cost_model.BEST_COSTS
LEGEND = [
    ("combination", "manufacturing port - integration port - project site, e.g. P03-P08-S02"),
    ("same_port", "TRUE if one port is both manufacturing and integration port"),
    ("d1_km", "manufacturing port -> wet storage, sailed over sea"),
    ("detour_d1, detour_d3", "sailed / straight distance of the leg: the route goes "
                             "over sea, around the coast where a straight line would "
                             "cross land (sea_route.py)"),
    ("d2_km", "wet storage -> integration port (always 10 km)"),
    ("d3_km", "integration port -> project site"),
    ("investment_MF_MEUR, investment_IP_MEUR", "one-off investment the manufacturing and "
                                               "the integration port need (column "
                                               "Investment (MEUR) of sheet Ports; empty = "
                                               "0)"),
    ("N_BB1", "buffer berth 1 of the manufacturing port (sheet Capacity, or the "
              "port's own value in sheet Ports)"),
    ("N_BB2, N_BB3", "buffer berths 2 and 3 of the integration port"),
    ("mf_n_pads", "construction pads of the manufacturing port"),
    ("mf_workability", "share of hours with pad work possible (1 without a wind limit)"),
    ("mf_production_d_per_unit", "days per floater = days per floater on one pad "
                                 "(sheet Settings) / (pads x workability)"),
    ("mf_float_offs", "float-off facilities of the manufacturing port (k of them "
                      "launch a floater in 1 / k of the time)"),
    ("ip_quay_berths", "quay berths of the integration port (sheet Capacity)"),
    ("ip_supply_berths, ip_integration_lines, ip_cold_commissioning_lines",
     "the quay berths split: 1 supply berth from 3 quay berths on, the rest "
     "alternately over integration and cold commissioning (2 = 0 + 1 + 1, "
     "3 = 1 + 1 + 1, 4 = 1 + 2 + 1, 5 = 1 + 2 + 2); n lines work as one line n "
     "times as fast"),
    ("ip_landside_ha", "landside of the integration port in ha (empty = enough)"),
    ("ip_integration_slowdown", "integration takes this many times as long: x2 "
                                "without a supply berth, x2 with less landside than "
                                "the turbines need (sheet Settings)"),
    ("mf_nominal_ftu_per_year", "landside capacity of the manufacturing port in FTU/year "
                                "(floating turbine units): 365 / mf_production_d_per_unit"),
    ("mf_realised_ftu_per_year", "FTU/year it made: (FTU - 1) / (end of the last float-off "
                                 "- end of the first) x 365; below the nominal value when "
                                 "the chain behind it holds it up"),
    ("ip_realised_ftu_per_year", "FTU/year the integration port integrated: (FTU - 1) / "
                                 "(end of the last integration - end of the first) x 365"),
    ("weather_*", "calm = Ardersier, medium = Aberdeen, rough = Marramwind; "
                  "the wet storage (WS) has the weather of the integration port"),
    ("tow_start_share_d*", "share of hours in 2017 to 2019 (the period all "
                           "records share) from which a "
                           "tow of that length can start (window = sailing time "
                           "within the tow limits); d1 on the record of the "
                           "manufacturing port, d2 of the wet storage, d3 of the site"),
    ("limiting_leg, limiting_share", "the leg with the smallest tow-start share"),
    ("total_installation_d", "KPI: days from the start until the last turbine "
                             "is commissioned"),
    ("projectduur_d", "first to last bar of the Gantt chart"),
    ("gem_doorlooptijd_d", "mean time from production start to commissioning per turbine"),
    ("integration_idle_d", "days the integration line waits for a floater (from the "
                           "handover of one turbine until the next floater is at the "
                           "integration port; turbines 2 to 25)"),
    ("cost_*_MEUR", "indicative cost in MEUR per post = the days counted from the results "
                    "x the dayrate, or fixed per FTU (cost_model.POSTS; prices in "
                    "input/Cost_input.xlsx, a post not in it is 0); read as ratios between "
                    "routes"),
    ("cost_interest_MEUR, cost_with_interest_MEUR",
     "interest on cost_total_MEUR as a loan that is repaid in equal monthly instalments "
     "(loan_rate, loan_years of Cost_input.xlsx; 0 without them), and the two together"),
    ("revenue_MEUR", "the yield of the park (Yield of Cost_input.xlsx, MEUR/day) "
                     "until the horizon; a string of turbines produces once its last "
                     "turbine is commissioned"),
    ("net_MEUR", "revenue_MEUR - cost_total_MEUR"),
    ("revenue_wholesale_MEUR, net_wholesale_MEUR", "the same x wholesale / strike price"),
    ("extra_*", "relative cost (Bart Ummels): against the best route of the site (the "
                "fastest; ties: the cheapest), extra days and extra MEUR for the project; "
                "extra_vessels = vessel spread (towing, site); extra_port = integration "
                "port, manufacturing port and buffers, fixed posts; extra_interest = the "
                "interest on these two (loan_rate, loan_years of Cost_input.xlsx); the delay "
                "in two views, never added: extra days x interest on CAPEX (extra_delay_wacc, "
                "375 MW x capex x wacc / 365; 0 with a loan, as extra_interest replaces it) "
                "and extra days x the yield (extra_delay_revenue, end date fixed)"),
    ("extra_total_low/high_MEUR", "relative cost: extra_vessels + extra_port + extra_interest "
                                  "+ the lower / higher delay view; negative = below the best "
                                  "route"),
    ("cost_per_day_low/high_MEUR", "extra_total / extra_days: what a day longer costs on "
                                   "this route (from one whole extra day)"),
    ("port_premium_allowed_low/high_MEUR", "extra_total of the best other route of the site "
                                           "- extra_total of this route: how much dearer "
                                           "the ports of this route may be and still be the "
                                           "better choice; negative = how much cheaper it "
                                           "has to be"),
    ("first_power_d", "days from the start until the first string produces"),
    ("tow_set_days ... turbines", "the days counted from the results behind the costs, so "
                                  "they can be repriced; cold_floater_days = floater-days in "
                                  "cold commissioning"),
    ("start_date", "start of this run; with --extra-starts the other start dates are "
                   "in starts/<date>/ and P50_d ... come from all of them"),
    ("P50_d, P90_d", "median and 90th percentile of the installation time over all "
                     "start dates (only if every start gave a valid run)"),
    ("weather_risk_low/high_MEUR", "(P90 - P50) x delay cost per day, WACC view / "
                                   "missed net revenue view; with a loan the P90 - P50 of "
                                   "the logistics costs with interest instead of the WACC"),
    ("contingency_share_low/high", "weather risk / contingency (contingency_share x the "
                                   "investment, if Cost_input.xlsx has that row)"),
    ("extra_total_low/high_P90_MEUR", "extra cost on P90 against the route of the site "
                                      "with the lowest P90: extra cost (median over the "
                                      "start dates) + the extra P90 days x delay cost per "
                                      "day"),
    ("ratio_to_best, rating", "installation time / shortest valid time of the site; "
                              "good <= 1.10, fair <= 1.50, poor above, infeasible = not valid"),
    ("einddatum", "start date + total_installation_d"),
    ("valid", "TRUE if all three checks below are 0 and the run had no error"),
    ("weather_no_window", "weather-gated starts without a workable window "
                          "(OpenCLSim then starts at once); must be 0"),
    ("weather_beyond_data", "weather-gated starts after the end of the metocean "
                            "series; must be 0"),
    ("zero_shift_events", "skipped shifts into a full container; must be 0"),
]

ARIAL = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="F0EFEC")
INVALID_FONT = Font(name=ARIAL, size=10, italic=True, color="D03B3B")


def _excel_safe(df):
    df = df.copy()
    for col in df.columns:
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_localize(None)
    return df


def _write_run_outputs(combo, run_dir, start_date, result, gantt_df, row,
                       fase_tabel, report, gantt_png, light=False):
    import run_batch

    run_dir.mkdir(parents=True, exist_ok=True)
    gdata = run_batch.gantt_plot_data(gantt_df, start_date)
    gdata.insert(0, "startdatum", start_date.strftime("%Y-%m-%d"))
    gdata.to_csv(run_dir / f"gantt_data_{combo.key}.csv", index=False)
    if light:
        return gdata

    samenvatting = pd.DataFrame([{k: row.get(k) for k in COLUMNS
                                  if k not in ("error", "runtime_s")}])
    samenvatting.insert(0, "startdatum", start_date.strftime("%Y-%m-%d"))
    samenvatting.insert(1, "scenario", combo.key)
    samenvatting.insert(2, "n_turbines", cfg.N_TARGET)
    invoer = pd.DataFrame(comb.config_used(combo), columns=["parameter", "value"])

    path = run_dir / f"resultaten_{combo.key}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        samenvatting.to_excel(writer, sheet_name="samenvatting", index=False)
        invoer.to_excel(writer, sheet_name="invoer", index=False)
        fase_tabel.to_excel(writer, sheet_name="fases", index=False)
        _excel_safe(gdata).to_excel(writer, sheet_name="gantt_data", index=False)
        report.to_excel(writer, sheet_name="weather_check", index=False)
        for ws in writer.book.worksheets:
            _style_table(ws)

    if gantt_png and len(gantt_df):
        end_day = (gantt_df["stop"].max().timestamp() - start_date.timestamp()) / 86400
        title = (f"{combo.key}: {combo.route} "
                 f"(d1 {row['d1_km']:.0f}, d3 {row['d3_km']:.0f} km)")
        fig, _ = run_batch.plot_gantt_fixed(gantt_df, start_date,
                                            (0, max(end_day, 1) * 1.05),
                                            cfg.N_TARGET, title)
        fig.savefig(run_dir / f"gantt_{combo.key}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return gdata


FLOAT_OFF = "Float-off"
INTEGRATION = "Turbine integration & WTG assembly"


def _per_year(ends):
    ends = ends.dropna()
    span = float(ends.max() - ends.min()) if len(ends) else 0.0
    return (len(ends) - 1) / span * 365 if len(ends) > 1 and span > 0 else float("nan")


def _throughput(gdata, combo):
    return {
        "mf_nominal_ftu_per_year": 365 / combo.mf.production_d,
        "mf_realised_ftu_per_year": _per_year(
            gdata.loc[gdata["phase"] == FLOAT_OFF, "stop_dag"]),
        "ip_realised_ftu_per_year": _per_year(
            gdata.loc[gdata["phase"] == INTEGRATION, "stop_dag"]),
    }


def run_one(task):
    combo, run_dir, start_date, gantt_png, *rest = task
    if rest and rest[0]:
        cfg.N_VESSELS_PER_LEG = rest[0]
    if len(rest) > 1 and rest[1]:
        cfg.WW_LIMIT_FACTOR = rest[1]
    light = len(rest) > 2 and rest[2]
    if len(rest) > 3 and rest[3]:
        cfg.WEATHER_SET = rest[3]
    import simulation
    import run_batch
    from analysis import build_turbine_tracking_df, integration_idle_days
    from diagnostics import weather_gate_report

    row = combo.describe()
    row["start_date"] = start_date.strftime("%Y-%m-%d")
    t0 = time.perf_counter()
    try:
        row.update(tow_windows.columns_for(row))
        comb.apply(combo)
        result = simulation.run_simulation(verbose=False, start_date=start_date)
        gantt_df, anchors_df = build_turbine_tracking_df(result)
        summary, fase_tabel = run_batch.summarize_run(result, gantt_df)
        report = weather_gate_report(result)
        end = start_date + dt.timedelta(days=result.duration_days)
        row.update({
            "total_installation_d": summary["total_installation_d"],
            "total_installation_jaar": summary["total_installation_jaar"],
            "projectduur_d": summary["projectduur_d"],
            "gem_doorlooptijd_d": summary["gem_doorlooptijd_d"],
            "duur_per_turbine_d": summary["duur_per_turbine_d"],
            "integration_idle_d": round(integration_idle_days(anchors_df), 2),
            "einddatum": end.strftime("%Y-%m-%d"),
            "zero_shift_events": int(result.zero_shift_events),
            "weather_no_window": int(report["no_window"].sum()),
            "weather_beyond_data": int(report["beyond_data"].sum()),
        })
        row["valid"] = (row["zero_shift_events"] == 0
                        and row["weather_no_window"] == 0
                        and row["weather_beyond_data"] == 0)
        gdata = _write_run_outputs(combo, run_dir, start_date, result, gantt_df, row,
                                   fase_tabel, report, gantt_png, light)
        row.update(_throughput(gdata, combo))
        row.update(cost_model.costs(gdata, row))
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        row["valid"] = False
    row["runtime_s"] = round(time.perf_counter() - t0, 1)
    plt.close("all")
    return row


def _style_table(ws, header_row=1, freeze=None, autofilter=False, formats=None):
    widths = {}
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name=ARIAL, size=10, bold=cell.row == header_row,
                             italic=cell.font.italic, color=cell.font.color)
            if cell.value is not None:
                n = len(str(cell.value)) if not isinstance(cell.value, float) else 8
                widths[cell.column] = max(widths.get(cell.column, 0), n)
    for cell in ws[header_row]:
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="left", vertical="center")
    for col, n in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = min(max(n + 2, 8), 60)
    if formats:
        headers = {c.value: c.column for c in ws[header_row]}
        for name, fmt in formats.items():
            if name in headers:
                for (cell,) in ws.iter_rows(min_row=header_row + 1,
                                            min_col=headers[name],
                                            max_col=headers[name]):
                    cell.number_format = fmt
    if freeze:
        ws.freeze_panes = freeze
    if autofilter and ws.max_row > 1:
        ws.auto_filter.ref = ws.dimensions


def _matrix_sheet(wb, site, ports, df, start_date):
    ws = wb.create_sheet(f"matrix_{site.code}")
    sub = df[df["project_site"] == site.id].set_index(
        ["manufacturing_port", "integration_port"])
    valid = df.loc[df["valid"] == True, "total_installation_d"]
    ws["A1"] = (f"Total installation time (days), {site.display} ({site.code}, "
                f"weather {site.weather}), start {start_date:%Y-%m-%d}")
    ws["A2"] = ("Rows: manufacturing port. Columns: integration port. Diagonal: "
                "one port in both roles. Red italic with *: not valid (column "
                "valid in sheet totaal). Empty: not run. d1 per pair of ports: "
                "table below.")
    labels = ["integration port", "capacity", "weather", "d3 to site (km)"]
    for i, text in enumerate(labels):
        ws.cell(4 + i, 3, text)
    ws.cell(8, 1, "manufacturing port")
    ws.cell(8, 2, "capacity")
    ws.cell(8, 3, "weather")
    for j, ip in enumerate(ports):
        col = 4 + j
        ws.cell(4, col, ip.code)
        ws.cell(5, col, ip.capacity)
        ws.cell(6, col, ip.weather)
        ws.cell(7, col, round(comb.distance_km(ip, site), 1)).number_format = "0"
    invalid = set()
    for i, mf in enumerate(ports):
        r = 9 + i
        ws.cell(r, 1, mf.code)
        ws.cell(r, 2, mf.capacity)
        ws.cell(r, 3, mf.weather)
        for j, ip in enumerate(ports):
            key = (mf.id, ip.id)
            if key not in sub.index:
                continue
            value = sub.loc[key, "total_installation_d"]
            if pd.isna(value):
                continue
            if bool(sub.loc[key, "valid"]):
                cell = ws.cell(r, 4 + j, float(value))
                cell.number_format = "0"
            else:
                cell = ws.cell(r, 4 + j, f"{cfg.whole_days(value)}*")
                cell.alignment = Alignment(horizontal="right")
                invalid.add(cell.coordinate)

    top = 10 + len(ports)
    ws.cell(top, 1, "d1: manufacturing port -> wet storage (km), the same for "
                    "every project site")
    ws.cell(top + 1, 1, "manufacturing port")
    for j, ip in enumerate(ports):
        ws.cell(top + 1, 4 + j, ip.code)
    for i, mf in enumerate(ports):
        r = top + 2 + i
        ws.cell(r, 1, mf.code)
        for j, ip in enumerate(ports):
            ws_point = comb.wet_storage_location(mf, ip, site)
            ws.cell(r, 4 + j, round(comb.distance_km(mf, ws_point), 1)).number_format = "0"

    bold_rows = (4, 8, top, top + 1)
    for row in ws.iter_rows():
        for cell in row:
            if cell.coordinate in invalid:
                cell.font = INVALID_FONT
            else:
                cell.font = Font(name=ARIAL, size=10,
                                 bold=(cell.row in bold_rows or (cell.column == 1 and cell.row >= 8)))
    ws["A1"].font = Font(name=ARIAL, size=11, bold=True)
    for r in range(4, 8):
        ws.cell(r, 3).font = Font(name=ARIAL, size=10, bold=True)
    first, last = "D9", f"{get_column_letter(3 + len(ports))}{8 + len(ports)}"
    if len(valid):
        ws.conditional_formatting.add(f"{first}:{last}", ColorScaleRule(
            start_type="num", start_value=float(valid.min()), start_color="FCFCFB",
            end_type="num", end_value=float(valid.max()), end_color="5598E7"))
    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 10
    ws.column_dimensions["C"].width = 16
    for j in range(len(ports)):
        ws.column_dimensions[get_column_letter(4 + j)].width = 9
    ws.freeze_panes = "D9"


def write_total_excel(path, df, ports, sites, meta):
    df = df.reindex(columns=COLUMNS).sort_values("combination").reset_index(drop=True)
    start_date = meta["start_date"]

    best = []
    for site in sites:
        sub = df[(df["project_site"] == site.id) & (df["valid"] == True)]
        sub = sub.nsmallest(10, "total_installation_d")
        for rank, (_, r) in enumerate(sub.iterrows(), start=1):
            best.append({"project_site": site.code, "rank": rank,
                         **{k: r[k] for k in ("combination", "route", "d1_km", "d3_km",
                                              "N_BB1", "N_BB2", "N_BB3", "weather_MF",
                                              "weather_IP", "weather_site",
                                              "total_installation_d", *BEST_COSTS)}})
    best = pd.DataFrame(best)

    inv_ports = pd.DataFrame([{
        "code": n.code, "port": n.id, "location (lat, lon)": comb.format_latlon(n.lat, n.lon),
        "capacity": n.capacity, "berths": n.berths, "construction pads": n.n_pads,
        "days per floater": round(n.production_d, 3),
        "float-off facilities": n.float_offs, "quay berths": n.quay_berths,
        "supply berths": n.supply_berths, "integration lines": n.integration_lines,
        "cold commissioning berths": n.cc_lines, "landside (ha)": n.landside_ha,
        "integration slowdown": n.integration_factor,
        "investment (MEUR)": n.investment_MEUR,
        "weather": n.weather,
        "metocean file": Path(cfg.weather_file(n.weather)).name} for n in ports])
    inv_sites = pd.DataFrame([{
        "code": n.code, "project site": n.id,
        "location (lat, lon)": comb.format_latlon(n.lat, n.lon), "weather": n.weather,
        "metocean file": Path(cfg.weather_file(n.weather, "site")).name} for n in sites])
    dist = pd.DataFrame(comb.distance_table(ports, sites))

    n_valid = int((df["valid"] == True).sum())
    info = [
        ("Run", meta["label"]),
        ("Input table", meta["table"]),
        ("Start date", f"{start_date:%Y-%m-%d}"),
        ("Combinations", f"{len(df)} ({len(ports)} manufacturing x {len(ports)} "
                         f"integration ports x {len(sites)} sites"
                         + (", same port in both roles excluded" if meta["exclude_same"] else "")
                         + (", selection with --only" if meta["only"] else "") + ")"),
        ("Valid runs", f"{n_valid} of {len(df)}"),
        ("Runs with an error", int(df["error"].notna().sum())),
        ("Metocean series", meta["metocean_period"]),
        ("Weather records", cfg.WEATHER_SET),
        *[("Note on weather data", note) for note in meta.get("weather_notes", [])],
        ("Model settings", f"N_TARGET {cfg.N_TARGET}, N_VESSELS_PER_LEG "
                           f"{cfg.N_VESSELS_PER_LEG}, other values from config.py"),
        *meta.get("capacity", []),
        ("Computed", f"{meta['finished']:%Y-%m-%d %H:%M}, {meta['minutes']:.1f} min, "
                     f"{meta['workers']} worker(s)"),
        ("", ""),
        ("Rule", "Description"),
        ("manufacturing port", "capacity -> construction pads (days per floater), "
                               "float-off facilities and buffer berth 1; weather -> "
                               "float-off and tow to wet storage"),
        ("integration port", "capacity -> quay berths (supply, integration, cold "
                             "commissioning), landside and buffer berths 2 and 3; "
                             "weather -> tow from wet storage, integration and assembly"),
        ("wet storage", f"{cfg.WET_STORAGE_DISTANCE_KM} km from the integration port on the line "
                        "to the manufacturing port (to the site if both are the same port); "
                        "weather of the integration port"),
        ("project site", "weather -> tow-out, hook-ups, TT&E and hot commissioning; "
                         "capacity not used"),
        ("distances", "WGS84 geodesics between the coordinates (straight lines, land ignored)"),
        ("values", "simulation results, not formulas"),
        ("", ""),
        ("Column", "Meaning"),
        *LEGEND,
    ]

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="totaal", index=False)
        wb = writer.book
        _style_table(wb["totaal"], freeze="C2", autofilter=True, formats=FORMATS)
        ws = wb["totaal"]
        valid_col = COLUMNS.index("valid") + 1
        kpi_col = COLUMNS.index("total_installation_d") + 1
        for r in range(2, ws.max_row + 1):
            if ws.cell(r, valid_col).value is not True:
                ws.cell(r, kpi_col).font = INVALID_FONT
        for site in sites:
            _matrix_sheet(wb, site, ports, df, start_date)
        best.to_excel(writer, sheet_name="beste_per_site", index=False)
        _style_table(wb["beste_per_site"], freeze="C2",
                     formats={"d1_km": "0.0", "d3_km": "0.0", "total_installation_d": "0",
                              **{c: cost_model.NUMBER_FORMATS[c] for c in BEST_COSTS}})
        inv_ports.to_excel(writer, sheet_name="invoer_ports", index=False)
        _style_table(wb["invoer_ports"])
        inv_sites.to_excel(writer, sheet_name="invoer_sites", index=False)
        _style_table(wb["invoer_sites"])
        dist.to_excel(writer, sheet_name="afstanden_km", index=False)
        _style_table(wb["afstanden_km"], freeze="B2",
                     formats={c: "0.0" for c in dist.columns if c != "from"})
        pd.DataFrame(info, columns=["item", "value"]).to_excel(
            writer, sheet_name="toelichting", index=False)
        _style_table(wb["toelichting"])
        ws = wb["toelichting"]
        for r in range(2, ws.max_row + 1):
            if ws.cell(r, 1).value in ("Rule", "Column"):
                ws.cell(r, 1).font = Font(name=ARIAL, size=10, bold=True)
                ws.cell(r, 2).font = Font(name=ARIAL, size=10, bold=True)
        ws.column_dimensions["A"].width = 24
        ws.column_dimensions["B"].width = 100


def _metocean_period(own=()):
    import simulation
    parts, series = [], {}
    for name, path in cfg.weather_files().items():
        df = simulation._load_metocean(path)
        series[name] = df
        parts.append(f"{name}: {Path(path).name} {df.index.min():%Y-%m-%d} "
                     f"to {df.index.max():%Y-%m-%d}")
    for path in own:
        df = simulation._load_metocean(path)
        parts.append(f"own record {Path(path).name}: {df.index.min():%Y-%m-%d} "
                     f"to {df.index.max():%Y-%m-%d}")
    notes = []
    names = list(series)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            da, db = series[a], series[b]
            cols = [c for c in ("Hs", "Tp", "Vc") if c in da and c in db]
            if (cols and da.index.equals(db.index)
                    and all(da[c].equals(db[c]) for c in cols)):
                du = ((da["U10"] - db["U10"]).abs().mean()
                      if "U10" in da and "U10" in db else float("nan"))
                notes.append(f"{a} and {b} have the same {', '.join(cols)}; "
                             f"only U10 differs (mean |difference| {du:.2f} m/s), "
                             "so their results are (nearly) the same")
    return "; ".join(parts), notes


def _capacity_rows(levels, settings, source):
    lv = "; ".join(f"{k}: {comb.capacity_text(v)}" for k, v in levels.items())
    limit = settings["PAD_U10_LIMIT"]
    st = (f"{settings['T_PAD_D']:g} days per floater on one pad; pad wind limit "
          + ("none" if limit is None else f"U10 {limit:g} m/s")
          + f"; landside {settings['LANDSIDE_HA_PER_TURBINE']:g} ha per turbine; "
          f"integration x{settings['SHORTFALL_FACTOR']:g} per shortfall (no supply "
          f"berth, too little landside); weather records {settings['WEATHER_SET']}")
    return [(f"Capacity levels (from {source['levels']})", lv),
            (f"Settings (from {source['settings']})", st)]


def _parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--costs", type=Path, metavar="XLSX",
                   help="cost table (default tool/input/Cost_input.xlsx; the paper: "
                        "paper/input/Cost_input_paper_v5.xlsx)")
    p.add_argument("--table", type=Path, default=cfg.INPUT_TABLE,
                   help="input table (default input/Input_tabel.xlsx)")
    p.add_argument("--label", default=LABEL, help="name of the output folder")
    p.add_argument("--output", default=OUTPUT_ROOT, help="output root folder")
    p.add_argument("--start", help="start date YYYY-MM-DD (default 2017-01-01)")
    p.add_argument("--vessels", type=int,
                   help=f"AHT sets per leg (default N_VESSELS_PER_LEG = {cfg.N_VESSELS_PER_LEG})")
    p.add_argument("--workers", type=int, default=WORKERS,
                   help=f"parallel runs (default {WORKERS} = number of CPUs - 1)")
    p.add_argument("--only", nargs="+", metavar="COMBINATION",
                   help="run only these combinations, e.g. P03-P08-S02")
    p.add_argument("--include-same-port", action="store_true",
                   default=cfg.INCLUDE_SAME_PORT,
                   help="also run routes with one port in both roles (MF = IP)")
    p.add_argument("--exclude-same-port", action="store_false",
                   dest="include_same_port", help=argparse.SUPPRESS)
    p.add_argument("--no-gantt-png", action="store_true",
                   help="do not draw a Gantt chart per run (faster)")
    p.add_argument("--extra-starts", nargs="+", metavar="YYYY-MM-DD",
                   help="also run every route from these start dates; gives P50/P90 "
                        "of the installation time and the weather risk per route")
    p.add_argument("--max-d3-km", type=float,
                   help="leave out integration ports farther than this from the site")
    p.add_argument("--limit-factor", type=float,
                   help="multiply all weather limits (sensitivity, e.g. 0.8 or 1.2; "
                        f"default WW_LIMIT_FACTOR = {cfg.WW_LIMIT_FACTOR})")
    p.add_argument("--weather", choices=cfg.WEATHER_SETS,
                   help="weather records: ERA5 (the records of 2017-2019) or profiles "
                        "(tool/data/profiles, tool/make_weather_profiles.py); default: "
                        "sheet Settings of the table, else ERA5")
    return p.parse_args(argv)


def main(argv=None):
    a = _parse_args(argv)
    start_date = (dt.datetime.fromisoformat(a.start).replace(tzinfo=dt.timezone.utc)
                  if a.start else START_DATE)
    if a.vessels:
        cfg.N_VESSELS_PER_LEG = a.vessels
    if a.limit_factor:
        cfg.WW_LIMIT_FACTOR = a.limit_factor
    if a.costs:
        cost_model.set_cost_input(a.costs)
    levels, settings, source = comb.read_capacity(a.table)
    if a.weather:
        settings["WEATHER_SET"] = a.weather
    cfg.WEATHER_SET = settings["WEATHER_SET"]
    for name, path in cfg.weather_files().items():
        if not Path(path).exists():
            hint = (" (make the profiles with python tool/make_weather_profiles.py)"
                    if cfg.WEATHER_SET == "profiles" else "")
            raise SystemExit(f"Metocean file for '{name}' not found: {path}{hint}")

    ports, sites = comb.read_input_table(a.table, weather_records=cfg.WEATHER_SET)
    capacity = _capacity_rows(levels, settings, source)
    combos = comb.build_combinations(ports, sites,
                                     include_same_port=a.include_same_port,
                                     max_d3_km=a.max_d3_km,
                                     coast_latlon=comb.read_coast(a.table))
    if a.only:
        wanted = {k.upper() for k in a.only}
        unknown = wanted - {c.key for c in combos}
        if unknown:
            raise SystemExit(f"Unknown combination(s): {sorted(unknown)}. "
                             f"Example of a valid one: {combos[0].key}")
        combos = [c for c in combos if c.key in wanted]

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(a.output) / f"{a.label}_{stamp}"
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.table, out_dir / Path(a.table).name)
    shutil.copy2(cost_model.COST_INPUT, out_dir / Path(cost_model.COST_INPUT).name)
    comb.plot_layout(ports, sites, out_dir / "layout.png",
                     title=f"{len(ports)} ports and {len(sites)} project sites "
                           f"({Path(a.table).name})")
    own = sorted({n.weather for n in ports + sites if n.weather not in cfg.WEATHER_FILES})
    period, weather_notes = _metocean_period(own)
    workers = max(1, min(a.workers, len(combos)))

    print("=" * 70)
    print("PORT COMBINATIONS, FOWT installation chain")
    print("=" * 70)
    print(f"Input table  : {Path(a.table).resolve()}")
    print(f"Ports, sites : {len(ports)}, {len(sites)}")
    print(f"Combinations : {len(combos)}")
    print(f"Start date   : {start_date:%Y-%m-%d}")
    print(f"AHT sets/leg : {cfg.N_VESSELS_PER_LEG}")
    for item, value in capacity:
        print(f"{item}: {value}")
    print(f"Metocean     : {period}")
    for note in weather_notes:
        print(f"NOTE         : {note}")
    print(f"Workers      : {workers}")
    print(f"Output folder: {out_dir.resolve()}")
    print("=" * 70)

    extra = [dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc)
             for d in (a.extra_starts or [])]
    extra = [d for d in extra if d != start_date]
    tasks = [(c, out_dir / "runs" / c.key, start_date, not a.no_gantt_png,
              cfg.N_VESSELS_PER_LEG, cfg.WW_LIMIT_FACTOR, False, cfg.WEATHER_SET)
             for c in combos]
    tasks += [(c, out_dir / "starts" / f"{d:%Y-%m-%d}" / "runs" / c.key, d, False,
               cfg.N_VESSELS_PER_LEG, cfg.WW_LIMIT_FACTOR, True, cfg.WEATHER_SET)
              for d in extra for c in combos]
    if extra:
        print(f"Extra starts : {', '.join(f'{d:%Y-%m-%d}' for d in extra)} "
              f"({len(tasks)} runs in all)")
    csv_path = out_dir / f"totaal_projectduren_{a.label}.csv"
    base_day = f"{start_date:%Y-%m-%d}"
    rows = []
    t0 = time.perf_counter()

    def collect(row):
        rows.append(row)
        if row.get("start_date") == base_day:
            pd.DataFrame([r for r in rows if r.get("start_date") == base_day]).reindex(
                columns=COLUMNS).to_csv(csv_path, index=False)
        n = len(rows)
        kpi = row.get("total_installation_d")
        status = ("ERROR " + row["error"][:60] if row.get("error")
                  else f"{cfg.whole_days(kpi):5d} d" + ("" if row["valid"] else "  NOT VALID"))
        eta = (time.perf_counter() - t0) / n * (len(tasks) - n) / 60
        when = "" if row.get("start_date") == base_day else f" {row.get('start_date')}"
        print(f"[{n:4d}/{len(tasks)}] {row['combination']}{when}  {status}"
              f"   ({row['runtime_s']:.1f} s, about {eta:.0f} min left)", flush=True)

    interrupted = False
    try:
        if workers == 1:
            for task in tasks:
                collect(run_one(task))
        else:
            with mp.Pool(workers) as pool:
                for row in pool.imap_unordered(run_one, tasks):
                    collect(row)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted; writing the results so far.")

    all_rows = pd.DataFrame(rows)
    if all_rows.empty:
        print("No results.")
        return None
    import plot_results
    df = all_rows[all_rows["start_date"] == base_day].copy()
    df = plot_results.add_ratings(df)
    df = cost_model.add_relative(df)
    if extra:
        frames = [df]
        for d in extra:
            day = f"{d:%Y-%m-%d}"
            e = all_rows[all_rows["start_date"] == day].copy()
            if e.empty:
                continue
            e = cost_model.add_relative(plot_results.add_ratings(e))
            folder = out_dir / "starts" / day
            folder.mkdir(parents=True, exist_ok=True)
            e.reindex(columns=COLUMNS).to_csv(folder / f"totaal_projectduren_{a.label}.csv",
                                             index=False)
            frames.append(e)
        risk = cost_model.weather_risk(pd.concat(frames, ignore_index=True))
        risk.to_csv(out_dir / f"weather_risk_{a.label}.csv", index=False)
        cols = [c for c in cost_model.WEATHER_RISK_COLUMNS if c in risk]
        df = df.drop(columns=cols, errors="ignore").merge(
            risk[["combination", *cols]], on="combination", how="left")
    df.reindex(columns=COLUMNS).to_csv(csv_path, index=False)
    excel_path = out_dir / f"totaal_projectduren_{a.label}.xlsx"
    meta = {
        "label": f"{a.label}_{stamp}" + (" (interrupted)" if interrupted else ""),
        "table": str(Path(a.table).name), "start_date": start_date,
        "extra_starts": ", ".join(f"{d:%Y-%m-%d}" for d in extra),
        "exclude_same": not a.include_same_port, "only": bool(a.only),
        "metocean_period": period, "weather_notes": weather_notes,
        "capacity": capacity, "finished": dt.datetime.now(),
        "minutes": (time.perf_counter() - t0) / 60, "workers": workers,
    }
    write_total_excel(excel_path, df, ports, sites, meta)
    try:
        import plot_results
        fig_dir = plot_results.make_figures(excel_path)
    except Exception as e:
        fig_dir = f"not made ({type(e).__name__}: {e})"

    n_valid = int((df["valid"] == True).sum())
    print()
    print("=" * 70)
    print("DONE" + (" (interrupted)" if interrupted else ""))
    print("=" * 70)
    print(f"Runs         : {len(df)} ({n_valid} valid, "
          f"{int(df['error'].notna().sum()) if 'error' in df else 0} with an error)")
    print(f"Total table  : {excel_path.resolve()}")
    print(f"Figures      : {fig_dir}")
    print(f"Per run      : {(out_dir / 'runs').resolve()}")
    if n_valid:
        best = (df[df["valid"] == True]
                .sort_values(["total_installation_d", "combination"])
                .groupby("project_site").head(1))
        print("\nShortest valid run per project site:")
        for _, r in best.sort_values("project_site").iterrows():
            print(f"  {r['combination']}  {r['route']:34s} {cfg.whole_days(r['total_installation_d']):5d} d")
    return df, out_dir


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
