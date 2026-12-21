from pathlib import Path

import numpy as np

import config as cfg
import simulation

LEG_CRITERIA = {"d1": "sailing_LtoWS", "d2": "sailing_WStoIP", "d3": "sailing_IPtoSite"}
_RUN_LENGTHS = {}
_PERIOD = {}


def common_period():
    files = cfg.weather_files()
    key = tuple(sorted((k, str(v)) for k, v in files.items()))
    if key not in _PERIOD:
        idx = [simulation._load_metocean(f).index for f in files.values()
               if Path(f).exists()]
        _PERIOD[key] = ((max(i.min() for i in idx), min(i.max() for i in idx))
                        if idx else (None, None))
    return _PERIOD[key]


def _run_lengths(paths, criterion):
    paths = (paths,) if isinstance(paths, (str, Path)) else tuple(paths)
    start, end = common_period()
    key = (tuple(str(p) for p in paths), criterion, cfg.WW_LIMIT_FACTOR, start, end,
           repr(sorted(cfg.WEATHER_LIMITS[criterion].items())))
    if key not in _RUN_LENGTHS:
        ok, index = None, None
        for path in paths:
            df = simulation._with_limits(simulation._load_metocean(path))
            if start is not None and start < end:
                part = df.loc[start:end]
                df = part if len(part) else df
            flags = df[f"viol_{criterion}"]
            if index is None:
                index = flags.index
                good = flags.to_numpy() == 0
            else:
                good = flags.reindex(index, fill_value=1).to_numpy() == 0
            ok = good if ok is None else ok & good
        n = len(ok)
        idx = np.arange(n)
        next_bad = np.minimum.accumulate(np.where(ok, n, idx)[::-1])[::-1]
        _RUN_LENGTHS[key] = next_bad - idx
    return _RUN_LENGTHS[key]


def tow_start_share(path, criterion, distance_km):
    hours = distance_km / (cfg.VESSEL_SPEED_LOADED * 3.6)
    need = max(1, int(np.ceil(hours)))
    return float((_run_lengths(path, criterion) >= need).mean())


def route_shares(weather_mf, weather_ws, weather_site, d1_km, d2_km, d3_km):
    w = cfg.weather_file
    both = cfg.TOW_ARRIVAL_WEATHER
    shares = {
        "d1": tow_start_share((w(weather_mf), w(weather_ws)) if both else w(weather_mf),
                              LEG_CRITERIA["d1"], d1_km),
        "d2": tow_start_share(w(weather_ws), LEG_CRITERIA["d2"], d2_km),
        "d3": tow_start_share((w(weather_site, "site"), w(weather_ws)) if both
                              else w(weather_site, "site"), LEG_CRITERIA["d3"], d3_km),
    }
    return shares, min(shares, key=shares.get)


def columns_for(row):
    shares, leg = route_shares(row["weather_MF"], row["weather_WS"], row["weather_site"],
                               row["d1_km"], row["d2_km"], row["d3_km"])
    return {
        "tow_start_share_d1": round(shares["d1"], 4),
        "tow_start_share_d2": round(shares["d2"], 4),
        "tow_start_share_d3": round(shares["d3"], 4),
        "limiting_leg": leg,
        "limiting_share": round(shares[leg], 4),
    }
