"""Weather-station data pack quality-control checker.

Usage: python checker.py <pack_folder> [--diagnose]
Writes flags.csv in the current working directory.
"""
from dataclasses import dataclass
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


# ==============================================================================
# DATA STRUCTURES & THRESHOLD CONSTANTS
# ==============================================================================

@dataclass
class MaintenanceNote:
    """Single parsed volunteer maintenance log entry."""
    date: str  # YYYY-MM-DD
    station_id: str
    text: str


@dataclass
class DataPack:
    """In-memory container for all station metadata, time series, GPS, and notes."""
    pack_dir: str
    stations: pd.DataFrame
    data: Dict[str, pd.DataFrame]
    gps: Dict[str, pd.DataFrame]
    maintenance: List[MaintenanceNote]


@dataclass
class Event:
    """Single quality-control flag or candidate event."""
    station_id: str
    channel: str  # data column name, "all", or "metadata"
    start_utc: str  # YYYY-MM-DD HH:MM
    end_utc: str  # YYYY-MM-DD HH:MM
    issue: str  # a few words
    action: str  # exclude | correct | keep
    note: str  # ONE sentence of evidence with real numbers
    check_name: str = ""


DATA_COLUMNS = [
    "temp_c",
    "rh_pct",
    "pressure_hpa",
    "wind_kmh",
    "wind_dir_deg",
    "rain_mm",
    "ghi_wm2",
]

# Single configuration dictionary containing all thresholds and operational bounds.
# Category tags in comments: [physical limit], [data-derived], or [heuristic].
CONFIG = {
    "physical_limits": {
        "rh_pct": (0.0, 100.0),           # physical limit: saturation bounds 0%..100%
        "temp_c": (-60.0, 60.0),          # physical limit: terrestrial surface air temperature range (deg C)
        "pressure_hpa": (500.0, 1100.0),  # physical limit: surface station barometric range (up to ~3 km)
        "wind_kmh": (0.0, 300.0),         # physical limit: non-negative wind below extreme storm gusts
        "wind_dir_deg": (0.0, 360.0),     # physical limit: compass azimuth degrees
        "rain_mm": (0.0, 100.0),          # physical limit: non-negative 10-min rain below extreme cloudburst
        "ghi_wm2": (0.0, 1500.0),         # physical limit: solar irradiance bounded by zero and TOA+lensing
    },
    "spike_min_diff": {
        "temp_c": 20.0,                   # physical limit: >= 20 deg C jump in 10 min indicates error code
        "pressure_hpa": 15.0,             # physical limit: >= 15 hPa jump in 10 min indicates error code
        "rh_pct": 40.0,                   # physical limit: >= 40% jump in 10 min indicates error code
        "wind_kmh": 80.0,                 # physical limit: >= 80 km/h 10-min jump indicates error code
        "ghi_wm2": 600.0,                 # physical limit: >= 600 W/m2 single-step isolated jump indicates error code
    },
    "spike_sigma_mult": 10.0,             # data-derived: spike deviates by >= 10x local MAD from neighbors
    "spike_neighbor_sigma_max": 4.0,      # data-derived: immediate neighbors within 4x MAD confirm recovery
    "stuck_min_hours": 3.0,               # heuristic: >= 3 h of identical non-zero values indicates frozen sensor
    "step_min_delta": {"pressure_hpa": 3.0, "temp_c": 5.0, "rh_pct": 15.0},  # heuristic: minimum meaningful calibration step
    "step_snr_min": 5.0,                  # data-derived: step magnitude >= 5x daily diff MAD-noise
    "wind_scale_snr_min": 2.5,            # data-derived: log-ratio step >= 2.5x daily diff MAD-noise
    "wind_scale_bounds": (0.6, 1.6),      # heuristic: anemometer calibration factor outside 0.6..1.6
    "rain_dump_min_day_mm": 10.0,         # heuristic: daily local rain > 10 mm flagged when network is dry
    "rain_peer_dry_max_mm": 1.0,          # heuristic: peer daily median <= 1 mm defines dry regional day
    "rain_burst_min_mm": 5.0,             # heuristic: 10-min burst >= 5 mm isolates clog release dump
    "rain_undercount_peer_min_mm": 0.5,   # heuristic: prior days with peer median >= 0.5 mm identify undercount
    "rain_local_dry_max_mm": 0.1,         # heuristic: local daily rain <= 0.1 mm during clogged days
    "z_odd_threshold": 4.0,               # data-derived: anomaly MAD-z >= 4 isolates rare tail events
    "excursion_tail_z": 2.0,              # data-derived: multi-day excursion envelope anchored at 2 SD
    "peer_min_change_frac": 0.5,          # heuristic: peer median change must be same sign and >= 50% of station change
    "diff_noise_z_max": 3.0,              # data-derived: difference series median |z| <= 3 confirms peers tracked weather
    "diff_scale_floor_frac": 0.15,        # data-derived: floor peer-diff scale at 15% of channel MAD (identical-clone safety)
    "single_dev_z_min": 6.0,              # data-derived: single-station diff excursion/shift >= 6x MAD indicates fault
    "single_dev_min_readings": 6,         # heuristic: transient excursion >= 6 readings (1 hour at 10-min)
    "single_dev_scale_floor_frac": 0.35,  # data-derived: floor deviation scale at 35% of channel MAD against diurnal lag
    "single_dev_decluster_hours": 24,     # heuristic: >= 24 h separation between 24h diff shift alerts
    "diag_peer_noise_mult": 1.5,          # data-derived: diagnosis table peer match threshold (1.5x peer MAD)
    "peer_match_frac": 0.5,               # heuristic: >= 50% of unmasked stations required for regional event
    "peer_min_count": 2,                  # heuristic: at least 2 unmasked peers required for corroboration
    "keep_channels": ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh"],  # heuristic: limit keeps to synoptic channels (no GHI/rain)
    "keep_budget_days_per_event": 7,      # heuristic: limit on human attention keeping top ceil(n_days / 7) network weather events
    "event_cluster_hours": 12,            # heuristic: group candidates across stations & channels within +-12 h
    "event_note_max_stations": 6,         # heuristic: list at most 6 stations in keep-row note for readability
    "corr_min_periods": 100,              # data-derived: minimum overlapping timestamps for correlation
    "rolling_24h_min_periods": 120,       # heuristic: >= 20h coverage in 24h window avoids boundary aliasing
    "ghi_zero_frac_thresh": 0.35,         # physical limit: >35% exact zeros triggers daytime non-zero MAD fallback
    "merge_keep_gap_hours": 12,           # heuristic: decluster window (12 h) for repeated channel peaks
    "merge_fault_gap_hours": 2,           # heuristic: merge adjacent sensor faults within 2 h
    "peer_window_hours": 6,               # heuristic: +-6 h synoptic travel tolerance for peer comparison
    "gps_min_fixes": 5,                   # heuristic: minimum valid GPS fixes for median position/offset
    "gps_dist_km_max": 1.0,               # heuristic: > 1 km offset between GPS and stations.csv triggers metadata flag
    "gps_spread_deg_max": 0.05,           # physical limit: GPS coordinate std < 0.05 deg confirms stable position lock
    "gps_offset_min_sec": 120.0,          # heuristic: clock offset >= 120 s (2 min) flags logger clock error
    "solar_offset_min_h": 2.0,            # physical limit: solar noon >= 2 h shifted detects missing-GPS clock error
    "solar_bad_days_min": 7,              # heuristic: >= 7 shifted days confirms persistent solar noon offset
    "maint_window_days": 1,               # heuristic: attach volunteer log notes within +-1 day of fault
    "maint_whole_period_frac": 0.8,       # heuristic: suppress log notes on whole-period flags (>= 80% span)
}

OUTPUT_COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]


# ==============================================================================
# SHARED STATISTICAL & CHANGEPOINT HELPERS
# ==============================================================================

def _robust_scale(s: pd.Series, min_s: float = 0.1, zero_guard: bool = True) -> float:
    """Compute MAD-based dispersion, optionally guarding skewed/zero-inflated series."""
    s_clean = s.dropna()
    if len(s_clean) < 10:
        return min_s

    if zero_guard and len(s_clean) >= 20 and (s_clean.abs() < 1e-6).mean() > CONFIG["ghi_zero_frac_thresh"]:
        act = s_clean[s_clean.abs() >= 1e-6]
        if len(act) >= 20:
            s_clean = act

    med = float(s_clean.median())
    dev = (s_clean - med).abs()
    mad = float(dev.median())
    if mad == 0.0:
        nz = dev[dev > 0]
        mad = float(nz.median()) if not nz.empty else float(s_clean.std())

    mad_s = 1.4826 * mad
    if zero_guard and len(s_clean) >= 20:
        upper_s = float(s_clean.quantile(0.8413) - med)
        lower_s = float(med - s_clean.quantile(0.1587))
        return max(mad_s, (upper_s + lower_s) / 2.0, upper_s * 0.85, min_s)
    return max(mad_s, min_s)


def _decluster_peaks(
    scores: pd.Series, min_gap_hours: int, top_k: Optional[int] = None
) -> List[pd.Timestamp]:
    """Select peak timestamps separated by at least min_gap_hours ordered by magnitude."""
    ordered = scores.dropna().abs().sort_values(ascending=False)
    selected: List[pd.Timestamp] = []
    min_gap = pd.Timedelta(hours=min_gap_hours)
    for ts, _ in ordered.items():
        if all(abs(ts - prev) >= min_gap for prev in selected):
            selected.append(ts)
            if top_k is not None and len(selected) >= top_k:
                break
    return selected


def _find_best_l1_split(y: np.ndarray, min_seg: int) -> Optional[int]:
    """Return index maximizing two-segment L1 median fit improvement, or None."""
    n = len(y)
    if n < 2 * min_seg + 1:
        return None
    min_loss, best_k = float("inf"), None
    for k in range(min_seg, n - min_seg):
        loss = float(np.sum(np.abs(y[:k] - np.median(y[:k]))) + np.sum(np.abs(y[k:] - np.median(y[k:]))))
        if loss < min_loss:
            min_loss, best_k = loss, k
    return best_k


def _locate_changepoint_10m(
    series: pd.Series, coarse_agg: str = "median"
) -> Optional[Tuple[pd.Timestamp, float, float, float]]:
    """Find coarse 12h split, refine on a 30-min rolling median within +-12h, and walk back if 30+ min before start_utc already shifted."""
    resampled = series.resample("12h")
    d_res = (resampled.median() if coarse_agg == "median" else resampled.mean()).dropna()
    if len(d_res) < 24:
        return None

    y = d_res.to_numpy()
    best_k = _find_best_l1_split(y, min_seg=10)
    if best_k is None:
        return None

    m1 = float(np.median(y[:best_k]))
    m2 = float(np.median(y[best_k:]))
    diffs = np.diff(y)
    mad_diff = float(np.median(np.abs(diffs - np.median(diffs))))
    noise = max(1.4826 * mad_diff, 0.05)
    snr = abs(m2 - m1) / noise

    coarse_ts = d_res.index[best_k]
    sub_10m = series.loc[coarse_ts - pd.Timedelta(hours=12):coarse_ts + pd.Timedelta(hours=12)].dropna()
    best_step_ts = coarse_ts
    if len(sub_10m) >= 20:
        roll30 = sub_10m.rolling(3, center=True, min_periods=1).median()
        best_10k = _find_best_l1_split(roll30.to_numpy(), min_seg=5)
        if best_10k is not None:
            best_step_ts = sub_10m.index[best_10k]

    # Verify the 3 hours prior to start_utc: walk back while >= 30 min immediately before is already at new level
    while True:
        pre_s = series.loc[:best_step_ts - pd.Timedelta(minutes=1)].dropna()
        post_s = series.loc[best_step_ts:].dropna()
        if pre_s.empty or post_s.empty:
            break
        m_pre, m_post = float(np.median(pre_s)), float(np.median(post_s))
        prior_3h = pre_s.loc[best_step_ts - pd.Timedelta(hours=3):]
        if len(prior_3h) < 3:
            break
        r30_prior = prior_3h.rolling(3, center=True, min_periods=3).median().dropna()
        if r30_prior.empty:
            break
        closer_post = (r30_prior - m_post).abs() < (r30_prior - m_pre).abs()
        # Require >= 30 min (at least 3 readings at end of prior_3h) already at new level
        if not closer_post.iloc[-1]:
            break
        walk_idx = None
        for idx in range(len(closer_post) - 1, -1, -1):
            if closer_post.iloc[idx]:
                walk_idx = closer_post.index[idx]
            else:
                break
        if walk_idx is not None and walk_idx < best_step_ts:
            best_step_ts = walk_idx
        else:
            break

    return best_step_ts, snr, m1, m2


# ==============================================================================
# LOAD
# ==============================================================================

def parse_nmea_coord(val_str: str, hemi: str) -> Optional[float]:
    """Convert NMEA ddmm.mmmm coordinate to decimal degrees."""
    if not val_str or not hemi:
        return None
    try:
        v = float(val_str)
        deg = int(v // 100)
        minutes = v - (deg * 100)
        dec = deg + (minutes / 60.0)
        if hemi.upper() in ("S", "W"):
            dec = -dec
        return dec
    except (ValueError, TypeError):
        return None


def load_gps_file(filepath: str) -> pd.DataFrame:
    """Parse $GPRMC and $GPGGA records from an NMEA file."""
    records = []
    if not os.path.exists(filepath):
        return pd.DataFrame(columns=["logger_ts", "gps_ts", "status", "lat", "lon", "offset_sec"])

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            logger_ts_str, _, sentence = line.partition(",")
            sentence = sentence.strip()
            if not sentence.startswith("$"):
                continue

            parts = sentence.split("*")[0].split(",")
            sent_type = parts[0]

            if sent_type == "$GPRMC":
                if len(parts) < 10:
                    continue
                time_str, status = parts[1], parts[2]
                lat = parse_nmea_coord(parts[3], parts[4]) if status == "A" else np.nan
                lon = parse_nmea_coord(parts[5], parts[6]) if status == "A" else np.nan
                date_str = parts[9]

                gps_ts = pd.NaT
                if status == "A" and len(date_str) == 6 and len(time_str) >= 6:
                    gps_ts = pd.to_datetime(date_str + time_str[:6], format="%d%m%y%H%M%S", errors="coerce")

                log_ts = pd.to_datetime(logger_ts_str, errors="coerce")
                offset_sec = (log_ts - gps_ts).total_seconds() if (pd.notna(log_ts) and pd.notna(gps_ts)) else np.nan
                records.append({
                    "logger_ts": log_ts,
                    "gps_ts": gps_ts,
                    "status": status,
                    "lat": lat,
                    "lon": lon,
                    "offset_sec": offset_sec,
                    "sentence": "$GPRMC",
                })
            elif sent_type == "$GPGGA":
                if len(parts) < 10:
                    continue
                status = "A" if parts[6] not in ("", "0") else "V"
                lat = parse_nmea_coord(parts[2], parts[3]) if status == "A" else np.nan
                lon = parse_nmea_coord(parts[4], parts[5]) if status == "A" else np.nan
                altitude = float(parts[9]) if parts[9] else np.nan
                log_ts = pd.to_datetime(logger_ts_str, errors="coerce")
                records.append({
                    "logger_ts": log_ts,
                    "gps_ts": pd.NaT,
                    "status": status,
                    "lat": lat,
                    "lon": lon,
                    "offset_sec": np.nan,
                    "altitude": altitude,
                    "sentence": "$GPGGA",
                })

    if not records:
        return pd.DataFrame(columns=["logger_ts", "gps_ts", "status", "lat", "lon", "offset_sec"])
    return pd.DataFrame(records)


def load_maintenance_log(filepath: str) -> List[MaintenanceNote]:
    """Parse maintenance log markdown lines starting with YYYY-MM-DD Sxx text."""
    notes: List[MaintenanceNote] = []
    if not os.path.exists(filepath):
        return notes

    pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+([A-Za-z0-9_-]+)\s+(.*)$")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.match(line.strip())
            if m:
                notes.append(MaintenanceNote(date=m.group(1), station_id=m.group(2), text=m.group(3).strip()))
    return notes


def load_pack(pack_dir: str) -> DataPack:
    """Load an entire weather station data pack and validate required files exist."""
    if not os.path.isdir(pack_dir):
        raise FileNotFoundError(f"Pack folder does not exist or is not a directory: {pack_dir}")

    stations_path = os.path.join(pack_dir, "stations.csv")
    if not os.path.isfile(stations_path):
        raise FileNotFoundError(f"Missing required stations.csv in pack folder: {pack_dir}")

    data_dir = os.path.join(pack_dir, "data")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Missing required data/ folder in pack folder: {pack_dir}")

    stations = pd.read_csv(stations_path)
    stations["station_id"] = stations["station_id"].astype(str)
    stations = stations.set_index("station_id", drop=False)

    data = {}
    for st_id in stations["station_id"]:
        st_file = os.path.join(data_dir, f"{st_id}.csv")
        if os.path.isfile(st_file):
            df = pd.read_csv(st_file)
            df["ts"] = pd.to_datetime(df["timestamp_utc"], errors="coerce")
            data[st_id] = df
        else:
            raise FileNotFoundError(f"Missing required station data CSV: {st_file}")

    gps = {}
    gps_dir = os.path.join(pack_dir, "gps")
    for st_id in stations["station_id"]:
        gps[st_id] = load_gps_file(os.path.join(gps_dir, f"{st_id}.nmea"))

    maintenance = load_maintenance_log(os.path.join(pack_dir, "maintenance_log.md"))
    return DataPack(pack_dir=pack_dir, stations=stations, data=data, gps=gps, maintenance=maintenance)


# ==============================================================================
# CHECKS
# ==============================================================================

def check_timestamps(pack: DataPack) -> List[Event]:
    """Check 1: Detect backwards timestamp jumps, missing reading gaps, and duplicate timestamps."""
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty or "timestamp_utc" not in df.columns:
            continue

        interval_min = float(pack.stations.loc[st_id, "logger_interval_min"])
        expected_step = pd.Timedelta(minutes=interval_min)
        avail_cols = [c for c in DATA_COLUMNS if c in df.columns]

        # 1. Duplicate timestamps
        dup_copy_mask = df.duplicated(subset=["timestamp_utc"], keep="first")
        if dup_copy_mask.any():
            dup_indices = df.index[dup_copy_mask].tolist()
            blocks = []
            curr_block = [dup_indices[0]]
            for idx in dup_indices[1:]:
                if idx == curr_block[-1] + 1:
                    curr_block.append(idx)
                else:
                    blocks.append(curr_block)
                    curr_block = [idx]
            blocks.append(curr_block)

            for blk in blocks:
                blk_df = df.loc[blk]
                start_ts = blk_df["timestamp_utc"].iloc[0]
                end_ts = blk_df["timestamp_utc"].iloc[-1]
                n_rows = len(blk)

                all_identical = True
                for idx in blk:
                    ts_val = df.loc[idx, "timestamp_utc"]
                    first_idx = df[df["timestamp_utc"] == ts_val].index[0]
                    if not df.loc[first_idx, avail_cols].equals(df.loc[idx, avail_cols]):
                        all_identical = False
                        break

                if all_identical:
                    events.append(Event(
                        station_id=st_id, channel="all", start_utc=str(start_ts), end_utc=str(end_ts),
                        issue="duplicate timestamps", action="correct",
                        note=f"{n_rows} duplicate readings with identical values from {start_ts} to {end_ts}; drop the duplicate copy.",
                        check_name="timestamps_duplicate"
                    ))
                else:
                    events.append(Event(
                        station_id=st_id, channel="all", start_utc=str(start_ts), end_utc=str(end_ts),
                        issue="conflicting duplicate timestamps", action="exclude",
                        note=f"{n_rows} duplicate readings with conflicting values from {start_ts} to {end_ts}; exclude conflicting records.",
                        check_name="timestamps_duplicate_conflicting"
                    ))

        # 2. Backwards jumps and data gaps
        d = df["ts"].diff()
        for idx in df.index[d < pd.Timedelta(0)].tolist():
            if dup_copy_mask.loc[idx]:
                continue
            prev_ts, curr_ts = df.loc[idx - 1, "timestamp_utc"], df.loc[idx, "timestamp_utc"]
            jump_min = (df.loc[idx - 1, "ts"] - df.loc[idx, "ts"]).total_seconds() / 60.0
            events.append(Event(
                station_id=st_id, channel="all", start_utc=str(prev_ts), end_utc=str(curr_ts),
                issue="backwards timestamp jump", action="exclude",
                note=f"Timestamp jumps backwards by {jump_min:.1f} minutes from {prev_ts} to {curr_ts}.",
                check_name="timestamps_backwards"
            ))

        for idx in df.index[d > expected_step].tolist():
            prev_ts, curr_ts = df.loc[idx - 1, "timestamp_utc"], df.loc[idx, "timestamp_utc"]
            delta = df.loc[idx, "ts"] - df.loc[idx - 1, "ts"]
            gap_hours = delta.total_seconds() / 3600.0
            missing = int(delta.total_seconds() // (interval_min * 60)) - 1
            events.append(Event(
                station_id=st_id, channel="all", start_utc=str(prev_ts), end_utc=str(curr_ts),
                issue="data gap", action="exclude",
                note=f"Data gap of {gap_hours:.1f} hours ({missing} missing readings at {interval_min:.0f} min interval) between {prev_ts} and {curr_ts}.",
                check_name="timestamps_gap"
            ))

    return events


def check_impossible_and_spikes(pack: DataPack) -> List[Event]:
    """Check 2: Flag physical-limit violations and isolated single-sample error-code spikes."""
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty:
            continue

        for col in DATA_COLUMNS:
            if col not in df.columns:
                continue
            vals = df[col].to_numpy(dtype=float)
            n = len(vals)
            if n < 7:
                continue

            flagged_indices = set()
            if col in CONFIG["physical_limits"]:
                low, high = CONFIG["physical_limits"][col]
                bad_mask = (vals < low) | (vals > high)
                if bad_mask.any():
                    bad_indices = np.where(bad_mask)[0]
                    intervals = []
                    curr_start, curr_end = bad_indices[0], bad_indices[0]
                    for idx in bad_indices[1:]:
                        if idx <= curr_end + 12:  # Merge close violations within 2 h
                            curr_end = idx
                        else:
                            intervals.append((curr_start, curr_end))
                            curr_start, curr_end = idx, idx
                    intervals.append((curr_start, curr_end))

                    for s_idx, e_idx in intervals:
                        sub_slice = vals[s_idx:e_idx + 1]
                        viol_mask = (sub_slice < low) | (sub_slice > high)
                        cnt = int(np.sum(viol_mask))
                        v_min = float(np.nanmin(sub_slice[viol_mask]))
                        v_max = float(np.nanmax(sub_slice[viol_mask]))
                        flagged_indices.update(range(s_idx, e_idx + 1))
                        noun = "reading" if cnt == 1 else "readings"
                        events.append(Event(
                            station_id=st_id, channel=col,
                            start_utc=str(df.iloc[s_idx]["timestamp_utc"]),
                            end_utc=str(df.iloc[e_idx]["timestamp_utc"]),
                            issue="physical limit exceeded", action="exclude",
                            note=f"{cnt} {noun} outside physical limits [{low:.0f}, {high:.0f}] (min {v_min:.1f}, max {v_max:.1f}); exclude invalid sensor readings.",
                            check_name="physical_limit"
                        ))

            if col in CONFIG["spike_min_diff"]:
                min_diff = CONFIG["spike_min_diff"][col]
                for i in range(3, n - 3):
                    if i in flagged_indices:
                        continue
                    surr = np.concatenate([vals[i - 3:i], vals[i + 1:i + 4]])
                    if np.isnan(surr).any() or np.isnan(vals[i]):
                        continue
                    med = float(np.median(surr))
                    mad = float(np.median(np.abs(surr - med)))
                    sigma = max(1.4826 * mad, 0.1)
                    diff = abs(vals[i] - med)

                    if diff >= min_diff and diff > CONFIG["spike_sigma_mult"] * sigma:
                        if abs(vals[i - 1] - med) < CONFIG["spike_neighbor_sigma_max"] * sigma and abs(vals[i + 1] - med) < CONFIG["spike_neighbor_sigma_max"] * sigma:
                            ts_str = str(df.iloc[i]["timestamp_utc"])
                            flagged_indices.add(i)
                            events.append(Event(
                                station_id=st_id, channel=col, start_utc=ts_str, end_utc=ts_str,
                                issue="isolated spike", action="exclude",
                                note=f"Isolated sensor spike of {vals[i]:.1f} deviates by {diff:.1f} from local median {med:.1f} (MAD {mad:.2f}); exclude reading.",
                                check_name="isolated_spike"
                            ))

    return events


def check_stuck_sensors(pack: DataPack) -> List[Event]:
    """Check 3: Detect long non-zero constant-value sensor freezes (>= 3 h), skipping rain_mm."""
    events: List[Event] = []

    for st_id, df in pack.data.items():
        if df.empty:
            continue

        interval_min = float(pack.stations.loc[st_id, "logger_interval_min"])
        min_count = max(4, int(np.ceil(CONFIG["stuck_min_hours"] * 60.0 / interval_min)))

        for col in DATA_COLUMNS:
            if col == "rain_mm" or col not in df.columns:
                continue

            vals = df[col]
            same = (vals == vals.shift(1)) & (vals != 0) & (pd.notna(vals))
            grp = (~same).cumsum()
            runs = same.groupby(grp).sum()

            for g, count in runs[runs >= min_count - 1].items():
                idx = df.index[grp == g]
                n = count + 1
                stuck_val = float(vals.loc[idx[0]])
                duration_h = n * interval_min / 60.0
                events.append(Event(
                    station_id=st_id, channel=col,
                    start_utc=str(df.loc[idx[0], "timestamp_utc"]),
                    end_utc=str(df.loc[idx[-1], "timestamp_utc"]),
                    issue="stuck sensor", action="exclude",
                    note=f"{n} consecutive identical readings of {stuck_val:.1f} ({duration_h:.1f} h) with zero variance; exclude stuck sensor readings.",
                    check_name="stuck_sensor"
                ))

    return events


def check_step_scale_changes(pack: DataPack) -> List[Event]:
    """Check 5: Detect persistent step or wind scale changes relative to correlated peers at 10-min precision."""
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    # 1. Additive step changes (pressure_hpa, temp_c, rh_pct)
    for ch in ["pressure_hpa", "temp_c", "rh_pct"]:
        series_dict = {
            s: pack.data[s].drop_duplicates("ts").set_index("ts")[ch]
            for s in stations if pack.data.get(s) is not None and not pack.data[s].empty and ch in pack.data[s].columns
        }
        if len(series_dict) < 3:
            continue
        wide = pd.DataFrame(series_dict)

        for s in stations:
            if s not in wide.columns:
                continue
            top_peers = wide.corr(min_periods=CONFIG["corr_min_periods"])[s].drop(s).dropna().sort_values(ascending=False).head(3).index.tolist()
            if not top_peers:
                continue

            diff = wide[s] - wide[top_peers].median(axis=1)
            cp = _locate_changepoint_10m(diff, coarse_agg="median")
            if cp is None:
                continue
            best_step_ts, snr, m1, m2 = cp
            delta = m2 - m1

            if snr >= CONFIG["step_snr_min"] and abs(delta) >= CONFIG["step_min_delta"][ch]:
                last_ts = str(pack.data[s]["timestamp_utc"].iloc[-1])
                start_str = best_step_ts.strftime("%Y-%m-%d %H:%M")
                m_pre = float(np.median(diff.loc[:best_step_ts].dropna()))
                m_post = float(np.median(diff.loc[best_step_ts:].dropna()))
                delta_recomp = m_post - m_pre

                events.append(Event(
                    station_id=s, channel=ch, start_utc=start_str, end_utc=last_ts,
                    issue="step change", action="correct",
                    note=f"Persistent {ch} step of {delta_recomp:+.2f} relative to peers (SNR {snr:.1f}); subtract {delta_recomp:+.2f} from {ch} from {start_str} to {last_ts}.",
                    check_name="step_change"
                ))

    # 2. Wind speed multiplicative scale change (log ratio)
    series_dict_w = {
        s: pack.data[s].drop_duplicates("ts").set_index("ts")["wind_kmh"]
        for s in stations if pack.data.get(s) is not None and not pack.data[s].empty and "wind_kmh" in pack.data[s].columns
    }
    if len(series_dict_w) >= 3:
        wide_w = pd.DataFrame(series_dict_w)
        for s in stations:
            if s not in wide_w.columns:
                continue
            top_peers = wide_w.corr(min_periods=CONFIG["corr_min_periods"])[s].drop(s).dropna().sort_values(ascending=False).head(3).index.tolist()
            if not top_peers:
                continue

            p_med = wide_w[top_peers].median(axis=1)
            valid = (wide_w[s] > 1.0) & (p_med > 1.0)
            log_r = np.log(wide_w.loc[valid, s] / p_med[valid])
            cp = _locate_changepoint_10m(log_r, coarse_agg="median")
            if cp is None:
                continue
            best_step_ts, snr, m1, m2 = cp
            scale = float(np.exp(m2) / np.exp(m1))

            if snr >= CONFIG["wind_scale_snr_min"] and (scale < CONFIG["wind_scale_bounds"][0] or scale > CONFIG["wind_scale_bounds"][1]):
                last_ts = str(pack.data[s]["timestamp_utc"].iloc[-1])
                start_str = best_step_ts.strftime("%Y-%m-%d %H:%M")
                log_pre = float(np.median(log_r.loc[:best_step_ts].dropna()))
                log_post = float(np.median(log_r.loc[best_step_ts:].dropna()))
                scale_recomp = float(np.exp(log_post) / np.exp(log_pre))
                mult_factor = 1.0 / scale_recomp

                events.append(Event(
                    station_id=s, channel="wind_kmh", start_utc=start_str, end_utc=last_ts,
                    issue="scale change", action="correct",
                    note=f"Persistent wind speed scale drop by factor of {scale_recomp:.2f} relative to peers; multiply wind_kmh by {mult_factor:.2f} from {start_str} to {last_ts}.",
                    check_name="scale_change"
                ))

    return events


def check_peer_comparison(pack: DataPack) -> List[Event]:
    """Check 4: Compare daily rain totals against peers to flag clog dumps and preceding undercounts."""
    events: List[Event] = []
    stations = list(pack.stations.index)
    if len(stations) < 3:
        return events

    rain_series = {
        s: pack.data[s].drop_duplicates("ts").set_index("ts")["rain_mm"]
        for s in stations if pack.data.get(s) is not None and not pack.data[s].empty and "rain_mm" in pack.data[s].columns
    }
    if len(rain_series) < 3:
        return events

    wide_rain = pd.DataFrame(rain_series)
    daily_rain = wide_rain.resample("1D").sum()

    for s in stations:
        if s not in wide_rain.columns:
            continue
        peers = [p for p in stations if p != s and p in wide_rain.columns]
        peer_daily = daily_rain[peers].median(axis=1)

        for dt in daily_rain.index:
            if daily_rain.loc[dt, s] <= CONFIG["rain_dump_min_day_mm"] or peer_daily.loc[dt] > CONFIG["rain_peer_dry_max_mm"]:
                continue
            day_sub = wide_rain.loc[str(dt.date()), s]
            dump_indices = day_sub[day_sub >= CONFIG["rain_burst_min_mm"]].index
            if len(dump_indices) == 0:
                continue

            end_ts = dump_indices[-1]
            dump_total = float(day_sub.loc[dump_indices[0]:end_ts].sum())

            curr_idx = list(daily_rain.index).index(dt)
            start_day = dt
            for k in range(curr_idx - 1, -1, -1):
                prev_d = daily_rain.index[k]
                if peer_daily.loc[prev_d] >= CONFIG["rain_undercount_peer_min_mm"] and daily_rain.loc[prev_d, s] <= CONFIG["rain_local_dry_max_mm"]:
                    start_day = prev_d
                else:
                    break

            peer_10m = wide_rain.loc[str(start_day.date()):, peers].sum(axis=1)
            rain_pts = peer_10m[peer_10m > 0]
            start_ts = rain_pts.index[0] if not rain_pts.empty else dump_indices[0]

            peer_totals = {p: float(wide_rain.loc[start_ts:end_ts, p].sum()) for p in peers}
            p_med = float(np.median(list(peer_totals.values())))
            p_min, p_max = float(np.min(list(peer_totals.values()))), float(np.max(list(peer_totals.values())))
            p_str = ", ".join(f"{p}: {tot:.1f} mm" for p, tot in sorted(peer_totals.items(), key=lambda x: x[1], reverse=True)[:3])

            events.append(Event(
                station_id=s, channel="rain_mm",
                start_utc=start_ts.strftime("%Y-%m-%d %H:%M"),
                end_utc=end_ts.strftime("%Y-%m-%d %H:%M"),
                issue="rain gauge clog and undercount", action="exclude",
                note=f"Rain gauge recorded 0.0 mm while peers recorded rain (median {p_med:.1f} mm, range {p_min:.1f} to {p_max:.1f} mm, top: {p_str}), followed by a {dump_total:.1f} mm trapped water dump; exclude clogged period.",
                check_name="rain_clog_dump"
            ))

    return events


def _build_masked_anomalies(
    pack: DataPack, base_events: List[Event], channels: List[str]
) -> Dict[str, pd.DataFrame]:
    """Build 10-min daily-cycle-removed anomaly DataFrames masking all already-flagged fault intervals."""
    stations = sorted(list(pack.stations.index))
    anom_wide: Dict[str, pd.DataFrame] = {}

    for ch in channels:
        anom_dict = {}
        for st in stations:
            df = pack.data.get(st)
            if df is None or df.empty or ch not in df.columns:
                continue
            ser = df.drop_duplicates("ts").set_index("ts")[ch].astype(float).sort_index().resample("10min").mean()

            for ev in base_events:
                if ev.station_id != st or ev.channel == "metadata" or ev.issue == "duplicate timestamps":
                    continue
                if ev.channel == ch or ev.channel == "all":
                    s_t = pd.to_datetime(ev.start_utc, errors="coerce")
                    e_t = pd.to_datetime(ev.end_utc, errors="coerce")
                    if pd.notna(s_t) and pd.notna(e_t):
                        ser.loc[s_t:e_t] = np.nan

            anom_dict[st] = ser - ser.groupby(ser.index.time).transform("median")

        if len(anom_dict) >= 3:
            anom_wide[ch] = pd.DataFrame(anom_dict)

    return anom_wide


def check_anomalies_with_peer_test(pack: DataPack, base_events: List[Event]) -> List[Event]:
    """Check 4b: Detect anomaly events (|z| >= 4), test against unmasked peers (50% change & diff z <= 3),
    cluster corroborated network events across stations & channels (+-12 h), and emit top ceil(n_days/7) keep rows.
    """
    events: List[Event] = []
    stations = sorted(list(pack.stations.index))
    if len(stations) < 3:
        return events

    anom_wide = _build_masked_anomalies(pack, base_events, CONFIG["keep_channels"])
    if not anom_wide:
        return events

    sample_df = next(iter(anom_wide.values()))
    n_days = max(1.0, (sample_df.index[-1] - sample_df.index[0]).total_seconds() / 86400.0)
    keep_budget = max(1, math.ceil(n_days / CONFIG["keep_budget_days_per_event"]))

    weather_cands: List[dict] = []

    for ch, df_a in anom_wide.items():
        corr_a = df_a.corr(min_periods=CONFIG["corr_min_periods"])
        ch_med_scale = float(np.median([_robust_scale(df_a[st], 0.1, True) for st in df_a.columns]))

        sig_fast = df_a - df_a.shift(18)
        pre24 = df_a.rolling("24h", min_periods=CONFIG["rolling_24h_min_periods"]).mean()
        post24 = df_a[::-1].rolling("24h", min_periods=CONFIG["rolling_24h_min_periods"]).mean()[::-1]
        sig_shift = post24 - pre24

        for det_name, sig_df in [("fast_3h", sig_fast), ("shift_24h", sig_shift), ("excursion_24h", pre24)]:
            for st in stations:
                if st not in sig_df.columns:
                    continue
                s = sig_df[st].dropna()
                if s.empty:
                    continue
                med, sc = float(s.median()), _robust_scale(s, min_s=0.1, zero_guard=True)
                z = (s - med) / sc
                hits = z[z.abs() >= CONFIG["z_odd_threshold"]]
                if hits.empty:
                    continue

                peers = corr_a[st].drop(st).dropna().sort_values(ascending=False).index.tolist()
                if not peers:
                    continue
                diff_a = df_a[st] - df_a[peers].median(axis=1)
                d_med = float(diff_a.dropna().median()) if not diff_a.dropna().empty else 0.0
                d_sc = max(_robust_scale(diff_a, min_s=0.1, zero_guard=True), CONFIG["diff_scale_floor_frac"] * ch_med_scale)
                dz = (diff_a - d_med) / d_sc

                for ts in _decluster_peaks(hits, min_gap_hours=CONFIG["merge_keep_gap_hours"]):
                    zval, val_a = float(z.loc[ts]), float(s.loc[ts])
                    sign = 1.0 if zval > 0 else -1.0

                    if det_name == "fast_3h":
                        s_t, e_t = ts - pd.Timedelta(hours=3), ts
                    elif det_name == "shift_24h":
                        s_t, e_t = ts - pd.Timedelta(hours=12), ts + pd.Timedelta(hours=12)
                    else:
                        same = z[(sign * z) >= CONFIG["excursion_tail_z"]]
                        grp = (same.index.to_series().diff() > pd.Timedelta(hours=2)).cumsum()
                        blk = same.index[grp == grp.loc[ts]]
                        s_t, e_t = blk[0], blk[-1]

                    # Peer test: (a) median peer change >= 50% of station's change (same sign)
                    p_changes = []
                    for p in peers:
                        pw = sig_df[p].loc[ts - pd.Timedelta(hours=CONFIG["peer_window_hours"]):ts + pd.Timedelta(hours=CONFIG["peer_window_hours"])].dropna()
                        if not pw.empty:
                            p_changes.append(float(pw.max() if sign > 0 else pw.min()))
                    med_p = float(np.median(p_changes)) if p_changes else 0.0
                    cond_a = len(p_changes) >= max(CONFIG["peer_min_count"], len(peers) // 2) and (sign * med_p >= CONFIG["peer_min_change_frac"] * abs(val_a))

                    # Peer test: (b) difference series stays within its own noise (robust z <= 3)
                    dw = dz.loc[s_t:e_t].dropna().abs()
                    med_dz = float(dw.median()) if not dw.empty else 999.0
                    cond_b = med_dz <= CONFIG["diff_noise_z_max"]

                    if cond_a and cond_b:
                        weather_cands.append({
                            "st": st, "ch": ch, "det": det_name, "ts": ts,
                            "s_t": s_t, "e_t": e_t, "val": val_a, "z": zval,
                        })
                    elif not cond_a and not cond_b:
                        # Uncorroborated station anomaly fault -> exclude
                        s_str, e_str = s_t.strftime("%Y-%m-%d %H:%M"), e_t.strftime("%Y-%m-%d %H:%M")
                        events.append(Event(
                            station_id=st, channel=ch, start_utc=s_str, end_utc=e_str,
                            issue=f"uncorroborated {ch} anomaly", action="exclude",
                            note=f"{ch} change of {val_a:+.2f} (z={zval:+.1f}) fails peer test (peer median {med_p:+.2f}, diff z={med_dz:.1f}); exclude faulty interval.",
                            check_name=f"anomaly_{det_name}_fault"
                        ))

    # Cluster corroborated weather candidates across stations AND channels within +-12 h into ONE network event
    weather_cands.sort(key=lambda x: x["ts"])
    clusters: List[dict] = []
    for cand in weather_cands:
        placed = False
        for cl in clusters:
            if abs((cand["ts"] - cl["center"]).total_seconds()) <= CONFIG["event_cluster_hours"] * 3600:
                cl["items"].append(cand)
                cl["center"] = pd.Timestamp(np.mean([x["ts"].value for x in cl["items"]]))
                placed = True
                break
        if not placed:
            clusters.append({"center": cand["ts"], "items": [cand]})

    ranked_events = []
    for cl in clusters:
        items = cl["items"]
        involved_chs = sorted(list({x["ch"] for x in items}))
        unmasked_set = set()
        for ch in involved_chs:
            win = anom_wide[ch].loc[cl["center"] - pd.Timedelta(hours=CONFIG["event_cluster_hours"]):cl["center"] + pd.Timedelta(hours=CONFIG["event_cluster_hours"])]
            for st in win.columns:
                if win[st].notna().any():
                    unmasked_set.add(st)

        # Keep best candidate per station inside this network event (requires station |z| >= 4 already guaranteed above)
        per_st_best: Dict[str, dict] = {}
        for x in items:
            if x["st"] not in per_st_best or abs(x["z"]) > abs(per_st_best[x["st"]]["z"]):
                per_st_best[x["st"]] = x

        n_involved = len(per_st_best)
        n_unmasked = max(len(unmasked_set), n_involved)
        if n_involved < max(CONFIG["peer_min_count"], n_unmasked * CONFIG["peer_match_frac"]):
            continue

        med_z = float(np.median([abs(v["z"]) for v in per_st_best.values()]))
        score = n_involved * med_z
        top_st = max(per_st_best.values(), key=lambda x: abs(x["z"]))["st"]
        ev_ch = involved_chs[0] if len(involved_chs) == 1 else "all"
        ev_s = min(x["s_t"] for x in items).strftime("%Y-%m-%d %H:%M")
        ev_e = max(x["e_t"] for x in items).strftime("%Y-%m-%d %H:%M")

        top_items = sorted(per_st_best.values(), key=lambda x: abs(x["z"]), reverse=True)[:CONFIG["event_note_max_stations"]]
        st_str = ", ".join(f"{it['st']} ({it['ch']} {it['val']:+.1f}, z={it['z']:+.1f})" for it in top_items)
        ch_label = involved_chs[0] if len(involved_chs) == 1 else ", ".join(involved_chs)
        note = f"Regional weather event across {ch_label} confirmed by {n_involved} of {n_unmasked} unmasked stations (median |z|={med_z:.1f}: {st_str})."

        ranked_events.append((score, Event(
            station_id=top_st, channel=ev_ch, start_utc=ev_s, end_utc=ev_e,
            issue="regional weather event", action="keep", note=note,
            check_name="network_weather_event"
        )))

    ranked_events.sort(reverse=True, key=lambda x: x[0])
    for _, keep_ev in ranked_events[:keep_budget]:
        events.append(keep_ev)

    return events


def check_single_station_deviations(pack: DataPack, existing_events: List[Event]) -> List[Event]:
    """Check 4c: Detect transient (>= 1 h) or 24 h shifted excursions (robust z >= 6) in
    station-minus-peer-median anomaly differences not already flagged by other checks.
    """
    events: List[Event] = []
    stations = sorted(list(pack.stations.index))
    if len(stations) < 3:
        return events

    anom_wide = _build_masked_anomalies(pack, existing_events, CONFIG["keep_channels"])
    if not anom_wide:
        return events

    for ch, df_a in anom_wide.items():
        ch_med_scale = float(np.median([_robust_scale(df_a[st], 0.1, True) for st in df_a.columns]))

        for st in stations:
            if st not in df_a.columns:
                continue
            peers = [p for p in stations if p != st and p in df_a.columns]
            if len(peers) < CONFIG["peer_min_count"]:
                continue

            peer_med_a = df_a[peers].median(axis=1)
            diff_a = df_a[st] - peer_med_a
            s_clean = diff_a.dropna()
            if s_clean.empty:
                continue

            d_med = float(s_clean.median())
            d_sc = max(_robust_scale(diff_a, min_s=0.1, zero_guard=True), CONFIG["single_dev_scale_floor_frac"] * ch_med_scale)
            dz = (diff_a - d_med) / d_sc

            # Collect already-flagged intervals for this station/channel to avoid duplicate excludes
            already_flagged = [
                (pd.to_datetime(e.start_utc, errors="coerce"), pd.to_datetime(e.end_utc, errors="coerce"))
                for e in existing_events
                if e.station_id == st and e.action != "keep" and e.channel in (ch, "all")
            ]

            # 1. Transient excursions >= 6 SD lasting >= 1 hour (6 x 10-min intervals)
            exc = dz.abs() >= CONFIG["single_dev_z_min"]
            grp = (~exc).cumsum()
            for g, cnt in exc.groupby(grp).sum().items():
                if cnt < CONFIG["single_dev_min_readings"]:
                    continue
                idx = dz.index[grp == g]
                s_t, e_t = idx[0], idx[-1]
                if any(pd.notna(fs) and pd.notna(fe) and s_t <= fe and e_t >= fs for fs, fe in already_flagged):
                    continue

                max_z = float(dz.loc[idx].abs().max())
                st_mean = float(df_a.loc[idx, st].mean())
                peer_vals = [f"{p}: {float(df_a.loc[idx, p].mean()):+.1f}" for p in peers[:3] if not df_a.loc[idx, p].dropna().empty]
                peer_str = ", ".join(peer_vals)
                events.append(Event(
                    station_id=st, channel=ch,
                    start_utc=s_t.strftime("%Y-%m-%d %H:%M"),
                    end_utc=e_t.strftime("%Y-%m-%d %H:%M"),
                    issue=f"single-station {ch} excursion", action="exclude",
                    note=f"Station anomaly averaged {st_mean:+.1f} (diff z={max_z:.1f}) while peers did not move ({peer_str}); exclude deviant readings.",
                    check_name="single_station_excursion"
                ))

            # 2. Large shift in 24h mean of difference series (>= 6 SD)
            pre_d = diff_a.rolling("24h", min_periods=CONFIG["rolling_24h_min_periods"]).mean()
            post_d = diff_a[::-1].rolling("24h", min_periods=CONFIG["rolling_24h_min_periods"]).mean()[::-1]
            sh_d = post_d - pre_d
            if not sh_d.dropna().empty:
                sh_sc = max(_robust_scale(sh_d, min_s=0.1, zero_guard=True), CONFIG["single_dev_scale_floor_frac"] * ch_med_scale)
                sh_z = (sh_d - sh_d.median()) / sh_sc
                for ts in _decluster_peaks(sh_z[sh_z.abs() >= CONFIG["single_dev_z_min"]], min_gap_hours=CONFIG["single_dev_decluster_hours"]):
                    s_t, e_t = ts - pd.Timedelta(hours=12), ts + pd.Timedelta(hours=12)
                    if any(pd.notna(fs) and pd.notna(fe) and s_t <= fe and e_t >= fs for fs, fe in already_flagged):
                        continue
                    zval = float(sh_z.loc[ts])
                    d_shift = float(sh_d.loc[ts])
                    w_pre = slice(ts - pd.Timedelta(hours=24), ts)
                    w_post = slice(ts, ts + pd.Timedelta(hours=24))
                    peer_vals = [
                        f"{p}: {float(df_a.loc[w_post, p].mean() - df_a.loc[w_pre, p].mean()):+.1f}"
                        for p in peers[:3]
                        if not df_a.loc[w_post, p].dropna().empty and not df_a.loc[w_pre, p].dropna().empty
                    ]
                    peer_str = ", ".join(peer_vals)
                    events.append(Event(
                        station_id=st, channel=ch,
                        start_utc=s_t.strftime("%Y-%m-%d %H:%M"),
                        end_utc=e_t.strftime("%Y-%m-%d %H:%M"),
                        issue=f"single-station {ch} shift", action="exclude",
                        note=f"24h difference mean shifted by {d_shift:+.1f} (z={zval:+.1f}) while peers did not move ({peer_str}); exclude shifted readings.",
                        check_name="single_station_shift24"
                    ))

    return events


def check_gps(pack: DataPack) -> List[Event]:
    """Check 6: Validate coordinates against GPS median (> 1 km mismatch) and detect clock offsets via GPS time."""
    events: List[Event] = []

    for st_id in pack.stations.index:
        gps_df = pack.gps.get(st_id)
        if gps_df is None or gps_df.empty:
            continue

        valid = gps_df[gps_df["status"] == "A"]
        if valid.empty:
            continue

        valid_coords = valid.dropna(subset=["lat", "lon"])
        if len(valid_coords) >= CONFIG["gps_min_fixes"]:
            med_lat, med_lon = float(np.median(valid_coords["lat"])), float(np.median(valid_coords["lon"]))
            std_lat, std_lon = float(np.std(valid_coords["lat"])), float(np.std(valid_coords["lon"]))
            meta_lat, meta_lon = float(pack.stations.loc[st_id, "lat"]), float(pack.stations.loc[st_id, "lon"])
            dist_km = float(np.hypot((med_lat - meta_lat) * 111.0, (med_lon - meta_lon) * 111.0 * np.cos(np.radians(meta_lat))))

            if dist_km > CONFIG["gps_dist_km_max"] and std_lat < CONFIG["gps_spread_deg_max"] and std_lon < CONFIG["gps_spread_deg_max"]:
                df_s = pack.data.get(st_id)
                start_ts = str(df_s["timestamp_utc"].iloc[0]) if df_s is not None and not df_s.empty else "start"
                end_ts = str(df_s["timestamp_utc"].iloc[-1]) if df_s is not None and not df_s.empty else "end"
                events.append(Event(
                    station_id=st_id, channel="metadata", start_utc=start_ts, end_utc=end_ts,
                    issue="incorrect station coordinates", action="correct",
                    note=f"Median GPS coordinates ({med_lat:.4f}, {med_lon:.4f}) differ from stations.csv ({meta_lat:.4f}, {meta_lon:.4f}) by {dist_km:.2f} km; update stations.csv coordinates to lat={med_lat:.4f}, lon={med_lon:.4f}.",
                    check_name="gps_metadata_coords"
                ))

        valid_offsets = valid.dropna(subset=["offset_sec"])
        bad_offsets = valid_offsets[valid_offsets["offset_sec"].abs() >= CONFIG["gps_offset_min_sec"]] if not valid_offsets.empty else valid_offsets
        if len(bad_offsets) >= CONFIG["gps_min_fixes"]:
            med_offset_sec = float(bad_offsets["offset_sec"].median())
            med_offset_min = med_offset_sec / 60.0
            shift_fix_hours = -round(med_offset_sec / 3600.0)

            df_s = pack.data.get(st_id)
            if df_s is not None and not df_s.empty:
                back_jumps = df_s[df_s["ts"].diff() < pd.Timedelta(0)]
                start_ts = str(back_jumps["timestamp_utc"].iloc[0]) if not back_jumps.empty else str(df_s.loc[df_s["ts"] >= bad_offsets["logger_ts"].iloc[0], "timestamp_utc"].iloc[0])
                end_ts = str(df_s["timestamp_utc"].iloc[-1])
                events.append(Event(
                    station_id=st_id, channel="all", start_utc=start_ts, end_utc=end_ts,
                    issue="clock offset", action="correct",
                    note=f"Logger clock offset by {med_offset_min:.1f} min ({med_offset_min/60.0:+.1f} h) relative to GPS; correct by adding {shift_fix_hours} hours to timestamps from {start_ts} to {end_ts}.",
                    check_name="gps_clock_offset"
                ))

    return events


def check_solar_noon(pack: DataPack) -> List[Event]:
    """Check 7: Backup clock-offset check comparing daily peak GHI against longitude-derived solar noon."""
    events: List[Event] = []

    for st_id in pack.stations.index:
        gps_df = pack.gps.get(st_id)
        has_gps_clock = False
        if gps_df is not None and not gps_df.empty:
            valid_gps = gps_df[gps_df["status"] == "A"]
            if (valid_gps["offset_sec"].abs() >= CONFIG["gps_offset_min_sec"]).sum() >= CONFIG["gps_min_fixes"]:
                has_gps_clock = True

        df_s = pack.data.get(st_id)
        if has_gps_clock or df_s is None or df_s.empty or "ghi_wm2" not in df_s.columns:
            continue

        df_clean = df_s.drop_duplicates("ts").set_index("ts")
        exp_noon_utc = 12.0 - float(pack.stations.loc[st_id, "lon"]) / 15.0
        daily_peaks = df_clean["ghi_wm2"].groupby(df_clean.index.date).idxmax()
        offsets = daily_peaks.map(lambda t: t.hour + t.minute / 60.0) - exp_noon_utc

        bad_days = offsets[offsets.abs() >= CONFIG["solar_offset_min_h"]]
        if len(bad_days) >= CONFIG["solar_bad_days_min"]:
            med_shift = float(bad_days.median())
            shift_hours = round(med_shift)
            start_date, end_date = bad_days.index[0].strftime("%Y-%m-%d"), bad_days.index[-1].strftime("%Y-%m-%d")
            events.append(Event(
                station_id=st_id, channel="all",
                start_utc=f"{start_date} 00:00", end_utc=f"{end_date} 23:50",
                issue="clock offset", action="correct",
                note=f"Solar noon peak is shifted by {med_shift:.1f} h from expected noon {exp_noon_utc:.2f} UTC; correct by adding {-shift_hours} hours to timestamps from {start_date} to {end_date}.",
                check_name="solar_noon_clock"
            ))

    return events


def check_maintenance_log(pack: DataPack, events: List[Event]) -> List[Event]:
    """Check 8: Attach channel-relevant non-routine volunteer maintenance notes within +-1 day of non-whole-period flags."""
    if not pack.maintenance:
        return events

    channel_keywords = {
        "pressure": ["pressure_hpa"], "board": ["pressure_hpa"], "humidity": ["rh_pct"],
        "anemometer": ["wind_kmh"], "cups": ["wind_kmh"], "rain": ["rain_mm"],
        "funnel": ["rain_mm"], "clock": ["all"], "battery": ["all"], "reboot": ["all"],
        "sim": ["all"], "website": ["all"], "twice": ["all"],
    }
    skip_phrases = ["nothing to report", "all good", "routine check", "routine inspection", "snowed in", "repainted", "painted the fence"]

    for ev in events:
        if not ev.station_id or ev.channel == "metadata":
            continue
        ev_start = pd.to_datetime(ev.start_utc, errors="coerce")
        ev_end = pd.to_datetime(ev.end_utc, errors="coerce")
        if pd.isna(ev_start) or pd.isna(ev_end):
            continue

        df_s = pack.data.get(ev.station_id)
        if df_s is not None and not df_s.empty:
            total_dur = (df_s["ts"].iloc[-1] - df_s["ts"].iloc[0]).total_seconds()
            if total_dur > 0 and (ev_end - ev_start).total_seconds() >= CONFIG["maint_whole_period_frac"] * total_dur:
                continue

        win_start = (ev_start - pd.Timedelta(days=CONFIG["maint_window_days"])).date()
        win_end = (ev_end + pd.Timedelta(days=CONFIG["maint_window_days"])).date()

        matched_texts = []
        for m in pack.maintenance:
            if m.station_id != ev.station_id:
                continue
            text_lower = m.text.lower()
            if any(sp in text_lower for sp in skip_phrases):
                continue
            m_date = pd.to_datetime(m.date).date()
            if win_start <= m_date <= win_end and any(kw in text_lower and ev.channel in chans for kw, chans in channel_keywords.items()):
                matched_texts.append(f"(maintenance log on {m.date}: '{m.text.replace(chr(34), chr(39)).rstrip('.')}')")

        if matched_texts:
            ev.note = f"{ev.note.rstrip('.')} {'; '.join(matched_texts)}."

    return events


# ==============================================================================
# DECIDE
# ==============================================================================

def decide_flags(pack: DataPack, events: List[Event]) -> List[Event]:
    """Consolidate overlapping events, enforce one-sentence formatting, and sort flags deterministically."""
    if not events:
        return []

    by_st_ch: Dict[Tuple[str, str], List[Event]] = {}
    for ev in events:
        by_st_ch.setdefault((ev.station_id, ev.channel), []).append(ev)

    consolidated: List[Event] = []
    for (_, _), group in by_st_ch.items():
        clock_events = [e for e in group if e.issue == "clock offset" and e.action == "correct"]
        if clock_events:
            keep_in_all = [clock_events[0]]
            for e in group:
                if e.issue == "data gap" or (e.issue == "duplicate timestamps" and e.action == "correct"):
                    keep_in_all.append(e)
            group = keep_in_all

        group.sort(key=lambda x: str(x.start_utc))
        merged_group: List[Event] = []
        curr = group[0]

        for nxt in group[1:]:
            c_end = pd.to_datetime(curr.end_utc, errors="coerce")
            n_start = pd.to_datetime(nxt.start_utc, errors="coerce")
            n_end = pd.to_datetime(nxt.end_utc, errors="coerce")
            if curr.action != "keep" and pd.notna(c_end) and pd.notna(n_start) and n_start <= c_end + pd.Timedelta(hours=CONFIG["merge_fault_gap_hours"]) and curr.action == nxt.action:
                curr.end_utc = max(c_end, n_end).strftime("%Y-%m-%d %H:%M")
                if curr.issue != nxt.issue and ("physical limit" in curr.issue or "stuck" in curr.issue):
                    curr.issue = "sensor failure"
                if len(nxt.note) > len(curr.note):
                    curr.note = nxt.note
            else:
                merged_group.append(curr)
                curr = nxt
        merged_group.append(curr)
        consolidated.extend(merged_group)

    for ev in consolidated:
        cleaned = " ".join(ev.note.split()).strip()
        ev.note = cleaned if cleaned.endswith(".") else f"{cleaned}."

    consolidated.sort(key=lambda x: (x.station_id, x.start_utc, x.channel))
    return consolidated


# ==============================================================================
# WRITE
# ==============================================================================

def format_utc(dt_val) -> str:
    """Ensure timestamp is strictly formatted as YYYY-MM-DD HH:MM."""
    ts = pd.to_datetime(dt_val, errors="coerce")
    return str(dt_val) if pd.isna(ts) else ts.strftime("%Y-%m-%d %H:%M")


def write_flags(flags: List[Event], output_path: str = "flags.csv") -> None:
    """Write consolidated flags list to CSV with exact required columns."""
    rows = [
        {
            "station_id": ev.station_id,
            "channel": ev.channel,
            "start_utc": format_utc(ev.start_utc),
            "end_utc": format_utc(ev.end_utc),
            "issue": ev.issue,
            "action": ev.action,
            "note": ev.note,
        }
        for ev in flags
    ]
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

    for attempt in range(10):
        try:
            temp_path = f"{output_path}.tmp.{os.getpid()}"
            df.to_csv(temp_path, index=False)
            os.replace(temp_path, output_path)
            break
        except (PermissionError, OSError):
            time.sleep(0.5)
            if attempt == 9:
                df.to_csv(output_path, index=False)


# ==============================================================================
# DIAGNOSIS
# ==============================================================================

def diagnose_pack(pack: DataPack) -> None:
    """Print top 10 candidate events before peer test for every channel, station, and detector."""
    stations = sorted(list(pack.stations.index))
    channels = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "rain_mm", "ghi_wm2"]

    print(f"{'station':<8} {'channel':<13} {'detector':<14} {'start_utc':<17} {'size_units':>11} {'robust_z':>9} {'peers_+-6h':>11}")
    print("-" * 89)

    for ch in channels:
        s_dict = {
            st: pack.data[st].drop_duplicates("ts").set_index("ts")[ch].astype(float).sort_index().resample("10min").mean()
            for st in stations if pack.data.get(st) is not None and not pack.data[st].empty and ch in pack.data[st].columns
        }
        if not s_dict:
            continue
        df_ch = pd.DataFrame(s_dict)

        sig_a = df_ch.rolling("3h", min_periods=6).sum() if ch == "rain_mm" else df_ch - df_ch.shift(18)
        pre_24 = df_ch.rolling("24h", min_periods=CONFIG["rolling_24h_min_periods"]).mean()
        post_24 = df_ch[::-1].rolling("24h", min_periods=CONFIG["rolling_24h_min_periods"]).mean()[::-1]
        sig_b = post_24 - pre_24
        sig_c = pre_24 - pre_24.median()

        for det_name, sig_df, start_offset in [
            ("fast_3h", sig_a, pd.Timedelta(hours=3)),
            ("shift_24h", sig_b, pd.Timedelta(0)),
            ("excursion_24h", sig_c, pd.Timedelta(0)),
        ]:
            z_df = pd.DataFrame(index=sig_df.index, columns=sig_df.columns, dtype=float)
            for st in sig_df.columns:
                s = sig_df[st]
                med = float(s.dropna().median()) if not s.dropna().empty else 0.0
                z_df[st] = (s - med) / _robust_scale(s, min_s=1e-6, zero_guard=False)

            for st in stations:
                if st not in sig_df.columns:
                    continue
                other = [p for p in stations if p != st and p in z_df.columns]
                for ts in _decluster_peaks(z_df[st], min_gap_hours=24, top_k=10):
                    unit_val, z_val = float(sig_df.loc[ts, st]), float(z_df.loc[ts, st])
                    sign = 1.0 if z_val >= 0 else -1.0
                    w_start, w_end = ts - pd.Timedelta(hours=CONFIG["peer_window_hours"]), ts + pd.Timedelta(hours=CONFIG["peer_window_hours"])

                    k_match = 0
                    for p in other:
                        pw = z_df.loc[w_start:w_end, p].dropna()
                        if not pw.empty and sign * float(pw.max() if sign > 0 else pw.min()) >= CONFIG["diag_peer_noise_mult"]:
                            k_match += 1

                    start_str = (ts - start_offset).strftime("%Y-%m-%d %H:%M")
                    print(f"{st:<8} {ch:<13} {det_name:<14} {start_str:<17} {unit_val:>+11.2f} {z_val:>+9.2f} {f'{k_match} of {len(other)}':>11}")


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    """Entry point for running quality-control checks or diagnosis on a weather data pack."""
    if len(sys.argv) < 2:
        print("Usage: python checker.py <pack_folder> [--diagnose]", file=sys.stderr)
        sys.exit(1)

    pack_dir = sys.argv[1]
    diagnose_mode = "--diagnose" in sys.argv[2:]

    try:
        pack = load_pack(pack_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Error loading pack '{pack_dir}': {exc}", file=sys.stderr)
        sys.exit(1)

    if diagnose_mode:
        diagnose_pack(pack)
        return

    raw_events: List[Event] = []
    raw_events.extend(check_timestamps(pack))
    raw_events.extend(check_impossible_and_spikes(pack))
    raw_events.extend(check_stuck_sensors(pack))
    raw_events.extend(check_peer_comparison(pack))
    raw_events.extend(check_step_scale_changes(pack))
    raw_events.extend(check_gps(pack))
    raw_events.extend(check_solar_noon(pack))

    raw_events.extend(check_anomalies_with_peer_test(pack, raw_events))
    raw_events.extend(check_single_station_deviations(pack, raw_events))

    events_with_maint = check_maintenance_log(pack, raw_events)
    final_flags = decide_flags(pack, events_with_maint)
    write_flags(final_flags, "flags.csv")


if __name__ == "__main__":
    main()
