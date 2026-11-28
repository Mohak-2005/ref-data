"""Synthetic test pack generator for weather station data pack checker.
Usage: python make_test_pack.py <source_pack> <dest_pack>
Copies pack, renames stations, shifts dates, changes station count,
injects 1 stuck run, 1 spike, 1 clock shift (with matching GPS offset), 1 gap,
and deletes the maintenance log.
"""
import os
import shutil
import sys
import pandas as pd
import numpy as np


def make_test_pack(src_pack: str, dst_pack: str, shift_days: int = 40) -> None:
    if os.path.exists(dst_pack):
        shutil.rmtree(dst_pack)
    os.makedirs(dst_pack, exist_ok=True)
    os.makedirs(os.path.join(dst_pack, "data"), exist_ok=True)
    os.makedirs(os.path.join(dst_pack, "gps"), exist_ok=True)

    base_station = "S01"
    base_data_path = os.path.join(src_pack, "data", f"{base_station}.csv")
    base_df = pd.read_csv(base_data_path)

    # Shift timestamps
    base_df["ts"] = pd.to_datetime(base_df["timestamp_utc"]) + pd.Timedelta(days=shift_days)
    base_df["timestamp_utc"] = base_df["ts"].dt.strftime("%Y-%m-%d %H:%M")
    base_df = base_df.drop(columns=["ts"])

    new_stations = ["STN01", "STN02", "STN03", "STN04", "STN05"]
    new_stations_rows = []

    # Read base GPS
    base_gps_path = os.path.join(src_pack, "gps", f"{base_station}.nmea")
    base_gps_lines = []
    if os.path.exists(base_gps_path):
        with open(base_gps_path, "r", encoding="utf-8") as f:
            base_gps_lines = f.readlines()

    # Exact GPS coordinates from S01 nmea: lat 39.8946, lon -105.5648
    correct_lat = 39.8946
    correct_lon = -105.5648

    for idx, st_name in enumerate(new_stations):
        new_stations_rows.append({
            "station_id": st_name,
            "name": f"Station {st_name}",
            "lat": correct_lat,
            "lon": correct_lon,
            "elevation_m": 2910.0,
            "installed": "2024-01-01",
            "logger_interval_min": 10
        })

        st_df = base_df.copy()

        # Shift GPS NMEA sentences so GPS time and logger time match
        st_gps_lines = []
        for line in base_gps_lines:
            line_str = line.strip()
            if not line_str or "," not in line_str:
                continue
            comma_pos = line_str.find(",")
            logger_ts_str = line_str[:comma_pos]
            nmea_sentence = line_str[comma_pos + 1:]

            ts_orig = pd.to_datetime(logger_ts_str, errors="coerce")
            if pd.isna(ts_orig):
                continue
            new_logger_ts = ts_orig + pd.Timedelta(days=shift_days)
            new_logger_str = new_logger_ts.strftime("%Y-%m-%d %H:%M:%S")

            nmea_parts = nmea_sentence.split(",")
            if len(nmea_parts) >= 10 and nmea_parts[0] == "$GPRMC":
                try:
                    nmea_dt = pd.to_datetime(nmea_parts[9], format="%d%m%y") + pd.Timedelta(days=shift_days)
                    nmea_parts[9] = nmea_dt.strftime("%d%m%y")
                except Exception:
                    pass
            new_sentence = ",".join(nmea_parts)
            st_gps_lines.append(f"{new_logger_str},{new_sentence}\n")

        # INJECTIONS (all dates shifted +40 days into April/May):
        # (a) Shared real weather event across ALL stations: 48h pressure dip of -22 hPa (indices 2600..2888)
        st_df.loc[2600:2888, "pressure_hpa"] = (st_df.loc[2600:2888, "pressure_hpa"] - 22.0).round(1)

        # STN01: Clean station (zero station-local faults injected)

        # STN02: One stuck run on temp_c (50 consecutive identical non-zero readings, 8.3 h)
        if st_name == "STN02":
            stuck_idx_start = 500
            st_df.loc[stuck_idx_start:stuck_idx_start + 49, "temp_c"] = 12.5

        # STN03: One isolated spike on temp_c + (b) single-station pressure dip fault of SAME size (-22 hPa over 48h)
        elif st_name == "STN03":
            spike_idx = 800
            st_df.loc[spike_idx, "temp_c"] = 85.0
            st_df.loc[3400:3688, "pressure_hpa"] = (st_df.loc[3400:3688, "pressure_hpa"] - 22.0).round(1)

        # STN04: One clock shift (with matching GPS offset)
        elif st_name == "STN04":
            shift_idx = 1000
            cutoff_ts = pd.to_datetime(st_df.iloc[shift_idx]["timestamp_utc"])
            # Logger clock jumps back by 3 hours (-180 min)
            ts_shifted = pd.to_datetime(st_df.loc[shift_idx:, "timestamp_utc"]) - pd.Timedelta(hours=3)
            st_df.loc[shift_idx:, "timestamp_utc"] = ts_shifted.dt.strftime("%Y-%m-%d %H:%M")

            # Update GPS logger timestamps after shift_idx to reflect logger running 3h behind GPS
            new_st_gps = []
            for g_line in st_gps_lines:
                c_pos = g_line.find(",")
                g_ts = pd.to_datetime(g_line[:c_pos])
                g_sentence = g_line[c_pos + 1:]
                if g_ts >= cutoff_ts:
                    shifted_g_ts = (g_ts - pd.Timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
                    new_st_gps.append(f"{shifted_g_ts},{g_sentence}")
                else:
                    new_st_gps.append(g_line)
            st_gps_lines = new_st_gps

        # STN05: One data gap (30 hours = 180 missing readings)
        elif st_name == "STN05":
            gap_idx = 1200
            st_df = st_df.drop(st_df.index[gap_idx:gap_idx + 180]).reset_index(drop=True)

        # Write data CSV
        st_df.to_csv(os.path.join(dst_pack, "data", f"{st_name}.csv"), index=False)

        # Write GPS NMEA
        if st_gps_lines:
            with open(os.path.join(dst_pack, "gps", f"{st_name}.nmea"), "w", encoding="utf-8") as f:
                f.writelines(st_gps_lines)

    # Write stations.csv
    new_stations_df = pd.DataFrame(new_stations_rows)
    new_stations_df.to_csv(os.path.join(dst_pack, "stations.csv"), index=False)

    # Note: maintenance_log.md is explicitly NOT written (deleted)
    print(f"Created test pack at '{dst_pack}' with {len(new_stations)} stations.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python make_test_pack.py <source_pack> <dest_pack>", file=sys.stderr)
        sys.exit(1)
    make_test_pack(sys.argv[1], sys.argv[2])
