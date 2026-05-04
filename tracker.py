import os
import time
import json
import re
import hashlib
import zipfile
from datetime import datetime

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

try:
    from groq import Groq
except ImportError:
    Groq = None


# Download page:
# https://www.nasa.gov/missions/artemis/artemis-2/track-nasas-artemis-ii-mission-in-real-time/

FILE_URL = "https://www.nasa.gov/wp-content/uploads/2026/03/2026-04-10-post-rtc3-to-ei.zip?emrc=69ece1713637b"
ZIP_FILE = "latest.zip"
TEMP_ZIP_FILE = "tmp.zip"
EXTRACTED_ASC = "latest.asc"
CSV_FILE = "latest.csv"
SUMMARY_FILE = "summary.txt"
HUMAN_SUMMARY_FILE = "human_summary.txt"

PLOT_FILE = "distance_plot.png"
TRAJECTORY_PLOT_FILE = "trajectory_plot.png"
MOON_FRAME_PLOT_FILE = "moon_frame_plot.png"

CHECK_EVERY_SECONDS = 60
RUN_ONCE = False  # Set True to test once and exit

GROQ_MODEL = "llama-3.3-70b-versatile"

# Official JPL Horizons API
HORIZONS_API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, out_path: str) -> None:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(response.content)


def cleanup_extracted_asc_files(folder: str = ".") -> None:
    for name in os.listdir(folder):
        if name.endswith(".asc"):
            try:
                os.remove(os.path.join(folder, name))
            except OSError:
                pass


def unzip_file(zip_path: str, extract_to: str = ".") -> str:
    cleanup_extracted_asc_files(extract_to)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)

    asc_files = [f for f in os.listdir(extract_to) if f.endswith(".asc")]
    if not asc_files:
        raise RuntimeError("No .asc file found in zip archive")

    asc_path = os.path.join(extract_to, asc_files[0])

    if os.path.abspath(asc_path) != os.path.abspath(EXTRACTED_ASC):
        if os.path.exists(EXTRACTED_ASC):
            os.remove(EXTRACTED_ASC)
        os.replace(asc_path, EXTRACTED_ASC)

    return EXTRACTED_ASC


def parse_oem_to_csv(asc_path: str, csv_path: str) -> pd.DataFrame:
    rows = []

    with open(asc_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if len(line) >= 4 and line[:4].isdigit():
                parts = line.split()
                if len(parts) >= 7:
                    rows.append(parts[:7])

    if not rows:
        raise RuntimeError("No ephemeris data rows found in ASC file")

    df = pd.DataFrame(rows, columns=["time", "x", "y", "z", "vx", "vy", "vz"])

    for col in ["x", "y", "z", "vx", "vy", "vz"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["x", "y", "z", "vx", "vy", "vz"]).copy()
    df["time_dt"] = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_convert(None)

    if df["time_dt"].isna().all():
        raise RuntimeError("Could not parse Artemis OEM timestamps")

    df["distance_km"] = np.sqrt(df["x"] ** 2 + df["y"] ** 2 + df["z"] ** 2)
    df["speed_km_s"] = np.sqrt(df["vx"] ** 2 + df["vy"] ** 2 + df["vz"] ** 2)
    df["distance_change_km"] = df["distance_km"].diff()
    df["speed_change_km_s"] = df["speed_km_s"].diff()

    df.to_csv(csv_path, index=False)
    return df


def fetch_moon_vectors_from_horizons(
    start_dt: pd.Timestamp,
    stop_dt: pd.Timestamp,
    step_size: str = "6 HOURS",
) -> pd.DataFrame:
    start_dt = pd.Timestamp(start_dt) - pd.Timedelta(days=1)
    stop_dt = pd.Timestamp(stop_dt) + pd.Timedelta(days=1)

    start_str = start_dt.strftime("%Y-%m-%d %H:%M:%S")
    stop_str = stop_dt.strftime("%Y-%m-%d %H:%M:%S")

    params = {
        "format": "text",
        "COMMAND": "'301'",          # Moon
        "CENTER": "'399'",           # Earth center
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "OBJ_DATA": "'NO'",
        "OUT_UNITS": "'KM-S'",
        "REF_SYSTEM": "'ICRF'",
        "REF_PLANE": "'FRAME'",
        "VEC_CORR": "'NONE'",
        "VEC_TABLE": "'3'",
        "CSV_FORMAT": "'NO'",
        "START_TIME": f"'{start_str}'",
        "STOP_TIME": f"'{stop_str}'",
        "STEP_SIZE": f"'{step_size}'",
    }

    response = requests.get(HORIZONS_API_URL, params=params, timeout=120)
    response.raise_for_status()
    text = response.text

    if "$$SOE" not in text or "$$EOE" not in text:
        raise RuntimeError("Horizons API response did not contain vector ephemeris data")

    return parse_horizons_vectors_text(text)


def parse_horizons_vectors_text(text: str) -> pd.DataFrame:
    lines = text.splitlines()

    in_data = False
    rows = []

    time_pattern = re.compile(r"A\.D\.\s+(.+?)\s+TDB")
    xyz_pattern = re.compile(
        r"X\s*=\s*([-\+\d\.E]+)\s+Y\s*=\s*([-\+\d\.E]+)\s+Z\s*=\s*([-\+\d\.E]+)"
    )
    vxyz_pattern = re.compile(
        r"VX\s*=\s*([-\+\d\.E]+)\s+VY\s*=\s*([-\+\d\.E]+)\s+VZ\s*=\s*([-\+\d\.E]+)"
    )

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if "$$SOE" in line:
            in_data = True
            i += 1
            continue
        if "$$EOE" in line:
            break

        if in_data and "A.D." in line and "TDB" in line:
            tmatch = time_pattern.search(line)
            current_time = tmatch.group(1).strip() if tmatch else line

            if i + 2 < len(lines):
                xyz_line = lines[i + 1].strip()
                vxyz_line = lines[i + 2].strip()

                xyz_match = xyz_pattern.search(xyz_line)
                vxyz_match = vxyz_pattern.search(vxyz_line)

                if xyz_match and vxyz_match:
                    x, y, z = map(float, xyz_match.groups())
                    vx, vy, vz = map(float, vxyz_match.groups())

                    rows.append(
                        {
                            "time": current_time,
                            "x": x,
                            "y": y,
                            "z": z,
                            "vx": vx,
                            "vy": vy,
                            "vz": vz,
                        }
                    )
                    i += 3
                    continue

        i += 1

    if not rows:
        raise RuntimeError("No Moon vector rows found in Horizons response")

    moon_df = pd.DataFrame(rows)
    moon_df["time_dt"] = pd.to_datetime(
        moon_df["time"], format="%Y-%b-%d %H:%M:%S.%f", errors="coerce"
    )

    if moon_df["time_dt"].isna().all():
        raise RuntimeError("Could not parse Moon Horizons timestamps")

    moon_df["distance_km"] = np.sqrt(
        moon_df["x"] ** 2 + moon_df["y"] ** 2 + moon_df["z"] ** 2
    )
    return moon_df


def interpolate_xyz_at_time(target_time: pd.Timestamp, source_df: pd.DataFrame) -> dict:
    if source_df["time_dt"].isna().all():
        raise RuntimeError("Could not parse timestamps for interpolation")

    t_ns = pd.Timestamp(target_time).value
    source_time_ns = source_df["time_dt"].astype("int64").to_numpy()

    x = np.interp(t_ns, source_time_ns, source_df["x"])
    y = np.interp(t_ns, source_time_ns, source_df["y"])
    z = np.interp(t_ns, source_time_ns, source_df["z"])

    return {"x": float(x), "y": float(y), "z": float(z)}


def interpolate_moon_to_artemis(df: pd.DataFrame, moon_df: pd.DataFrame) -> pd.DataFrame:
    if df["time_dt"].isna().all():
        raise RuntimeError("Could not parse Artemis timestamps")
    if moon_df["time_dt"].isna().all():
        raise RuntimeError("Could not parse Moon timestamps")

    art_time_ns = df["time_dt"].astype("int64").to_numpy()
    moon_time_ns = moon_df["time_dt"].astype("int64").to_numpy()

    moon_interp = pd.DataFrame(index=df.index)
    moon_interp["x"] = np.interp(art_time_ns, moon_time_ns, moon_df["x"])
    moon_interp["y"] = np.interp(art_time_ns, moon_time_ns, moon_df["y"])
    moon_interp["z"] = np.interp(art_time_ns, moon_time_ns, moon_df["z"])

    return moon_interp


def get_artemis_row_closest_to_now(df: pd.DataFrame) -> pd.Series:
    if df["time_dt"].isna().all():
        raise RuntimeError("Could not parse Artemis timestamps")

    now_utc = pd.Timestamp.utcnow().tz_localize(None)
    idx = (df["time_dt"] - now_utc).abs().idxmin()
    return df.loc[idx]


def describe_now_vs_oem(df: pd.DataFrame) -> str:
    now_utc = pd.Timestamp.utcnow().tz_localize(None)
    start = df["time_dt"].min()
    end = df["time_dt"].max()

    if now_utc < start:
        return f"Current UTC is before OEM span; using first OEM point ({start})."
    if now_utc > end:
        return f"Current UTC is after OEM span; using last OEM point ({end})."
    return "Current UTC falls within OEM span; using nearest OEM point."


def find_closest_moon_approach(df: pd.DataFrame, moon_df: pd.DataFrame) -> dict:
    moon_interp = interpolate_moon_to_artemis(df, moon_df)

    dist = np.sqrt(
        (df["x"] - moon_interp["x"]) ** 2
        + (df["y"] - moon_interp["y"]) ** 2
        + (df["z"] - moon_interp["z"]) ** 2
    )

    closest_idx = dist.idxmin()

    return {
        "index": int(closest_idx),
        "time": str(df.loc[closest_idx, "time"]),
        "distance_km": float(dist.loc[closest_idx]),
        "artemis_x": float(df.loc[closest_idx, "x"]),
        "artemis_y": float(df.loc[closest_idx, "y"]),
        "artemis_z": float(df.loc[closest_idx, "z"]),
        "moon_x": float(moon_interp.loc[closest_idx, "x"]),
        "moon_y": float(moon_interp.loc[closest_idx, "y"]),
        "moon_z": float(moon_interp.loc[closest_idx, "z"]),
    }


def create_plot(df: pd.DataFrame, plot_path: str) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(df["distance_km"])
    plt.xlabel("Timestep")
    plt.ylabel("Distance from Earth (km)")
    plt.title("Artemis II Distance from Earth (Published OEM Span)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()


def create_trajectory_plot(
    df: pd.DataFrame,
    moon_df_oem_span: pd.DataFrame,
    moon_df_now_span: pd.DataFrame,
    plot_path: str
) -> None:
    earth_radius = 6371
    moon_radius = 1737

    closest = find_closest_moon_approach(df, moon_df_oem_span)

    plt.figure(figsize=(10, 10))
    ax = plt.gca()

    plt.plot(df["x"], df["y"], label="Artemis II published OEM trajectory")

    art_current = get_artemis_row_closest_to_now(df)
    art_current_time = pd.Timestamp(art_current["time_dt"])

    plt.scatter(
        art_current["x"],
        art_current["y"],
        s=100,
        label="Artemis point nearest current UTC"
    )
    plt.annotate(
        f"Artemis nearest current UTC\n{art_current_time}",
        (art_current["x"], art_current["y"]),
        xytext=(8, 8),
        textcoords="offset points",
    )

    plt.plot(
        moon_df_oem_span["x"],
        moon_df_oem_span["y"],
        linestyle="--",
        label="Moon path over OEM time span"
    )

    moon_at_art_current = interpolate_xyz_at_time(art_current_time, moon_df_now_span)

    moon_circle = Circle(
        (moon_at_art_current["x"], moon_at_art_current["y"]),
        moon_radius,
        fill=False
    )
    ax.add_patch(moon_circle)

    plt.scatter(
        moon_at_art_current["x"],
        moon_at_art_current["y"],
        s=100,
        label="Moon at Artemis matched timestamp"
    )
    plt.annotate(
        "Moon at Artemis matched timestamp",
        (moon_at_art_current["x"], moon_at_art_current["y"]),
        xytext=(8, 8),
        textcoords="offset points",
    )

    now_utc = pd.Timestamp.utcnow().tz_localize(None)
    moon_now = interpolate_xyz_at_time(now_utc, moon_df_now_span)

    plt.scatter(
        moon_now["x"],
        moon_now["y"],
        s=100,
        marker="s",
        label="Moon now (current Horizons time)"
    )
    plt.annotate(
        "Moon now",
        (moon_now["x"], moon_now["y"]),
        xytext=(8, 8),
        textcoords="offset points",
    )

    plt.scatter(
        closest["artemis_x"],
        closest["artemis_y"],
        s=140,
        marker="x",
        label="Closest Moon approach"
    )
    plt.annotate(
        "Closest approach",
        (closest["artemis_x"], closest["artemis_y"]),
        xytext=(10, -10),
        textcoords="offset points",
    )

    plt.plot(
        [closest["artemis_x"], closest["moon_x"]],
        [closest["artemis_y"], closest["moon_y"]],
        linewidth=1.2,
    )

    earth = Circle((0, 0), earth_radius, fill=False)
    ax.add_patch(earth)
    plt.scatter(0, 0, s=80)
    plt.annotate("Earth", (0, 0), xytext=(8, 8), textcoords="offset points")

    ax.set_aspect("equal", adjustable="box")
    plt.xlabel("X (km)")
    plt.ylabel("Y (km)")
    plt.title("Artemis II Trajectory with Moon Position")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    plt.close()


def create_moon_frame_plot(df: pd.DataFrame, moon_df: pd.DataFrame, plot_path: str) -> None:
    moon_interp = interpolate_moon_to_artemis(df, moon_df)
    closest = find_closest_moon_approach(df, moon_df)

    rel_x = (df["x"] - moon_interp["x"]).to_numpy()
    rel_y = (df["y"] - moon_interp["y"]).to_numpy()

    earth_rel_x = (-moon_interp["x"]).to_numpy()
    earth_rel_y = (-moon_interp["y"]).to_numpy()

    closest_idx = closest["index"]

    out_x = rel_x[:closest_idx + 1]
    out_y = rel_y[:closest_idx + 1]
    ret_x = rel_x[closest_idx:]
    ret_y = rel_y[closest_idx:]

    moon_radius = 1737
    earth_radius = 6371

    earth_x = earth_rel_x[0]
    earth_y = earth_rel_y[0]

    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#dfe7ef")
    ax.set_facecolor("#dfe7ef")

    moon = Circle((0, 0), moon_radius * 12, color="#c9c9c9", alpha=0.95, ec="none")
    ax.add_patch(moon)

    earth = Circle((earth_x, earth_y), earth_radius * 10, color="#9fb3d9", alpha=0.95, ec="none")
    ax.add_patch(earth)

    ax.plot(out_x, out_y, color="#5b6f2d", linewidth=3.2, solid_capstyle="round")
    ax.plot(ret_x, ret_y, color="#b01e8f", linewidth=3.2, solid_capstyle="round")

    flyby_window = 30
    start = max(0, closest_idx - flyby_window)
    end = min(len(rel_x), closest_idx + flyby_window)
    ax.plot(
        rel_x[start:end],
        rel_y[start:end],
        color="#0d4c92",
        linewidth=4.0,
        solid_capstyle="round"
    )

    def add_arrow(xs, ys, frac, color):
        n = len(xs)
        if n < 2:
            return
        i = max(0, min(n - 2, int(frac * (n - 1))))
        ax.annotate(
            "",
            xy=(xs[i + 1], ys[i + 1]),
            xytext=(xs[i], ys[i]),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=2.2,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=18,
            ),
        )

    add_arrow(out_x, out_y, 0.20, "#5b6f2d")
    add_arrow(out_x, out_y, 0.55, "#5b6f2d")
    add_arrow(out_x, out_y, 0.85, "#5b6f2d")

    add_arrow(ret_x, ret_y, 0.15, "#b01e8f")
    add_arrow(ret_x, ret_y, 0.50, "#b01e8f")
    add_arrow(ret_x, ret_y, 0.80, "#b01e8f")

    fly_x = rel_x[start:end]
    fly_y = rel_y[start:end]
    add_arrow(fly_x, fly_y, 0.55, "#0d4c92")

    ca_x = rel_x[closest_idx]
    ca_y = rel_y[closest_idx]
    ax.scatter(ca_x, ca_y, s=18, color="black", zorder=5)

    out_label_x = np.mean(out_x[len(out_x)//3:len(out_x)//2])
    out_label_y = np.mean(out_y[len(out_y)//3:len(out_y)//2]) + 25000
    ax.text(
        out_label_x,
        out_label_y,
        "Outbound flight",
        fontsize=22,
        fontweight="bold",
        color="#5b6f2d",
    )

    ax.text(
        ca_x - 45000,
        ca_y - 10000,
        "Flyby",
        fontsize=22,
        fontweight="bold",
        color="#0d4c92",
    )

    ret_label_x = np.mean(ret_x[len(ret_x)//3:len(ret_x)//2])
    ret_label_y = np.mean(ret_y[len(ret_y)//3:len(ret_y)//2]) - 35000
    ax.text(
        ret_label_x,
        ret_label_y,
        "Return flight",
        fontsize=22,
        fontweight="bold",
        color="#b01e8f",
    )

    ax.plot(
        [out_label_x + 12000, out_label_x + 12000],
        [out_label_y - 10000, out_label_y - 50000],
        color="black", lw=1.1
    )

    ax.plot(
        [ca_x + 15000, ca_x + 65000],
        [ca_y, ca_y],
        color="black", lw=1.1
    )

    ax.plot(
        [ret_label_x + 12000, ret_label_x + 12000],
        [ret_label_y + 10000, ret_label_y + 45000],
        color="black", lw=1.1
    )

    x_all = np.concatenate([rel_x, [earth_x]])
    y_all = np.concatenate([rel_y, [earth_y]])

    x_min = min(x_all.min(), -450000)
    x_max = max(x_all.max(), 250000)
    y_min = min(y_all.min(), -250000)
    y_max = max(y_all.max(), 250000)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close()


def build_prompt_payload(df: pd.DataFrame) -> dict:
    distance_stats = df["distance_km"].describe()
    speed_stats = df["speed_km_s"].describe()

    peak_distance_idx = int(df["distance_km"].idxmax())
    min_distance_idx = int(df["distance_km"].idxmin())
    peak_speed_idx = int(df["speed_km_s"].idxmax())
    min_speed_idx = int(df["speed_km_s"].idxmin())

    sample_rows = pd.concat(
        [
            df.head(3),
            df.iloc[[min_distance_idx]],
            df.iloc[[peak_distance_idx]],
            df.iloc[[peak_speed_idx]],
            df.tail(3),
        ]
    ).drop_duplicates()

    payload = {
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "row_count": int(len(df)),
        "distance_stats_km": {
            "min": round(float(distance_stats["min"]), 3),
            "25%": round(float(distance_stats["25%"]), 3),
            "median": round(float(distance_stats["50%"]), 3),
            "75%": round(float(distance_stats["75%"]), 3),
            "max": round(float(distance_stats["max"]), 3),
        },
        "speed_stats_km_s": {
            "min": round(float(speed_stats["min"]), 6),
            "25%": round(float(speed_stats["25%"]), 6),
            "median": round(float(speed_stats["50%"]), 6),
            "75%": round(float(speed_stats["75%"]), 6),
            "max": round(float(speed_stats["max"]), 6),
        },
        "events": {
            "closest_to_earth": {
                "time": str(df.loc[min_distance_idx, "time"]),
                "distance_km": round(float(df.loc[min_distance_idx, "distance_km"]), 3),
                "speed_km_s": round(float(df.loc[min_distance_idx, "speed_km_s"]), 6),
            },
            "farthest_from_earth": {
                "time": str(df.loc[peak_distance_idx, "time"]),
                "distance_km": round(float(df.loc[peak_distance_idx, "distance_km"]), 3),
                "speed_km_s": round(float(df.loc[peak_distance_idx, "speed_km_s"]), 6),
            },
            "highest_speed": {
                "time": str(df.loc[peak_speed_idx, "time"]),
                "distance_km": round(float(df.loc[peak_speed_idx, "distance_km"]), 3),
                "speed_km_s": round(float(df.loc[peak_speed_idx, "speed_km_s"]), 6),
            },
            "lowest_speed": {
                "time": str(df.loc[min_speed_idx, "time"]),
                "distance_km": round(float(df.loc[min_speed_idx, "distance_km"]), 3),
                "speed_km_s": round(float(df.loc[min_speed_idx, "speed_km_s"]), 6),
            },
        },
        "sample_rows": sample_rows[
            ["time", "x", "y", "z", "vx", "vy", "vz", "distance_km", "speed_km_s"]
        ].round(6).to_dict(orient="records"),
    }
    return payload


def build_fallback_summary(df: pd.DataFrame) -> str:
    distance_stats = df["distance_km"].describe()
    speed_stats = df["speed_km_s"].describe()
    updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return f"""Artemis II Trajectory Analysis
Updated: {updated}

Overview:
This dataset represents a spacecraft trajectory extending from near-Earth conditions to near-lunar distance.

Distance Profile:
- Minimum distance: {distance_stats['min']:.0f} km
- 25th percentile distance: {distance_stats['25%']:.0f} km
- Median distance: {distance_stats['50%']:.0f} km
- 75th percentile distance: {distance_stats['75%']:.0f} km
- Maximum distance: {distance_stats['max']:.0f} km

Interpretation:
The minimum distance indicates the spacecraft is initially very close to Earth, consistent with launch or low Earth orbit.
The maximum distance reaches near or slightly beyond the Moon’s average distance from Earth, confirming a translunar-scale trajectory.
The median distance shows that much of the path occurs in deep space between Earth and the Moon.

Speed Profile:
- Minimum speed: {speed_stats['min']:.3f} km/s
- 25th percentile speed: {speed_stats['25%']:.3f} km/s
- Median speed: {speed_stats['50%']:.3f} km/s
- 75th percentile speed: {speed_stats['75%']:.3f} km/s
- Maximum speed: {speed_stats['max']:.3f} km/s

These speeds are consistent with Earth-Moon transfer dynamics, with higher speeds near Earth and lower speeds during cruise.

Conclusion:
This file is consistent with a controlled Earth-to-Moon transfer profile including Earth departure, translunar cruise, and lunar approach.
"""


def build_human_summary_with_groq(df: pd.DataFrame) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or Groq is None:
        return build_fallback_summary(df)

    payload = build_prompt_payload(df)

    system_prompt = (
        "You are an orbital mechanics analyst writing for an educated general audience. "
        "Write a concise, physically accurate summary of spacecraft ephemeris data. "
        "Do not invent facts. Do not claim precision beyond the provided values. "
        "Do not confuse coordinate components with distance. "
        "If the data is consistent with an Earth-to-Moon transfer, say so clearly. "
        "Use plain English and short sections."
    )

    user_prompt = f"""
Generate a human-readable report for a WordPress page from this JSON payload.

Requirements:
- Title: Artemis II Trajectory Analysis
- Include these sections in this order:
  1. Updated
  2. Overview
  3. Distance Profile
  4. Speed Profile
  5. Mission Interpretation
  6. Key Events
  7. Conclusion
- Use bullet points where useful.
- Mention that the Moon's average distance from Earth is about 384,000 km.
- Be accurate and readable.
- Keep it under 350 words.
- Return plain text only.

Payload:
{json.dumps(payload, indent=2)}
""".strip()

    try:
        client = Groq(api_key=api_key)
        chat_completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        content = chat_completion.choices[0].message.content.strip()
        return content if content else build_fallback_summary(df)
    except Exception:
        return build_fallback_summary(df)


def save_outputs(df: pd.DataFrame, moon_df_oem_span: pd.DataFrame, moon_df_now_span: pd.DataFrame) -> None:
    distance_stats = df["distance_km"].describe()
    speed_stats = df["speed_km_s"].describe()
    closest = find_closest_moon_approach(df, moon_df_oem_span)

    matched_artemis = get_artemis_row_closest_to_now(df)
    matched_artemis_time = pd.Timestamp(matched_artemis["time_dt"])
    now_utc = pd.Timestamp.utcnow().tz_localize(None)

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write("Distance stats (km)\n")
        f.write(distance_stats.to_string())
        f.write("\n\n")
        f.write("Speed stats (km/s)\n")
        f.write(speed_stats.to_string())
        f.write("\n\n")
        f.write("Closest Moon approach\n")
        f.write(f"Time: {closest['time']}\n")
        f.write(f"Distance to Moon: {closest['distance_km']:.3f} km\n")
        f.write("\n")
        f.write(f"Current UTC time: {now_utc}\n")
        f.write(f"Artemis point nearest current UTC: {matched_artemis_time}\n")
        f.write(f"{describe_now_vs_oem(df)}\n")

    human_summary = build_human_summary_with_groq(df)
    with open(HUMAN_SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write(human_summary)

    create_plot(df, PLOT_FILE)
    create_trajectory_plot(df, moon_df_oem_span, moon_df_now_span, TRAJECTORY_PLOT_FILE)
    create_moon_frame_plot(df, moon_df_oem_span, MOON_FRAME_PLOT_FILE)

    print(f"\n[{datetime.now()}] Updated trajectory stats:")
    print(distance_stats)
    print("\nClosest Moon approach:")
    print(f"Time: {closest['time']}")
    print(f"Distance to Moon: {closest['distance_km']:.0f} km")
    print(f"Current UTC time: {now_utc}")
    print(f"Artemis point nearest current UTC: {matched_artemis_time}")
    print(describe_now_vs_oem(df))

    print(f"\nSaved files:")
    print(f"- {CSV_FILE}")
    print(f"- {SUMMARY_FILE}")
    print(f"- {HUMAN_SUMMARY_FILE}")
    print(f"- {PLOT_FILE}")
    print(f"- {TRAJECTORY_PLOT_FILE}")
    print(f"- {MOON_FRAME_PLOT_FILE}")


def process_latest_file() -> None:
    asc_file = unzip_file(ZIP_FILE)
    df = parse_oem_to_csv(asc_file, CSV_FILE)

    oem_start_dt = df["time_dt"].min()
    oem_stop_dt = df["time_dt"].max()
    now_utc = pd.Timestamp.utcnow().tz_localize(None)

    moon_df_oem_span = fetch_moon_vectors_from_horizons(
        oem_start_dt,
        oem_stop_dt,
        step_size="6 HOURS"
    )

    moon_df_now_span = fetch_moon_vectors_from_horizons(
        oem_start_dt,
        now_utc,
        step_size="6 HOURS"
    )

    save_outputs(df, moon_df_oem_span, moon_df_now_span)


def main() -> None:
    last_hash = None

    while True:
        try:
            download_file(FILE_URL, TEMP_ZIP_FILE)
            new_hash = file_hash(TEMP_ZIP_FILE)

            if new_hash != last_hash:
                os.replace(TEMP_ZIP_FILE, ZIP_FILE)
                process_latest_file()
                last_hash = new_hash
            else:
                os.remove(TEMP_ZIP_FILE)
                print(f"[{datetime.now()}] No change")

            if RUN_ONCE:
                break

            print(f"[{datetime.now()}] Waiting {CHECK_EVERY_SECONDS} seconds before next check...")
            time.sleep(CHECK_EVERY_SECONDS)

        except KeyboardInterrupt:
            print("\nStopped by user.")
            break
        except Exception as e:
            print(f"[{datetime.now()}] Error: {e}")

            if os.path.exists(TEMP_ZIP_FILE):
                try:
                    os.remove(TEMP_ZIP_FILE)
                except OSError:
                    pass

            if RUN_ONCE:
                break

            print(f"[{datetime.now()}] Waiting {CHECK_EVERY_SECONDS} seconds before retry...")
            time.sleep(CHECK_EVERY_SECONDS)


if __name__ == "__main__":
    main()