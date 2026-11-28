import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pyproj import Geod
from tqdm import tqdm

from utils import scan_mseeds_nc, scan_mseeds_sc


# ============================================================
# Configuration
# ============================================================

CHANNEL_PRIORITY = [
    "HH", "BH", "EH", "SH", "DP", "EP", "HN"
]

VALID_COMPONENTS = [
    "3", "2", "1", "E", "N", "Z"
]

LOCATION_PRIORITY = [
    "", "00", "10", "01", "20", "02",
    "30", "03", "40", "04", "50", "05",
    "60", "06", "70", "07", "80", "08",
    "90", "09"
]

CHANNEL_PRIORITY_MAP = {
    channel: i
    for i, channel in enumerate(CHANNEL_PRIORITY)
}

LOCATION_PRIORITY_MAP = {
    location: i
    for i, location in enumerate(LOCATION_PRIORITY)
}

STREAM_COLUMNS = [
    "network",
    "station",
    "location",
    "instrument",
]

CACHE_COLUMNS = STREAM_COLUMNS + ["component"]

GEOD = Geod(ellps="WGS84")


# ============================================================
# Arguments
# ============================================================

def get_args_parser():

    parser = argparse.ArgumentParser(
        description=(
            "Search nearby stations for earthquake groups "
            "based on distance and waveform availability."
        )
    )

    parser.add_argument(
        "--stations_csv",
        type=str,
        default=(
            "/Users/chrisdingjyunlin/Documents/3. Academic/"
            "Projects_UCB/Cal_EQ_dvv_M5up/txt/stations.csv"
        ),
        help="Path to station metadata CSV.",
    )

    parser.add_argument(
        "--eq_csv",
        type=str,
        default=(
            "/Users/chrisdingjyunlin/Documents/3. Academic/"
            "Projects_UCB/Cal_EQ_dvv_M5up/txt/Cal_EQ_M5up.csv"
        ),
        help="Path to earthquake catalog CSV.",
    )

    parser.add_argument(
        "--max_group",
        type=int,
        default=90,
        help="Only process earthquake groups <= max_group.",
    )

    parser.add_argument(
        "--groups",
        type=int,
        nargs="+",
        default=None,
        help="Process only specified earthquake groups.",
    )

    parser.add_argument(
        "--n_stations",
        type=int,
        default=10,
        help="Number of nearest qualifying stations.",
    )

    parser.add_argument(
        "--min_availability",
        type=float,
        default=0.60,
        help="Minimum daily availability between 0 and 1.",
    )

    parser.add_argument(
        "--months_before",
        type=int,
        default=6,
        help="Months before the earliest event.",
    )

    parser.add_argument(
        "--months_after",
        type=int,
        default=6,
        help="Months after the latest event.",
    )

    parser.add_argument(
        "--max_distance",
        type=float,
        default=None,
        help="Optional maximum station distance in km.",
    )

    parser.add_argument(
        "--component_mode",
        type=str,
        choices=["any", "vertical", "three"],
        default="any",
        help=(
            "any: at least one component; "
            "vertical: Z or 3; "
            "three: complete ENZ or 123."
        ),
    )

    parser.add_argument(
        "--project",
        type=str,
        default="M5eq",
        help="Project name.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(
            Path(__file__).parent / "output_availability"
        ),
        help="Directory for output files and figures.",
    )

    parser.add_argument(
        "--cache_dir",
        type=str,
        default=str(
            Path(__file__).parent / "cache_aws_availability"
        ),
        help="Directory for cached AWS availability.",
    )

    parser.add_argument(
        "--refresh_cache",
        action="store_true",
        help="Rescan AWS instead of using cached results.",
    )

    parser.add_argument(
        "--clip_to_today",
        action="store_true",
        help="Exclude future and incomplete UTC days.",
    )

    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="Maximum AWS scanning attempts per archive.",
    )

    parser.add_argument(
        "--show_plot",
        action="store_true",
        help="Display figures in addition to saving them.",
    )

    return parser


# ============================================================
# UTC date utilities
# ============================================================

def get_today_utc():

    return (
        pd.Timestamp.now(tz="UTC")
        .tz_localize(None)
        .normalize()
    )


# ============================================================
# Load station metadata
# ============================================================

def load_station_metadata(stations_csv):

    stations = pd.read_csv(
        stations_csv,
        dtype={
            "network": str,
            "station": str,
            "location": str,
            "channel": str,
        },
        keep_default_na=False,
    )

    stations["location"] = stations["location"].fillna("")

    stations["instrument"] = (
        stations["channel"].str[:2]
    )

    stations["longitude"] = pd.to_numeric(
        stations["longitude"],
        errors="coerce",
    )

    stations["latitude"] = pd.to_numeric(
        stations["latitude"],
        errors="coerce",
    )

    stations = stations[
        stations["instrument"].isin(CHANNEL_PRIORITY)
    ].copy()

    stations = stations.dropna(
        subset=[
            "longitude",
            "latitude",
        ]
    )

    stations = stations[
        (stations["network"] != "")
        & (stations["station"] != "")
        & stations["longitude"].between(-180, 180)
        & stations["latitude"].between(-90, 90)
    ].copy()

    # Retain all station-location-instrument combinations.
    # Select the preferred instrument only after evaluating
    # its temporal availability.

    stations = (
        stations
        .groupby(
            STREAM_COLUMNS,
            as_index=False,
        )
        .agg(
            longitude=("longitude", "first"),
            latitude=("latitude", "first"),
        )
    )

    n_unique_stations = len(
        stations[
            ["network", "station"]
        ].drop_duplicates()
    )

    print("\nStation metadata")
    print("-" * 70)

    print(
        f"Unique stations: {n_unique_stations}"
    )

    print(
        "Station-location-instrument combinations: "
        f"{len(stations)}"
    )

    return stations


# ============================================================
# Load earthquake groups
# ============================================================

def load_earthquake_groups(
    eq_csv,
    max_group,
    selected_groups,
    months_before,
    months_after,
    clip_to_today,
):

    eq = pd.read_csv(eq_csv)

    eq["time"] = pd.to_datetime(
        eq["time"],
        format="mixed",
        utc=True,
        errors="raise",
    ).dt.tz_convert(None)

    eq["group"] = pd.to_numeric(
        eq["group"],
        errors="raise",
    ).astype(int)

    for col in [
        "longitude",
        "latitude",
        "mag",
    ]:

        eq[col] = pd.to_numeric(
            eq[col],
            errors="raise",
        )

    eq = eq.dropna(
        subset=[
            "time",
            "longitude",
            "latitude",
            "mag",
        ]
    )

    eq = eq[
        eq["group"] <= max_group
    ].copy()

    if selected_groups is not None:

        eq = eq[
            eq["group"].isin(selected_groups)
        ].copy()

    yesterday = (
        get_today_utc()
        - pd.Timedelta(days=1)
    )

    group_records = []

    for group, sub in eq.groupby("group"):

        sub = sub.sort_values("time")

        earliest_event = sub["time"].min()
        latest_event = sub["time"].max()

        # Observation window:
        # earliest earthquake - months_before
        # latest earthquake + months_after

        start_date = (
            earliest_event
            - pd.DateOffset(months=months_before)
        ).normalize()

        requested_end_date = (
            latest_event
            + pd.DateOffset(months=months_after)
        ).normalize()

        end_date = requested_end_date

        if clip_to_today:

            end_date = min(
                end_date,
                yesterday,
            )

        if end_date < start_date:

            print(
                f"WARNING: Skipping group {group}: "
                "invalid observation period."
            )

            continue

        # Magnitude-weighted group center.

        center_lon = np.average(
            sub["longitude"].to_numpy(),
            weights=sub["mag"].to_numpy(),
        )

        center_lat = np.average(
            sub["latitude"].to_numpy(),
            weights=sub["mag"].to_numpy(),
        )

        dates = pd.date_range(
            start=start_date,
            end=end_date,
            freq="D",
        )

        event_names = (
            sub["place"].tolist()
            if "place" in sub.columns
            else [""] * len(sub)
        )

        event_ids = (
            sub["id"].tolist()
            if "id" in sub.columns
            else [""] * len(sub)
        )

        group_records.append({
            "group": int(group),
            "longitude": center_lon,
            "latitude": center_lat,
            "earliest_event": earliest_event,
            "latest_event": latest_event,
            "start_date": start_date,
            "end_date": end_date,
            "requested_end_date": requested_end_date,
            "n_days": len(dates),
            "n_events": len(sub),
            "max_mag": sub["mag"].max(),
            "event_times": sub["time"].tolist(),
            "event_magnitudes": sub["mag"].tolist(),
            "event_names": event_names,
            "event_ids": event_ids,
        })

    return pd.DataFrame(group_records)


# ============================================================
# Calculate geodesic station distances
# ============================================================

def calculate_station_distances(
    stations,
    center_lon,
    center_lat,
    max_distance=None,
):

    stations = stations.copy()

    _, _, distances_m = GEOD.inv(
        np.full(len(stations), center_lon),
        np.full(len(stations), center_lat),
        stations["longitude"].to_numpy(),
        stations["latitude"].to_numpy(),
    )

    stations["distance"] = (
        distances_m / 1000.0
    )

    if max_distance is not None:

        stations = stations[
            stations["distance"] <= max_distance
        ].copy()

    stations = stations.sort_values(
        ["distance", "network", "station"]
    ).reset_index(drop=True)

    return stations


# ============================================================
# Scan AWS waveform availability for one day
# ============================================================

def scan_daily_availability(
    date,
    cache_dir,
    refresh_cache=False,
    max_retries=3,
):

    year = date.strftime("%Y")
    jday = date.strftime("%j")

    # Do not scan future dates or the current
    # incomplete UTC day.

    if date >= get_today_utc():

        return pd.DataFrame(
            columns=CACHE_COLUMNS
        )

    cache_dir_year = cache_dir / year

    cache_dir_year.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_file = (
        cache_dir_year
        / f"availability_{year}_{jday}.csv.gz"
    )

    # --------------------------------------------------------
    # Load previously cached AWS scanning results
    # --------------------------------------------------------

    if cache_file.exists() and not refresh_cache:

        daily = pd.read_csv(
            cache_file,
            dtype=str,
            keep_default_na=False,
        )

        return daily[CACHE_COLUMNS]

    # --------------------------------------------------------
    # Scan NCEDC and SCEDC
    # --------------------------------------------------------

    all_records = []

    scanners = {
        "NCEDC": scan_mseeds_nc,
        "SCEDC": scan_mseeds_sc,
    }

    for source, scanner in scanners.items():

        for attempt in range(
            1,
            max_retries + 1,
        ):

            try:

                records = scanner(
                    target_year=year,
                    target_jday=jday,
                )

                records = [
                    record
                    for record in records
                    if record is not None
                ]

                all_records.extend(records)

                break

            except Exception as exc:

                tqdm.write(
                    f"{source}: {year}-{jday}, "
                    f"attempt {attempt}/{max_retries}: "
                    f"{exc}"
                )

                if attempt == max_retries:

                    raise RuntimeError(
                        f"Failed to scan {source} "
                        f"on {year}-{jday}."
                    ) from exc

                time.sleep(2 ** attempt)

    # --------------------------------------------------------
    # Extract daily station availability
    # --------------------------------------------------------

    if not all_records:

        daily = pd.DataFrame(
            columns=CACHE_COLUMNS
        )

    else:

        daily = pd.DataFrame(all_records)

        daily["location"] = (
            daily["location"].fillna("")
        )

        daily["year"] = (
            daily["year"]
            .astype(str)
            .str.zfill(4)
        )

        daily["jday"] = (
            daily["jday"]
            .astype(str)
            .str.zfill(3)
        )

        # Ensure that only files belonging to the
        # requested date are retained.

        daily = daily[
            (daily["year"] == year)
            & (daily["jday"] == jday)
        ].copy()

        daily = daily[
            daily["instrument"].isin(CHANNEL_PRIORITY)
            & daily["component"].isin(VALID_COMPONENTS)
        ].copy()

        daily = (
            daily[CACHE_COLUMNS]
            .dropna(
                subset=[
                    "network",
                    "station",
                    "instrument",
                    "component",
                ]
            )
            .drop_duplicates()
            .sort_values(CACHE_COLUMNS)
            .reset_index(drop=True)
        )

    # --------------------------------------------------------
    # Save daily scanning results
    # --------------------------------------------------------

    # Only write the cache after both AWS archives
    # have been scanned without raising an exception.

    temporary_file = cache_file.with_name(
        cache_file.name + ".tmp"
    )

    daily.to_csv(
        temporary_file,
        index=False,
        compression="gzip",
    )

    temporary_file.replace(cache_file)

    return daily


# ============================================================
# Determine available streams on a given day
# ============================================================

def get_available_daily_streams(
    daily,
    component_mode="any",
):

    if daily.empty:

        return pd.DataFrame(
            columns=STREAM_COLUMNS
        )

    # --------------------------------------------------------
    # At least one valid component
    # --------------------------------------------------------

    if component_mode == "any":

        available = (
            daily[STREAM_COLUMNS]
            .drop_duplicates()
        )

    # --------------------------------------------------------
    # Vertical component
    # --------------------------------------------------------

    elif component_mode == "vertical":

        available = (
            daily[
                daily["component"].isin(
                    ["Z", "3"]
                )
            ][STREAM_COLUMNS]
            .drop_duplicates()
        )

    # --------------------------------------------------------
    # Three-component waveforms
    # --------------------------------------------------------

    elif component_mode == "three":

        grouped = (
            daily
            .groupby(STREAM_COLUMNS)["component"]
            .agg(set)
            .reset_index()
        )

        valid = grouped["component"].apply(
            lambda components: (
                {"E", "N", "Z"}.issubset(components)
                or
                {"1", "2", "3"}.issubset(components)
            )
        )

        available = grouped.loc[
            valid,
            STREAM_COLUMNS,
        ]

    else:

        raise ValueError(
            f"Unknown component mode: {component_mode}"
        )

    return available.reset_index(drop=True)


# ============================================================
# Build global daily availability index
# ============================================================

def build_availability_index(
    all_dates,
    stations,
    cache_dir,
    component_mode,
    refresh_cache,
    max_retries,
):

    # Structure:
    #
    # availability_index[
    #     (network, station, location, instrument)
    # ] = array of available ordinal dates

    availability_index = {}

    valid_streams = set(
        stations[STREAM_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    )

    # Future dates remain part of the requested
    # observation window, but are not scanned.

    scan_dates = all_dates[
        all_dates < get_today_utc()
    ]

    print("\nAWS waveform availability")
    print("-" * 70)

    print(
        f"Requested unique dates: {len(all_dates)}"
    )

    print(
        f"Scannable completed UTC dates: {len(scan_dates)}"
    )

    print(
        f"First scan date: "
        f"{scan_dates[0]:%Y-%m-%d}"
        if len(scan_dates)
        else "No completed UTC dates to scan."
    )

    if len(scan_dates):

        print(
            f"Last scan date: "
            f"{scan_dates[-1]:%Y-%m-%d}"
        )

    for date in tqdm(
        scan_dates,
        desc="Scanning AWS",
        unit="day",
    ):

        daily = scan_daily_availability(
            date=date,
            cache_dir=cache_dir,
            refresh_cache=refresh_cache,
            max_retries=max_retries,
        )

        available = get_available_daily_streams(
            daily=daily,
            component_mode=component_mode,
        )

        day_number = date.toordinal()

        for stream in available.itertuples(
            index=False,
            name=None,
        ):

            # Only retain streams with station metadata.

            if stream not in valid_streams:

                continue

            availability_index.setdefault(
                stream,
                [],
            ).append(day_number)

    # Convert lists into sorted NumPy arrays for
    # efficient temporal availability calculations.

    availability_index = {
        stream: np.unique(
            np.asarray(
                dates,
                dtype=np.int32,
            )
        )
        for stream, dates in availability_index.items()
    }

    print(
        "\nAvailable station-location-instrument "
        f"combinations: {len(availability_index)}"
    )

    return availability_index


# ============================================================
# Calculate availability for each earthquake group
# ============================================================

def calculate_group_availability(
    stations,
    availability_index,
    start_date,
    end_date,
):

    stations = stations.copy()

    start_day = start_date.toordinal()
    end_day = end_date.toordinal()

    n_total_days = (
        end_day - start_day + 1
    )

    available_days = []

    for stream in stations[
        STREAM_COLUMNS
    ].itertuples(
        index=False,
        name=None,
    ):

        dates = availability_index.get(stream)

        if dates is None:

            available_days.append(0)

            continue

        # Find the number of available days inside
        # the requested observation period.

        left = np.searchsorted(
            dates,
            start_day,
            side="left",
        )

        right = np.searchsorted(
            dates,
            end_day,
            side="right",
        )

        available_days.append(
            int(right - left)
        )

    stations["n_available_days"] = available_days

    stations["n_total_days"] = n_total_days

    stations["availability"] = (
        stations["n_available_days"]
        / n_total_days
    )

    stations["availability_percentage"] = (
        stations["availability"] * 100.0
    )

    stations["channel_priority"] = (
        stations["instrument"]
        .map(CHANNEL_PRIORITY_MAP)
    )

    stations["location_priority"] = (
        stations["location"]
        .map(LOCATION_PRIORITY_MAP)
        .fillna(len(LOCATION_PRIORITY))
    )

    return stations


# ============================================================
# Select nearest stations satisfying availability threshold
# ============================================================

def select_nearby_available_stations(
    stations,
    n_stations=10,
    min_availability=0.60,
):

    # First filter by temporal availability.

    eligible = stations[
        stations["availability"] >= min_availability
    ].copy()

    # Select one instrument and location per station.
    #
    # Priorities:
    #   1. Preferred instrument
    #   2. Higher temporal availability
    #   3. Preferred location code

    eligible = eligible.sort_values(
        by=[
            "network",
            "station",
            "channel_priority",
            "availability",
            "location_priority",
            "location",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            True,
            True,
        ],
    )

    eligible = eligible.drop_duplicates(
        subset=[
            "network",
            "station",
        ],
        keep="first",
    )

    # Sort qualifying stations by distance.

    eligible = eligible.sort_values(
        by=[
            "distance",
            "availability",
            "network",
            "station",
        ],
        ascending=[
            True,
            False,
            True,
            True,
        ],
    )

    selected = (
        eligible
        .head(n_stations)
        .copy()
        .reset_index(drop=True)
    )

    selected["rank"] = (
        np.arange(len(selected)) + 1
    )

    selected["station_id"] = (
        selected["network"]
        + "."
        + selected["station"]
        + "."
        + selected["location"]
        + "."
        + selected["instrument"]
    )

    return selected


# ============================================================
# Generate daily availability matrix
# ============================================================

def generate_availability_matrix(
    selected,
    dates,
    availability_index,
):

    date_numbers = np.asarray(
        [
            date.toordinal()
            for date in dates
        ],
        dtype=np.int32,
    )

    matrix = np.zeros(
        (
            len(selected),
            len(dates),
        ),
        dtype=bool,
    )

    for i, stream in enumerate(
        selected[STREAM_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    ):

        available_dates = availability_index.get(
            stream,
            np.array(
                [],
                dtype=np.int32,
            ),
        )

        matrix[i, :] = np.isin(
            date_numbers,
            available_dates,
        )

    return matrix


# ============================================================
# Convert available days into contiguous intervals
# ============================================================

def get_contiguous_intervals(
    dates,
    available,
):

    available = np.asarray(
        available,
        dtype=bool,
    )

    padded = np.concatenate([
        [False],
        available,
        [False],
    ])

    changes = np.diff(
        padded.astype(int)
    )

    starts = np.flatnonzero(
        changes == 1
    )

    ends = np.flatnonzero(
        changes == -1
    )

    intervals = []

    for start, end in zip(
        starts,
        ends,
    ):

        start_num = mdates.date2num(
            dates[start].to_pydatetime()
        )

        duration = int(
            end - start
        )

        intervals.append(
            (start_num, duration)
        )

    return intervals


# ============================================================
# Plot station availability
# ============================================================

def plot_group_availability(
    selected,
    dates,
    matrix,
    group_info,
    output_path,
    min_availability,
    component_mode,
    show_plot=False,
):

    group = int(
        group_info["group"]
    )

    n_stations = len(selected)

    fig, ax = plt.subplots(
        figsize=(
            16,
            max(
                4.5,
                0.50 * n_stations + 2.5,
            ),
        ),
        dpi=150,
    )

    start_num = mdates.date2num(
        dates[0].to_pydatetime()
    )

    n_days = len(dates)

    labels = []

    # --------------------------------------------------------
    # Plot availability bars for each station
    # --------------------------------------------------------

    for i, row in selected.iterrows():

        # Background: complete observation period.

        ax.broken_barh(
            [
                (start_num, n_days)
            ],
            (i - 0.35, 0.70),
            facecolors="lightgray",
            edgecolors="none",
            alpha=0.5,
        )

        # Foreground: contiguous available intervals.

        intervals = get_contiguous_intervals(
            dates=dates,
            available=matrix[i, :],
        )

        if intervals:

            ax.broken_barh(
                intervals,
                (i - 0.35, 0.70),
                facecolors="steelblue",
                edgecolors="none",
            )

        # Station label:
        # network.station.channel (distance, availability)

        station_label = (
            f"{row['network']}."
            f"{row['station']}."
            f"{row['instrument']} "
            f"({row['distance']:.1f} km, "
            f"{row['availability_percentage']:.1f}%)"
        )

        labels.append(
            station_label
        )

    # --------------------------------------------------------
    # Mark earthquake occurrence times
    # --------------------------------------------------------

    for event_time, magnitude in zip(
        group_info["event_times"],
        group_info["event_magnitudes"],
    ):

        ax.axvline(
            event_time,
            color="red",
            linestyle="--",
            linewidth=0.9,
            alpha=0.75,
            zorder=5,
        )

    # --------------------------------------------------------
    # Mark future and incomplete UTC dates
    # --------------------------------------------------------

    today = get_today_utc()

    has_unobserved_dates = (
        dates[-1] >= today
    )

    if has_unobserved_dates:

        ax.axvspan(
            max(today, dates[0]),
            dates[-1] + pd.Timedelta(days=1),
            color="orange",
            alpha=0.15,
            zorder=1,
        )

    # --------------------------------------------------------
    # Y-axis configuration
    # --------------------------------------------------------

    ax.set_yticks(
        np.arange(n_stations)
    )

    ax.set_yticklabels(
        labels,
        fontsize=10,
    )

    if n_stations > 0:

        # Put the nearest station at the top.

        ax.set_ylim(
            n_stations - 0.5,
            -0.5,
        )

    else:

        ax.set_yticks([])

        ax.text(
            0.5,
            0.5,
            (
                "No stations satisfy the "
                "availability requirement"
            ),
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
        )

    # --------------------------------------------------------
    # X-axis configuration
    # --------------------------------------------------------

    ax.set_xlim(
        dates[0],
        dates[-1] + pd.Timedelta(days=1),
    )

    locator = mdates.AutoDateLocator(
        minticks=5,
        maxticks=12,
    )

    ax.xaxis.set_major_locator(
        locator
    )

    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(
            locator
        )
    )

    ax.tick_params(
        axis="x",
        labelsize=10,
    )

    ax.set_xlabel(
        "Date (UTC)",
        fontsize=12,
    )

    ax.set_ylabel(
        "Station",
        fontsize=12,
    )

    # --------------------------------------------------------
    # Figure title
    # --------------------------------------------------------

    ax.set_title(
        f"Group {group}: Station waveform availability\n"
        f"{dates[0]:%Y-%m-%d} to "
        f"{dates[-1]:%Y-%m-%d} | "
        f"{group_info['n_events']} earthquakes | "
        f"Maximum M{group_info['max_mag']:.2f}\n"
        f"Selected stations: {n_stations} | "
        f"Minimum availability: "
        f"{min_availability * 100:.0f}% | "
        f"Component mode: {component_mode}",
        fontsize=12,
        pad=15,
    )

    ax.grid(
        axis="x",
        linestyle=":",
        linewidth=0.6,
        alpha=0.5,
    )

    ax.set_axisbelow(True)

    # --------------------------------------------------------
    # Legend
    # --------------------------------------------------------

    legend_handles = [
        Patch(
            facecolor="steelblue",
            label="Available data",
        ),
        Patch(
            facecolor="lightgray",
            label="Unavailable data",
        ),
        Line2D(
            [0],
            [0],
            color="red",
            linestyle="--",
            label="Earthquake",
        ),
    ]

    if has_unobserved_dates:

        legend_handles.append(
            Patch(
                facecolor="orange",
                alpha=0.15,
                label="Future / incomplete UTC days",
            )
        )

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=10,
    )

    fig.tight_layout()

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    if show_plot:

        plt.show()

    plt.close(fig)


# ============================================================
# Write selected station list
# ============================================================

def write_local_station_list(
    selected,
    project,
    output_path,
):

    local = selected[
        [
            "network",
            "station",
            "distance",
        ]
    ].copy()

    local.insert(
        0,
        "project",
        project,
    )

    local.to_csv(
        output_path,
        index=False,
        float_format="%.3f",
    )


# ============================================================
# Write detailed station availability
# ============================================================

def write_station_availability(
    selected,
    output_path,
):

    columns = [
        "rank",
        "network",
        "station",
        "location",
        "instrument",
        "station_id",
        "longitude",
        "latitude",
        "distance",
        "n_available_days",
        "n_total_days",
        "availability",
        "availability_percentage",
    ]

    details = selected[
        columns
    ].copy()

    details.to_csv(
        output_path,
        index=False,
        float_format="%.6f",
    )


# ============================================================
# Write daily availability matrix
# ============================================================

def write_daily_availability(
    selected,
    dates,
    matrix,
    output_path,
):

    matrix_df = pd.DataFrame(
        matrix.T.astype(np.uint8),
        columns=selected[
            "station_id"
        ].tolist(),
        index=dates,
    )

    matrix_df.index.name = "date"

    matrix_df.to_csv(
        output_path,
        date_format="%Y-%m-%d",
    )


# ============================================================
# Write earthquake information
# ============================================================

def write_group_events(
    group_info,
    output_path,
):

    event_df = pd.DataFrame({
        "event_id": group_info["event_ids"],
        "time": group_info["event_times"],
        "magnitude": group_info["event_magnitudes"],
        "place": group_info["event_names"],
    })

    event_df.to_csv(
        output_path,
        index=False,
    )


# ============================================================
# Write all group outputs
# ============================================================

def write_group_outputs(
    selected,
    candidates,
    dates,
    matrix,
    group_info,
    project,
    output_dir,
):

    group = int(
        group_info["group"]
    )

    # --------------------------------------------------------
    # Local station list
    # --------------------------------------------------------

    write_local_station_list(
        selected=selected,
        project=project,
        output_path=(
            output_dir
            / f"local_station_list_{project}_{group}.txt"
        ),
    )

    # --------------------------------------------------------
    # Detailed selected-station availability
    # --------------------------------------------------------

    write_station_availability(
        selected=selected,
        output_path=(
            output_dir
            / f"station_availability_{project}_{group}.csv"
        ),
    )

    # --------------------------------------------------------
    # All candidate stations
    # --------------------------------------------------------

    candidates = candidates.sort_values(
        [
            "distance",
            "channel_priority",
            "availability",
        ],
        ascending=[
            True,
            True,
            False,
        ],
    )

    candidates.to_csv(
        output_dir
        / f"station_candidates_{project}_{group}.csv",
        index=False,
        float_format="%.6f",
    )

    # --------------------------------------------------------
    # Daily availability matrix
    # --------------------------------------------------------

    write_daily_availability(
        selected=selected,
        dates=dates,
        matrix=matrix,
        output_path=(
            output_dir
            / f"daily_availability_{project}_{group}.csv"
        ),
    )

    # --------------------------------------------------------
    # Earthquake information
    # --------------------------------------------------------

    write_group_events(
        group_info=group_info,
        output_path=(
            output_dir
            / f"earthquake_events_{project}_{group}.csv"
        ),
    )


# ============================================================
# Main
# ============================================================

def main():

    args = get_args_parser().parse_args()

    # --------------------------------------------------------
    # Validate arguments
    # --------------------------------------------------------

    if not 0 <= args.min_availability <= 1:

        raise ValueError(
            "min_availability must be between 0 and 1."
        )

    if args.n_stations < 1:

        raise ValueError(
            "n_stations must be at least 1."
        )

    if min(
        args.months_before,
        args.months_after,
    ) < 0:

        raise ValueError(
            "Month offsets must be nonnegative."
        )

    if args.max_retries < 1:

        raise ValueError(
            "max_retries must be at least 1."
        )

    if (
        args.max_distance is not None
        and args.max_distance <= 0
    ):

        raise ValueError(
            "max_distance must be positive."
        )

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_dir = Path(
        args.cache_dir
    )

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Print configuration
    # --------------------------------------------------------

    print("=" * 70)

    print(
        "Earthquake group station availability analysis"
    )

    print("=" * 70)

    print(
        f"Project: {args.project}"
    )

    print(
        f"Number of stations: {args.n_stations}"
    )

    print(
        f"Minimum availability: "
        f"{args.min_availability * 100:.1f}%"
    )

    print(
        f"Months before earliest event: "
        f"{args.months_before}"
    )

    print(
        f"Months after latest event: "
        f"{args.months_after}"
    )

    print(
        f"Component mode: {args.component_mode}"
    )

    print(
        f"Maximum distance: {args.max_distance}"
    )

    print(
        f"Clip to completed UTC days: "
        f"{args.clip_to_today}"
    )

    print(
        f"Output directory: {output_dir}"
    )

    print(
        f"Cache directory: {cache_dir}"
    )

    # --------------------------------------------------------
    # Load station metadata
    # --------------------------------------------------------

    stations = load_station_metadata(
        args.stations_csv
    )

    if stations.empty:

        raise ValueError(
            "No valid stations found in station metadata."
        )

    # --------------------------------------------------------
    # Load earthquake groups
    # --------------------------------------------------------

    groups = load_earthquake_groups(
        eq_csv=args.eq_csv,
        max_group=args.max_group,
        selected_groups=args.groups,
        months_before=args.months_before,
        months_after=args.months_after,
        clip_to_today=args.clip_to_today,
    )

    if groups.empty:

        print(
            "No valid earthquake groups found."
        )

        return

    print("\nEarthquake groups")
    print("-" * 70)

    print(
        f"Number of earthquake groups: {len(groups)}"
    )

    print(
        groups[[
            "group",
            "n_events",
            "max_mag",
            "start_date",
            "end_date",
            "n_days",
        ]].to_string(index=False)
    )

    # --------------------------------------------------------
    # Collect unique dates across all earthquake groups
    # --------------------------------------------------------

    all_dates = pd.DatetimeIndex([])

    for _, group_info in groups.iterrows():

        dates = pd.date_range(
            start=group_info["start_date"],
            end=group_info["end_date"],
            freq="D",
        )

        all_dates = all_dates.union(
            dates
        )

    all_dates = all_dates.sort_values()

    # --------------------------------------------------------
    # Scan AWS only once per unique date
    # --------------------------------------------------------

    availability_index = build_availability_index(
        all_dates=all_dates,
        stations=stations,
        cache_dir=cache_dir,
        component_mode=args.component_mode,
        refresh_cache=args.refresh_cache,
        max_retries=args.max_retries,
    )

    # --------------------------------------------------------
    # Process individual earthquake groups
    # --------------------------------------------------------

    summary_records = []

    for _, group_info in groups.iterrows():

        group = int(
            group_info["group"]
        )

        print("\n" + "=" * 70)

        print(
            f"Processing Group {group}"
        )

        print("=" * 70)

        print(
            f"Group center: "
            f"({group_info['longitude']:.5f}, "
            f"{group_info['latitude']:.5f})"
        )

        print(
            f"Earliest earthquake: "
            f"{group_info['earliest_event']}"
        )

        print(
            f"Latest earthquake: "
            f"{group_info['latest_event']}"
        )

        print(
            f"Observation period: "
            f"{group_info['start_date']:%Y-%m-%d} to "
            f"{group_info['end_date']:%Y-%m-%d}"
        )

        print(
            f"Total days: {group_info['n_days']}"
        )

        print(
            f"Number of earthquakes: "
            f"{group_info['n_events']}"
        )

        print(
            f"Maximum magnitude: "
            f"{group_info['max_mag']:.2f}"
        )

        # ----------------------------------------------------
        # Calculate station distances
        # ----------------------------------------------------

        candidates = calculate_station_distances(
            stations=stations,
            center_lon=group_info["longitude"],
            center_lat=group_info["latitude"],
            max_distance=args.max_distance,
        )

        # ----------------------------------------------------
        # Calculate temporal availability
        # ----------------------------------------------------

        candidates = calculate_group_availability(
            stations=candidates,
            availability_index=availability_index,
            start_date=group_info["start_date"],
            end_date=group_info["end_date"],
        )

        # ----------------------------------------------------
        # Select nearest qualifying stations
        # ----------------------------------------------------

        selected = select_nearby_available_stations(
            stations=candidates,
            n_stations=args.n_stations,
            min_availability=args.min_availability,
        )

        print(
            f"\nSelected stations: {len(selected)}"
        )

        if len(selected) < args.n_stations:

            print(
                f"WARNING: Only {len(selected)} stations "
                "satisfy the selection criteria."
            )

        display_columns = [
            "rank",
            "network",
            "station",
            "location",
            "instrument",
            "distance",
            "n_available_days",
            "n_total_days",
            "availability_percentage",
        ]

        print(
            selected[display_columns]
            .round({
                "distance": 2,
                "availability_percentage": 2,
            })
            .to_string(index=False)
        )

        # ----------------------------------------------------
        # Generate daily availability matrix
        # ----------------------------------------------------

        dates = pd.date_range(
            start=group_info["start_date"],
            end=group_info["end_date"],
            freq="D",
        )

        matrix = generate_availability_matrix(
            selected=selected,
            dates=dates,
            availability_index=availability_index,
        )

        # Verify consistency between calculated
        # availability and the availability matrix.

        assert np.array_equal(
            matrix.sum(axis=1),
            selected[
                "n_available_days"
            ].to_numpy(),
        ), (
            f"Availability inconsistency "
            f"for Group {group}"
        )

        # ----------------------------------------------------
        # Write output files
        # ----------------------------------------------------

        write_group_outputs(
            selected=selected,
            candidates=candidates,
            dates=dates,
            matrix=matrix,
            group_info=group_info,
            project=args.project,
            output_dir=output_dir,
        )

        # ----------------------------------------------------
        # Plot station availability
        # ----------------------------------------------------

        figure_path = (
            output_dir
            / f"availability_{args.project}_{group}.png"
        )

        plot_group_availability(
            selected=selected,
            dates=dates,
            matrix=matrix,
            group_info=group_info,
            output_path=figure_path,
            min_availability=args.min_availability,
            component_mode=args.component_mode,
            show_plot=args.show_plot,
        )

        print(
            f"\nSaved availability plot: {figure_path}"
        )

        # ----------------------------------------------------
        # Group summary
        # ----------------------------------------------------

        summary_records.append({
            "group": group,
            "longitude": group_info["longitude"],
            "latitude": group_info["latitude"],
            "n_events": group_info["n_events"],
            "max_mag": group_info["max_mag"],
            "earliest_event": (
                group_info["earliest_event"]
            ),
            "latest_event": (
                group_info["latest_event"]
            ),
            "start_date": group_info["start_date"],
            "end_date": group_info["end_date"],
            "requested_end_date": (
                group_info["requested_end_date"]
            ),
            "n_total_days": len(dates),
            "n_selected_stations": len(selected),
            "closest_distance": (
                selected["distance"].min()
            ),
            "farthest_distance": (
                selected["distance"].max()
            ),
            "mean_availability": (
                selected[
                    "availability_percentage"
                ].mean()
            ),
            "min_availability": (
                selected[
                    "availability_percentage"
                ].min()
            ),
            "max_availability": (
                selected[
                    "availability_percentage"
                ].max()
            ),
            "component_mode": args.component_mode,
        })

    # --------------------------------------------------------
    # Save summary for all processed groups
    # --------------------------------------------------------

    summary = pd.DataFrame(
        summary_records
    )

    summary_path = (
        output_dir
        / f"group_summary_{args.project}.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        float_format="%.6f",
    )

    print("\n" + "=" * 70)

    print(
        "All earthquake groups completed."
    )

    print("=" * 70)

    print(
        f"Output directory: {output_dir}"
    )

    print(
        f"Cache directory: {cache_dir}"
    )

    print(
        f"Group summary: {summary_path}"
    )


if __name__ == "__main__":

    main()

