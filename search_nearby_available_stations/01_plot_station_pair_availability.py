import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Arguments
# ============================================================

def get_args_parser():

    parser = argparse.ArgumentParser(
        description="Plot station-pair availability matrices."
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default=str(
            Path(__file__).parent / "output_availability"
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--project",
        type=str,
        default="M5eq",
    )

    parser.add_argument(
        "--groups",
        type=int,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--vmin",
        type=float,
        default=0,
    )

    parser.add_argument(
        "--vmax",
        type=float,
        default=100,
    )

    parser.add_argument(
        "--cmap",
        type=str,
        default="viridis",
    )

    parser.add_argument(
        "--show_distance",
        action="store_true",
    )

    parser.add_argument(
        "--show_plot",
        action="store_true",
    )

    return parser


# ============================================================
# Calculate station-pair availability
# ============================================================

def calculate_pair_availability(df):

    # Convert to int64 to avoid integer overflow
    # during matrix multiplication.

    A = df.to_numpy(dtype=np.int64)

    n_days = len(df)

    if n_days == 0:
        raise ValueError("Empty daily availability matrix.")

    # Number of days with simultaneous availability.

    pair_available_days = A.T @ A

    # Percentage of the complete observation period.

    pair_availability = (
        pair_available_days / n_days * 100.0
    )

    pair_available_days_df = pd.DataFrame(
        pair_available_days,
        index=df.columns,
        columns=df.columns,
    )

    pair_availability_df = pd.DataFrame(
        pair_availability,
        index=df.columns,
        columns=df.columns,
    )

    return (
        pair_available_days_df,
        pair_availability_df,
    )


# ============================================================
# Generate station labels
# ============================================================

def generate_station_labels(
    station_ids,
    station_metadata=None,
    show_distance=False,
):

    labels = []

    for station_id in station_ids:

        network, station, location, instrument = (
            station_id.split(".")
        )

        label = (
            f"{network}.{station}.{instrument}"
        )

        if show_distance and station_metadata is not None:

            if station_id in station_metadata.index:

                distance = station_metadata.loc[
                    station_id,
                    "distance",
                ]

                label += f" ({distance:.1f} km)"

        labels.append(label)

    return labels


# ============================================================
# Plot station-pair availability matrix
# ============================================================

def plot_pair_availability(
    pair_availability_df,
    labels,
    group,
    start_date,
    end_date,
    n_days,
    output_path,
    vmin=0,
    vmax=100,
    cmap="viridis",
    show_plot=False,
):

    matrix = pair_availability_df.to_numpy()

    n_stations = len(labels)

    fig, ax = plt.subplots(
        figsize=(
            max(8, n_stations * 0.75 + 3),
            max(7, n_stations * 0.75 + 2),
        ),
        dpi=150,
    )

    # --------------------------------------------------------
    # Heatmap
    # --------------------------------------------------------

    im = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
        interpolation="nearest",
    )

    # --------------------------------------------------------
    # Axis labels
    # --------------------------------------------------------

    ax.set_xticks(
        np.arange(n_stations)
    )

    ax.set_yticks(
        np.arange(n_stations)
    )

    ax.set_xticklabels(
        labels,
        fontsize=10,
        rotation=45,
        ha="left",
        rotation_mode="anchor",
    )

    ax.set_yticklabels(
        labels,
        fontsize=10,
    )

    ax.xaxis.tick_top()

    ax.tick_params(
        axis="both",
        which="major",
        length=0,
    )

    # --------------------------------------------------------
    # Annotate each cell
    # --------------------------------------------------------

    for i in range(n_stations):

        for j in range(n_stations):

            value = matrix[i, j]

            # Automatically select text color according
            # to the brightness of the background.

            rgba = im.cmap(
                im.norm(value)
            )

            brightness = (
                0.299 * rgba[0]
                + 0.587 * rgba[1]
                + 0.114 * rgba[2]
            )

            text_color = (
                "black"
                if brightness > 0.55
                else "white"
            )

            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=10,
                color=text_color,
                fontweight=(
                    "bold"
                    if i == j
                    else "normal"
                ),
            )

    # --------------------------------------------------------
    # Grid lines
    # --------------------------------------------------------

    ax.set_xticks(
        np.arange(
            -0.5,
            n_stations,
            1,
        ),
        minor=True,
    )

    ax.set_yticks(
        np.arange(
            -0.5,
            n_stations,
            1,
        ),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linestyle="-",
        linewidth=0.5,
        alpha=0.6,
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        top=False,
        left=False,
        right=False,
    )

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    cbar.set_label(
        "Simultaneous data availability (%)",
        fontsize=12,
    )

    cbar.ax.tick_params(
        labelsize=10
    )

    # --------------------------------------------------------
    # Figure title
    # --------------------------------------------------------

    ax.set_title(
        f"Group {group}: Station-pair availability\n"
        f"{start_date:%Y-%m-%d} to "
        f"{end_date:%Y-%m-%d} "
        f"({n_days} days)",
        fontsize=13,
        pad=20,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    if show_plot:
        plt.show()

    plt.close(fig)


# ============================================================
# Process individual earthquake group
# ============================================================

def process_group(
    input_file,
    output_dir,
    project,
    vmin,
    vmax,
    cmap,
    show_distance,
    show_plot,
):

    group = int(
        input_file.stem.split("_")[-1]
    )

    print("\n" + "=" * 70)
    print(f"Processing Group {group}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load daily availability matrix
    # --------------------------------------------------------

    df = pd.read_csv(
        input_file,
        index_col="date",
        parse_dates=True,
    )

    df = df.sort_index()

    if df.empty:

        print(
            f"Skipping Group {group}: "
            "No available stations or dates."
        )

        return

    if not df.index.is_unique:
        raise ValueError(
            f"Duplicate dates in {input_file}"
        )

    if not df.isin([0, 1]).all().all():
        raise ValueError(
            f"Non-binary availability values in {input_file}"
        )

    start_date = df.index.min()
    end_date = df.index.max()

    n_days = len(df)
    n_stations = len(df.columns)

    print(
        f"Observation period: "
        f"{start_date:%Y-%m-%d} to "
        f"{end_date:%Y-%m-%d}"
    )

    print(f"Number of days: {n_days}")
    print(f"Number of stations: {n_stations}")

    # --------------------------------------------------------
    # Calculate station-pair availability
    # --------------------------------------------------------

    (
        pair_available_days_df,
        pair_availability_df,
    ) = calculate_pair_availability(df)

    # --------------------------------------------------------
    # Verify diagonal elements
    # --------------------------------------------------------

    individual_availability = (
        df.mean(axis=0).to_numpy() * 100.0
    )

    assert np.allclose(
        np.diag(pair_availability_df),
        individual_availability,
    )

    assert np.allclose(
        pair_availability_df.to_numpy(),
        pair_availability_df.to_numpy().T,
    )

    # --------------------------------------------------------
    # Load station metadata
    # --------------------------------------------------------

    metadata_file = (
        input_file.parent
        / f"station_availability_{project}_{group}.csv"
    )

    station_metadata = None

    if metadata_file.exists():

        station_metadata = pd.read_csv(
            metadata_file,
            dtype={
                "network": str,
                "station": str,
                "location": str,
                "instrument": str,
                "station_id": str,
            },
            keep_default_na=False,
        )

        station_metadata = (
            station_metadata.set_index("station_id")
        )

    labels = generate_station_labels(
        station_ids=df.columns,
        station_metadata=station_metadata,
        show_distance=show_distance,
    )

    # --------------------------------------------------------
    # Save percentage matrix
    # --------------------------------------------------------

    percentage_file = (
        output_dir
        / f"pair_availability_{project}_{group}.csv"
    )

    pair_availability_df.to_csv(
        percentage_file,
        float_format="%.3f",
    )

    # --------------------------------------------------------
    # Save overlapping available days
    # --------------------------------------------------------

    available_days_file = (
        output_dir
        / f"pair_available_days_{project}_{group}.csv"
    )

    pair_available_days_df.to_csv(
        available_days_file,
    )

    # --------------------------------------------------------
    # Plot availability matrix
    # --------------------------------------------------------

    figure_file = (
        output_dir
        / f"pair_availability_{project}_{group}.png"
    )

    plot_pair_availability(
        pair_availability_df=pair_availability_df,
        labels=labels,
        group=group,
        start_date=start_date,
        end_date=end_date,
        n_days=n_days,
        output_path=figure_file,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        show_plot=show_plot,
    )

    # --------------------------------------------------------
    # Station-pair statistics
    # --------------------------------------------------------

    matrix = pair_availability_df.to_numpy()

    upper_indices = np.triu_indices(
        n_stations,
        k=1,
    )

    pair_values = matrix[upper_indices]

    print(
        "\nIndividual station availability (%)"
    )

    print(
        pd.Series(
            individual_availability,
            index=df.columns,
        ).round(2)
    )

    print(
        f"\nNumber of unique station pairs: "
        f"{len(pair_values)}"
    )

    if len(pair_values) > 0:

        print(
            f"Minimum pair availability: "
            f"{pair_values.min():.2f}%"
        )

        print(
            f"Maximum pair availability: "
            f"{pair_values.max():.2f}%"
        )

        print(
            f"Mean pair availability: "
            f"{pair_values.mean():.2f}%"
        )

        print(
            f"Median pair availability: "
            f"{np.median(pair_values):.2f}%"
        )

        print(
            f"Pairs with availability >= 60%: "
            f"{np.sum(pair_values >= 60)}"
            f"/{len(pair_values)}"
        )

    print("\nSaved files:")
    print(percentage_file)
    print(available_days_file)
    print(figure_file)


# ============================================================
# Main
# ============================================================

def main():

    args = get_args_parser().parse_args()

    input_dir = Path(args.input_dir)

    if args.output_dir is None:

        output_dir = (
            input_dir / "pair_availability"
        )

    else:

        output_dir = Path(
            args.output_dir
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not 0 <= args.vmin < args.vmax <= 100:

        raise ValueError(
            "Require 0 <= vmin < vmax <= 100."
        )

    # --------------------------------------------------------
    # Find all daily availability files
    # --------------------------------------------------------

    input_files = sorted(
        input_dir.glob(
            f"daily_availability_{args.project}_*.csv"
        ),
        key=lambda path: int(
            path.stem.split("_")[-1]
        ),
    )

    if args.groups is not None:

        input_files = [
            path
            for path in input_files
            if int(
                path.stem.split("_")[-1]
            ) in args.groups
        ]

    if not input_files:

        raise FileNotFoundError(
            f"No daily availability files found "
            f"in {input_dir}"
        )

    print(
        f"Number of earthquake groups: "
        f"{len(input_files)}"
    )

    # --------------------------------------------------------
    # Process all selected groups
    # --------------------------------------------------------

    for input_file in input_files:

        process_group(
            input_file=input_file,
            output_dir=output_dir,
            project=args.project,
            vmin=args.vmin,
            vmax=args.vmax,
            cmap=args.cmap,
            show_distance=args.show_distance,
            show_plot=args.show_plot,
        )

    print("\n" + "=" * 70)
    print("All groups completed.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":

    main()

