import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "train.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "train_mode_count_slices.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize focusable mode counts over 3D Rx positions."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output image path.",
    )
    parser.add_argument(
        "--value",
        default="mode_count",
        help="Column to visualize. Defaults to mode_count.",
    )
    parser.add_argument(
        "--single-z",
        type=float,
        default=None,
        help="If set, render only the nearest z slice to this value.",
    )
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Disable writing the count value inside each cell.",
    )
    parser.add_argument("--cmap", default="viridis", help="Matplotlib colormap name.")
    parser.add_argument("--dpi", type=int, default=180, help="Output image DPI.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the plot window after saving.",
    )
    return parser.parse_args()


def count_focus_indices(value):
    if pd.isna(value) or str(value).strip() == "":
        return 0
    return len([part for part in str(value).split(";") if part.strip()])


def load_values(csv_path, value_column):
    df = pd.read_csv(csv_path)
    required = {"rx_x_m", "rx_y_m", "rx_z_m"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    if value_column not in df.columns:
        if value_column == "mode_count" and "focus_indices" in df.columns:
            df = df.copy()
            df[value_column] = df["focus_indices"].map(count_focus_indices)
        else:
            raise ValueError(f"missing value column: {value_column}")

    return df


def axis_edges(values):
    values = np.asarray(sorted(values), dtype=float)
    if len(values) == 1:
        step = 1.0
    else:
        step = float(np.median(np.diff(values)))
    return values[0] - 0.5 * step, values[-1] + 0.5 * step


def make_grid(slice_df, x_values, y_values, value_column):
    grid = np.full((len(y_values), len(x_values)), np.nan, dtype=float)
    x_to_col = {float(v): i for i, v in enumerate(x_values)}
    y_to_row = {float(v): i for i, v in enumerate(y_values)}

    for row in slice_df.itertuples(index=False):
        x = float(getattr(row, "rx_x_m"))
        y = float(getattr(row, "rx_y_m"))
        value = float(getattr(row, value_column))
        grid[y_to_row[y], x_to_col[x]] = value
    return grid


def annotate_grid(ax, grid, x_values, y_values, vmin, vmax):
    midpoint = 0.5 * (float(vmin) + float(vmax))
    for row_index, y in enumerate(y_values):
        for col_index, x in enumerate(x_values):
            value = grid[row_index, col_index]
            if np.isnan(value):
                continue
            color = "white" if value < midpoint else "black"
            ax.text(
                x,
                y,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
            )


def plot_slices(df, value_column, output_path, single_z=None, annotate=True, cmap="viridis", dpi=180):
    x_values = np.asarray(sorted(df["rx_x_m"].unique()), dtype=float)
    y_values = np.asarray(sorted(df["rx_y_m"].unique()), dtype=float)
    z_values = np.asarray(sorted(df["rx_z_m"].unique()), dtype=float)

    if single_z is not None:
        nearest_index = int(np.argmin(np.abs(z_values - float(single_z))))
        z_values = z_values[nearest_index : nearest_index + 1]

    vmin = float(df[value_column].min())
    vmax = float(df[value_column].max())
    x0, x1 = axis_edges(x_values)
    y0, y1 = axis_edges(y_values)

    n_slices = len(z_values)
    if n_slices == 1:
        n_cols = 1
        n_rows = 1
        figsize = (7.0, 6.4)
    else:
        n_cols = min(4, n_slices)
        n_rows = int(math.ceil(n_slices / n_cols))
        figsize = (4.1 * n_cols, 3.7 * n_rows)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize,
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for axis_index, ax in enumerate(axes.ravel()):
        if axis_index >= n_slices:
            ax.axis("off")
            continue

        z = z_values[axis_index]
        slice_df = df[np.isclose(df["rx_z_m"].astype(float), z)]
        grid = make_grid(slice_df, x_values, y_values, value_column)
        image = ax.imshow(
            grid,
            origin="lower",
            extent=[x0, x1, y0, y1],
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        if annotate:
            annotate_grid(ax, grid, x_values, y_values, vmin, vmax)
        ax.set_title(f"z = {z:.3f} m", fontsize=10)
        ax.set_xlabel("rx x [m]")
        ax.set_ylabel("rx y [m]")
        ax.set_xticks(x_values)
        ax.set_yticks(y_values)
        ax.tick_params(axis="both", labelsize=7)
        ax.grid(color="white", linewidth=0.35, alpha=0.5)

    fig.suptitle(f"{value_column} over Rx position", fontsize=14)
    if image is not None:
        cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
        cbar.set_label(value_column)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    return fig


def main():
    args = parse_args()
    df = load_values(args.input, args.value)
    fig = plot_slices(
        df=df,
        value_column=args.value,
        output_path=args.output,
        single_z=args.single_z,
        annotate=not args.no_annotate,
        cmap=args.cmap,
        dpi=args.dpi,
    )
    print(f"saved: {args.output}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
