from __future__ import annotations
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import re
import numpy as np
import pandas as pd
import yaml

# loading functions
def load_config(config_path: str | Path = "configs/pipeline.yaml") -> dict[str, Any]:
    """Load and validate a YAML pipeline configuration file.

    Parameters
    ----------
    config_path : str or Path, default "configs/pipeline.yaml"
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    ValueError
        If the parsed YAML content is not a dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must parse to a dictionary.")
    return config
def load_dataset(
    config: dict[str, Any],
    repo_root: str | Path = ".",
) -> pd.DataFrame:
    """Load a single CSV dataset using ``data.dataset_path`` and optional ``data.id_col``.

    Parameters
    ----------
    config : dict[str, Any]
        Pipeline configuration containing a ``data`` mapping with ``dataset_path``
        and an optional ``id_col`` entry.
    repo_root : str or Path, default "."
        Base directory used to resolve relative dataset paths.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame, indexed by ``id_col`` if present in the columns.

    Raises
    ------
    KeyError
        If ``data`` or ``data.dataset_path`` is missing from ``config``.
    FileNotFoundError
        If the resolved dataset CSV does not exist.
    """
    root = Path(repo_root).resolve()
    data_cfg = config["data"]

    raw_path = Path(data_cfg["dataset_path"])
    dataset_path = raw_path if raw_path.is_absolute() else (root / raw_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    id_col = data_cfg.get("id_col")
    if id_col and id_col in df.columns:
        df = df.set_index(id_col)

    return df


def load_datasets(
    config: dict[str, Any],
    repo_root: str | Path = ".",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load train/test CSV datasets or fall back to a single-dataset config.

    Parameters
    ----------
    config : dict[str, Any]
        Pipeline configuration containing a ``data`` mapping with either
        ``dataset_path`` (single-dataset mode) or ``train_path`` and
        ``test_path`` (split mode).
    repo_root : str or Path, default "."
        Base directory used to resolve relative dataset paths.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame | None]
        Loaded ``(train_df, test_df)`` DataFrames, or ``(df, None)`` when
        ``dataset_path`` is used.

    Raises
    ------
    KeyError
        If ``data`` is missing required path keys for the active mode.
    FileNotFoundError
        If any resolved dataset CSV does not exist.
    """
    root = Path(repo_root).resolve()
    data_cfg = config["data"]

    if "dataset_path" in data_cfg:
        df = load_dataset(config, repo_root=root)
        return df, None

    train_path = root / data_cfg["train_path"]
    test_path = root / data_cfg["test_path"]

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df
# audit functions

def audit_data_quality(df: pd.DataFrame,config: dict[str, Any] | None = None,high_missing_threshold: float | None = None,clip_quantile: float | None = None,) -> pd.DataFrame:
    """ Audit column types, missingness, cardinality, and upper-tail shares.

        Computes missing counts and percentages, unique non-null counts, sample
        values, threshold flags for missingness, and the share of non-null numeric
        values exceeding ``clip_quantile``. Results are sorted descending by
        ``missing_pct`` and ascending by ``column``.

        Parameters
        df : pd.DataFrame
            DataFrame to audit.
        config : dict[str, Any] or None, default None
            Optional pipeline config supplying ``cleaning.high_missing_threshold``
            and ``cleaning.clip_quantile`` defaults.
        high_missing_threshold : float or None, default None
            Proportion threshold (0 to 1) for flagging high missingness. Falls
            back to config or ``0.5``.
        clip_quantile : float or None, default None
            Quantile (0 to 1) used to compute ``pct_above_clip_quantile`` for
            numeric columns. Falls back to config or ``0.99``.

        Returns

        pd.DataFrame
            Per-column quality audit table.
    """
    cleaning_cfg = (config or {}).get("cleaning", {})

    if high_missing_threshold is None:
        high_missing_threshold = float(cleaning_cfg.get("high_missing_threshold", 0.5))

    if clip_quantile is None:
        clip_quantile = float(cleaning_cfg.get("clip_quantile", 0.99))

    rows = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        missing_count = int(series.isna().sum())
        missing_pct = float(series.isna().mean())
        samples = non_null.unique()[:3]

        if pd.api.types.is_numeric_dtype(series) and len(non_null) > 0:
            cutoff = non_null.quantile(clip_quantile)
            pct_above_clip = round(float((non_null > cutoff).mean()) * 100, 2)
        else:
            pct_above_clip = np.nan

        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "missing_count": missing_count,
                "missing_pct": round(missing_pct * 100, 2),
                "n_unique": int(non_null.nunique()),
                "exceeds_missing_threshold": missing_pct >= high_missing_threshold,
                "pct_above_clip_quantile": pct_above_clip,
                "sample_values": ", ".join(map(str, samples)),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(by=["missing_pct", "column"], ascending=[False, True])
        .reset_index(drop=True)
    )

def summarize_dataset_schema(df: pd.DataFrame,id_col: str,) -> pd.DataFrame:
    """Summarize row/column counts, duplicates, IDs, and missingness for one dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to summarize.
    id_col : str, default "Person ID"
        Identifier column name (checked in ``df.columns`` first, then ``df.index.name``).

    Returns
    -------
    pd.DataFrame
        Single-column summary table indexed by ``rows``, ``columns``,
        ``duplicates``, ``unique_ids``, ``index_name``, and ``missing_cells``.
    """
    if id_col in df.columns:
        unique_ids: int | str = int(df[id_col].nunique(dropna=True))
    elif df.index.name == id_col:
        unique_ids = int(df.index.nunique(dropna=True))
    else:
        unique_ids = -1

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "unique_ids": unique_ids,
        "index_name": df.index.name or "none",
        "missing_cells": int(df.isna().sum().sum()),
    }
    return pd.DataFrame({"dataset": list(summary.values())}, index=list(summary.keys()))

# plotting functions
def plot_categorical_distributions(
    df: pd.DataFrame,
    categorical_cols: list[str],
    figures_dir: str | Path = "reports/figures",
    save: bool = True,
    show: bool = True,
    top_n: int | None = None,
) -> dict[str, Path]:
    """Plot value-count bar charts for categorical columns defined in YAML.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing the categorical columns.
    categorical_cols : list[str]
        Column names from ``config["data"]["categorical_cols"]``.
    figures_dir : str or Path, default "reports/figures"
        Directory where PNG figures are written.
    save : bool, default True
        Whether to save each chart to ``figures_dir``.
    show : bool, default True
        Whether to display figures inline in Jupyter.
    top_n : int or None, default None
        Optional cap on displayed categories (useful for high-cardinality columns).

    Returns
    -------
    dict[str, Path]
        Mapping from column name to saved figure path (for columns plotted).
    """
    out_dir = Path(figures_dir)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)

    valid_cols = [c for c in categorical_cols if c in df.columns]
    if not valid_cols:
        return {}

    n_cols = 2
    n_rows = (len(valid_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4.5 * n_rows))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    saved_paths: dict[str, Path] = {}

    for ax, col in zip(axes_list, valid_cols):
        series = df[col].astype("string").fillna("Missing")
        counts = series.value_counts(dropna=False)
        if top_n is not None:
            counts = counts.head(top_n)

        # Reverse so the largest category sits at the top of a horizontal bar chart
        counts = counts.iloc[::-1]
        pct = counts / len(df) * 100

        bars = ax.barh(counts.index.astype(str), counts.values)
        ax.set_title(f"{col} Distribution")
        ax.set_xlabel("Count")
        ax.set_xlim(0, counts.values.max() * 1.18 if len(counts) else 1)

        for bar, cnt, p in zip(bars, counts.values, pct.values):
            ax.text(
                bar.get_width() + max(counts.values) * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt} ({p:.1f}%)",
                va="center",
                ha="left",
                fontsize=9,
            )

    # Hide unused subplot slots
    for ax in axes_list[len(valid_cols) :]:
        ax.set_visible(False)

    fig.tight_layout()

    if save:
        grid_path = out_dir / "categorical_distributions.png"
        fig.savefig(grid_path, dpi=150, bbox_inches="tight")
        saved_paths["grid"] = grid_path

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_paths
# cleaning functions
