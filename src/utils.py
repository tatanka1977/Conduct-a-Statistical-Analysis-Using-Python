from __future__ import annotations
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import yaml

# region loading functions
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
def load_dataset(config: dict[str, Any],repo_root: str | Path = ".",) -> pd.DataFrame:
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
# endregion

# region Data Quality Audit
def audit_data_quality(
    df: pd.DataFrame,
    high_missing_threshold: float = 0.5,
    clip_quantile: float = 0.99,
    plot_categorical: bool = False,
    output_path: Path | str | None = None,
    show_plot: bool = False,
) -> pd.DataFrame:
    """Audit DataFrame quality and optionally save categorical count plots.

    Evaluates missing counts and percentages, cardinality, sample values,
    missingness threshold flags, and upper-tail shares for numeric columns.
    When ``plot_categorical`` is enabled, saves a horizontal count-barplot grid
    for categorical columns without copying ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to audit.
    high_missing_threshold : float, default 0.5
        Proportion threshold (0 to 1) for flagging high missingness.
    clip_quantile : float, default 0.99
        Quantile (0 to 1) used to compute ``pct_above_clip_quantile``.
    plot_categorical : bool, default False
        If True, saves (and optionally shows) categorical count bar charts.
    output_path : Path or str or None, default None
        Destination path for the categorical count plot; defaults to
        ``reports/figures/audit_categorical_counts.png``.
    show_plot : bool, default False
        If True, calls ``plt.show()`` after saving the figure.

    Returns
    -------
    pd.DataFrame
        Per-column quality audit summary sorted by missingness and name.
    """
    rows: list[dict[str, Any]] = []
    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = (missing_count / n_rows) if n_rows else 0.0
        non_null = series.dropna()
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

    audit_df = (
        pd.DataFrame(rows)
        .sort_values(by=["missing_pct", "column"], ascending=[False, True])
        .reset_index(drop=True)
    )

    if plot_categorical:
        cat_cols = [
            col
            for col in df.columns
            if pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(df[col])
        ]
        if cat_cols:
            target_path = (
                Path(output_path)
                if output_path is not None
                else Path("reports/figures/audit_categorical_counts.png")
            )
            _plot_categorical_audit_counts(
                df=df,
                cat_cols=cat_cols,
                output_path=target_path,
                show_plot=show_plot,
            )

    return audit_df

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
# endregion

# region Categorical distribution
def plot_categorical_distributions(df: pd.DataFrame,categorical_cols: list[str],figures_dir: str | Path = "reports/figures",save: bool = True,show: bool = True,top_n: int | None = None,) -> dict[str, Path]:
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
    #for ax in axes_list[len(valid_cols) :]:
        #ax.set_visible(False)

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
def _plot_categorical_audit_counts(df: pd.DataFrame,cat_cols: Sequence[str],output_path: Path,show_plot: bool = False,) -> None:
    """Plot horizontal entry-count bar charts for categorical columns.

    Computes subplot row count using integer floor division without importing
    ``math``, renders value counts for each column without copying ``df``, and
    optionally saves and displays the resulting figure.

    Parameters
    ----------
    df : pd.DataFrame
        Source DataFrame inspected in read-only mode.
    cat_cols : Sequence[str]
        Categorical column names to plot.
    output_path : Path
        Target file path where the PNG figure is written.
    show_plot : bool, default False
        If True, displays the figure inline before closing.
    """
    n_cols = 2
    n_rows = (len(cat_cols) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8.0 * n_cols, 4.6 * n_rows))
    axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]

    prev_rc = plt.rcParams.copy()
    total = len(df)

    try:
        with sns.axes_style("whitegrid"):
            for ax, col in zip(axes_flat, cat_cols):
                series = df[col]
                counts = series.fillna("<NA>").astype(str).value_counts()

                order = counts.index.tolist()
                bars = ax.barh(order, counts.values, color="#2b2d42", alpha=0.88)
                ax.invert_yaxis()
                ax.set_title(f"{col} Counts", fontsize=11)
                ax.set_xlabel("Entries")
                max_val = int(counts.values.max()) if len(counts) else 0
                ax.set_xlim(0, max(max_val * 1.22, 1))
                ax.grid(axis="x", linestyle="--", alpha=0.35)

                for bar, n in zip(bars, counts.values):
                    pct = (n / total) * 100 if total else 0.0
                    ax.text(
                        bar.get_width() + max(max_val * 0.015, 0.5),
                        bar.get_y() + bar.get_height() / 2,
                        f"{n} ({pct:.1f}%)",
                        va="center",
                        ha="left",
                        fontsize=9,
                    )

            for ax in axes_flat[len(cat_cols) :]:
                ax.set_visible(False)

            fig.suptitle("Categorical Entry Counts (Data Quality Audit)", y=1.01, fontsize=14)
            fig.tight_layout()

            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, dpi=150, bbox_inches="tight")

            if show_plot:
                plt.show()
    finally:
        plt.rcParams.update(prev_rc)
        if not show_plot:
            plt.close(fig)

def _stacked_components(metric_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return (contrib_df, group_totals) where stacked widths sum to group mean."""
    sub = base.dropna(subset=[group_col, occupation_col, metric_col])
    grp_stats = sub.groupby(group_col, observed=False)[metric_col].agg(mean="mean", n="count")
    occ_stats = (
        sub.groupby([group_col, occupation_col], observed=False)[metric_col]
        .agg(mean="mean", n="count")
        .reset_index()
    )
    occ_stats = occ_stats[occ_stats["n"] > 0].copy()
    grp_n = sub.groupby(group_col, observed=False)[metric_col].count()
    occ_stats["contrib"] = occ_stats["mean"] * (occ_stats["n"] / occ_stats[group_col].map(grp_n))

    contrib_df = (
        occ_stats.pivot(index=group_col, columns=occupation_col, values="contrib")
        .reindex(group_order)
        .fillna(0.0)
    )
    totals = grp_stats["mean"].reindex(group_order)
    return contrib_df, totals
def _plot_stacked_panel(ax, contrib_df, totals, title, xlabel, fmt, xlim_min, show_yticks=False):
    y_pos = np.arange(len(group_order))
    left = np.zeros(len(group_order), dtype=float)

    for occ in all_occs:
        vals = contrib_df[occ].to_numpy(dtype=float) if occ in contrib_df.columns else np.zeros(len(group_order))
        bars = ax.barh(
            y_pos,
            vals,
            left=left,
            color=palette[occ],
            edgecolor="white",
            linewidth=0.7,
            label=occ,
        )
        # Put Occupation name inside segments wide enough to hold it
        max_tot = max(float(np.nanmax(totals.to_numpy())), xlim_min)
        for w, l_val, y in zip(vals, left, y_pos):
            if w >= max_tot * 0.14:
                ax.text(
                    l_val + w / 2,
                    y,
                    str(occ),
                    va="center",
                    ha="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                    clip_on=True,
                )
        left = left + vals

    for y, tot in zip(y_pos, totals.to_numpy(dtype=float)):
        if pd.notna(tot):
            ax.text(
                tot + max(xlim_min * 0.015, 0.12),
                y,
                f"{tot:{fmt}}",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#1f242d",
            )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_yticks(y_pos)
    if show_yticks:
        ax.set_yticklabels([str(g) for g in group_order])
        ax.set_ylabel(group_col)
    else:
        ax.set_yticklabels([])
    max_x = max(float(np.nanmax(totals.to_numpy())) * 1.16, xlim_min)
    ax.set_xlim(0, max_x)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
# endregion

# region Categorical vs. Numeric Association
def eta_only(
    categories: pd.Series | pd.DataFrame,
    values: pd.Series | str,
    target: str | None = None,
) -> float:
    """Compute correlation ratio (eta) for a Series pair or (df, cat_col, num_col)."""
    if isinstance(categories, pd.DataFrame):
        if not isinstance(values, str) or target is None:
            raise ValueError("When passing a DataFrame, provide (df, cat_col, num_col).")
        cats_raw = categories[values]
        vals_raw = categories[target]
    else:
        cats_raw = categories
        vals_raw = values

    vals = pd.to_numeric(vals_raw, errors="coerce")
    mask = cats_raw.notna() & vals.notna()
    cats = cats_raw[mask]
    vals = vals[mask]
    if len(vals) < 2 or cats.nunique() < 2:
        return np.nan

    grand_mean = vals.mean()
    ss_total = ((vals - grand_mean) ** 2).sum()
    groups = [
        g.to_numpy(dtype=float)
        for _, g in vals.groupby(cats, observed=False)
        if len(g) > 0
    ]
    if ss_total == 0 or len(groups) < 2:
        return np.nan

    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    return float(np.sqrt(ss_between / ss_total))

def plot_cat_vs_num_eta(
    df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    figures_dir: Path,
    target_col: str | None = None,
) -> pd.DataFrame:
    """Plot eta barplot for one target column, or the full eta heatmap otherwise."""
    valid_cats = [c for c in cat_cols if c in df.columns and c != target_col]
    figures_dir.mkdir(parents=True, exist_ok=True)

    if target_col is not None:
        rows = [
            {"categorical": cat, "eta": (eta := eta_only(df[cat], df[target_col])), "eta_sq": eta**2}
            for cat in valid_cats
        ]
        eta_df = pd.DataFrame(rows).sort_values("eta", ascending=False).reset_index(drop=True)
        display(eta_df.round(4))

        fig, ax = plt.subplots(figsize=(9, max(3.5, 0.55 * len(eta_df))))
        sns.barplot(data=eta_df, x="eta", y="categorical", color="#2b2d42", ax=ax)
        ax.set_xlim(0, 1)
        ax.set_title(f"{target_col} vs. Categorical Features (η)", fontsize=12)
        ax.set_xlabel("Correlation Ratio (η)")
        ax.set_ylabel("")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.savefig(figures_dir / "quality_vs_categorical_eta.png", dpi=150, bbox_inches="tight")
        plt.show()
        return eta_df

    valid_nums = [c for c in num_cols if c in df.columns]
    eta_mat = pd.DataFrame(np.nan, index=valid_cats, columns=valid_nums, dtype=float)
    rows = []

    for cat in valid_cats:
        for num in valid_nums:
            eta = eta_only(df[cat], df[num])
            eta_mat.loc[cat, num] = eta
            rows.append({"categorical": cat, "numeric": num, "eta": eta, "eta_sq": eta**2})

    summary_df = pd.DataFrame(rows).sort_values("eta", ascending=False).reset_index(drop=True)
    display(summary_df.head(15).round(4))

    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.75 * len(valid_cats))))
    sns.heatmap(
        eta_mat,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        linewidths=0.6,
        cbar_kws={"label": "Correlation Ratio (η)"},
        ax=ax,
    )
    ax.set_title("Categorical vs. Numeric Association Strength (η)", fontsize=13, pad=10)
    ax.set_xlabel("Numeric Features")
    ax.set_ylabel("Categorical Features")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    fig.savefig(figures_dir / "eda_cat_vs_num_eta.png", dpi=150, bbox_inches="tight")
    plt.show()
    return summary_df
# endregion

# region Numeric Correlation Matrix
def numeric_correlation_matrix(
    df: pd.DataFrame,
    num_cols: list[str],
    figures_dir: Path,
    method: str = "spearman",
) -> pd.DataFrame:
    """Compute and plot a numeric correlation matrix without copying ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        Source DataFrame read in read-only mode.
    num_cols : list[str]
        Numeric column names already defined in the notebook.
    figures_dir : Path
        Directory where the correlation heatmap PNG is saved.
    method : {"spearman", "pearson", "kendall"}, default "spearman"
        Correlation method passed to ``DataFrame.corr``.

    Returns
    -------
    pd.DataFrame
        Correlation matrix for the present numeric columns.
    """
    valid_nums = [c for c in num_cols if c in df.columns]
    corr_df = df[valid_nums].apply(pd.to_numeric, errors="coerce").corr(method=method)

    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    size = max(7.0, 0.85 * len(valid_nums))

    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"label": f"{method.capitalize()} r"},
        ax=ax,
    )
    ax.set_title(f"Numeric Feature Correlation ({method.capitalize()})", fontsize=13, pad=10)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"eda_numeric_corr_{method}.png", dpi=150, bbox_inches="tight")
    plt.show()

    return corr_df
# endregion

