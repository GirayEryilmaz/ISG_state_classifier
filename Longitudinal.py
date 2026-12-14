import re

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection


def cell_proportions_longitudinal_box_plot(
    pbmc_vc,
    celltype_name,
    annots_col,
    figsize=(4, 5),
    color=None,
    title=None,
    connect_dots=False,
    connect_visits=None,
    jitter=0.12,
    donor_col='donor_id',
    visit_col='Visit',
    visit_order=None,
    seed=42,
    ylim=None,
    ax=None,
):
    """Box plot of one cell type's percentage per donor, per visit.

    For every (donor, visit) pair present in the data, the percentage of that
    sample's cells annotated as `celltype_name` is computed (pairs with none of
    that cell type count as 0 %). One box is drawn per visit and every donor is
    overlaid as a dot, with a fixed horizontal jitter per donor so a donor sits
    at the same offset at every visit.

    Parameters
    ----------
    pbmc_vc : AnnData or DataFrame
        An AnnData (its ``.obs`` is used) or the obs DataFrame itself.
    celltype_name : str
        Value in `annots_col` to compute percentages for.
    annots_col : str
        Column in obs holding the cell-type annotations.
    figsize : tuple, default (4, 5)
        Figure size. Ignored when `ax` is given.
    color : color, optional
        Box fill colour; the box edges and median line use a darker shade.
        Default is matplotlib's ``'C0'``.
    title : str, optional
        Axes title. If None, "<celltype_name> percentages per donor/visit" is
        used. Pass ``''`` for no title.
    connect_dots : bool, default False
        Join each donor's dots across visits with a dashed line.
    connect_visits : list of int, optional
        Only used when `connect_dots` is True. Positions (1-based, left to
        right, as drawn on the x axis) of the visits to connect. A donor's dots
        are joined only through these visits, so ``[2, 3, 4]`` draws lines
        2 -> 3 -> 4 and nothing to or from visit 1 or 5. Visits missing from
        the list are skipped over: ``[1, 3]`` joins visit 1 straight to visit 3.
        Default None connects all visits.
    jitter : float, default 0.12
        Maximum horizontal offset of a donor's dots (box width is 0.7).
    donor_col, visit_col : str
        Column names in obs for the donor id (default ``'donor_id'``) and the
        visit (default ``'Visit'``).
    visit_order : list, optional
        Visits to show, in order. By default the categories of `visit_col` (if
        categorical) or its naturally sorted unique values (``Wk4`` before
        ``Wk12``). Visits that do not occur in the data are dropped either way.
    seed : int, default 42
        Seed for the per-donor jitter.
    ylim : tuple, optional
        ``(bottom, top)`` of the y axis. Default is 0 to just above the largest
        percentage.
    ax : matplotlib Axes, optional
        Draw into an existing axes instead of creating a new figure.

    Returns
    -------
    fig : matplotlib Figure
        The axes is ``fig.axes[0]`` when the figure was created here.
    df : DataFrame
        Columns ``[donor_col, visit_col, 'percent']``, one row per (donor,
        visit) sample present in the data. `visit_col` is an ordered
        categorical following the plotted order.

    Raises
    ------
    KeyError
        If `annots_col`, `donor_col` or `visit_col` is not in obs.
    ValueError
        If `celltype_name` does not occur in obs[annots_col], none of the
        requested visits occur in the data, or `connect_visits` has positions
        outside the plotted visits.
    """

    def _natural_key(value):
        """Sort key so that 'Wk4' < 'Wk12' (digits compared as numbers)."""
        return [(0, int(s), '') if s.isdigit() else (1, 0, s)
                for s in re.split(r'(\d+)', str(value))]

    obs = getattr(pbmc_vc, 'obs', pbmc_vc)

    for name in (annots_col, donor_col, visit_col):
        if name not in obs.columns:
            raise KeyError(f"Column {name!r} not found in obs.")
    is_type = obs[annots_col] == celltype_name
    if not is_type.any():
        examples = [str(v) for v in pd.unique(obs[annots_col].dropna())[:15]]
        raise ValueError(
            f"{celltype_name!r} not found in obs[{annots_col!r}]. Values include: {examples}"
        )

    # ---- percentages (zero counts kept explicitly) ----
    keys = [donor_col, visit_col]
    total = obs.groupby(keys, observed=True).size()
    n_type = obs.loc[is_type].groupby(keys, observed=True).size().reindex(total.index, fill_value=0)
    df = (100 * n_type / total).rename('percent').reset_index()

    # ---- visit order ----
    if visit_order is None:
        visits = obs[visit_col]
        visit_order = list(visits.cat.categories) if isinstance(visits.dtype, pd.CategoricalDtype) \
            else sorted(visits.dropna().unique(), key=_natural_key)
    visit_order = [v for v in visit_order if (df[visit_col] == v).any()]
    if not visit_order:
        raise ValueError("None of the requested visits occur in the data.")
    n_visits = len(visit_order)
    df = df[df[visit_col].isin(visit_order)].copy()
    df[visit_col] = pd.Categorical(df[visit_col].astype(object), categories=visit_order, ordered=True)
    df = df.sort_values([donor_col, visit_col]).reset_index(drop=True)
    xbase = df[visit_col].cat.codes.to_numpy(dtype=float)  # box position of each row

    if connect_visits is not None:
        connect_visits = np.asarray(connect_visits, dtype=int).ravel()
        if ((connect_visits < 1) | (connect_visits > n_visits)).any():
            raise ValueError(
                f"connect_visits must be positions between 1 and {n_visits}, got {connect_visits.tolist()}"
            )
        connect_visits = connect_visits - 1  # to 0-based box positions

    # ---- stable per-donor jitter (sorted donors, so independent of row order) ----
    donors = sorted(df[donor_col].unique(), key=str)
    offsets = dict(zip(donors, np.random.default_rng(seed).uniform(-jitter, jitter, len(donors))))
    x = xbase + np.array([offsets[d] for d in df[donor_col]])
    y = df['percent'].to_numpy()

    # ---- figure ----
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout='constrained')
    else:
        fig = ax.figure

    fill = color if color is not None else 'C0'
    r, g, b, a = mcolors.to_rgba(fill)
    edge = (0.6 * r, 0.6 * g, 0.6 * b, a)
    ax.boxplot(
        [y[xbase == i] for i in range(n_visits)], positions=range(n_visits), widths=0.7,
        patch_artist=True, showfliers=False, manage_ticks=False,
        boxprops=dict(facecolor=fill, edgecolor=edge, linewidth=1.5),
        medianprops=dict(color=edge, linewidth=1.5),
        whiskerprops=dict(color=edge, linewidth=1.5),
        capprops=dict(color=edge, linewidth=1.5),
    )

    if connect_dots:
        segments = []
        for idx in df.groupby(donor_col, observed=True).indices.values():
            if connect_visits is not None:
                idx = idx[np.isin(xbase[idx], connect_visits)]  # rows already sorted by visit
            if len(idx) > 1:
                segments.append(np.column_stack([x[idx], y[idx]]))
        ax.add_collection(LineCollection(
            segments, colors='0.5', alpha=0.5, linewidths=0.8, linestyles='--', zorder=2.5))

    ax.scatter(x, y, s=35, color='0.3', zorder=3)

    # ---- cosmetics ----
    ax.set_xticks(range(n_visits), [str(v) for v in visit_order], rotation=90)
    ax.set_xlim(-0.6, n_visits - 0.4)
    if ylim is None:
        ylim = (0, y.max() * 1.08 if y.max() > 0 else 1)
    ax.set_ylim(*ylim)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'{celltype_name} percentages per donor/visit' if title is None else title, fontsize=12)
    ax.set_ylabel('Cell Frequencies (%)')

    return fig, df
