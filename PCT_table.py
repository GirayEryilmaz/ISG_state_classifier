import pandas as pd

def calculate_pct_table(adata, donor_col, visits_col, annotations_col,
                        visit_order=None, return_totals=False):
    """
    Percent of cells per annotation, per donor, per visit.

    Returns a DataFrame:
        index   = MultiIndex (annotation, donor)
        columns = visits
        values  = % of all cells in that donor/visit sample
    A donor with no cells at a visit gets NaN (not 0), so missing
    visits are distinguishable from truly absent subsets (0).
    If return_totals, also returns the donor x visit cell-count table.
    """
    obs = adata.obs[[donor_col, visits_col, annotations_col]]

    nan_cols = [c for c in obs.columns if obs[c].isna().any()]
    if nan_cols:
        raise ValueError(f"NaN values found in: {nan_cols}")

    # column order: explicit > categorical order > sorted
    if visit_order is None:
        col = obs[visits_col]
        visit_order = list(col.cat.categories) if hasattr(col, "cat") else sorted(col.unique())
    else:
        missing = set(obs[visits_col].unique()) - set(visit_order)
        if missing:
            raise ValueError(f"Visits missing from visit_order: {sorted(missing)}")

    # counts per (annotation, donor) x visit, on the full grid so absent subsets are 0
    counts = (obs.groupby([annotations_col, donor_col, visits_col], observed=True)
                 .size().unstack(visits_col, fill_value=0))
    full_idx = pd.MultiIndex.from_product(
        [obs[annotations_col].unique(), obs[donor_col].unique()],
        names=[annotations_col, donor_col])
    counts = counts.reindex(index=full_idx, columns=visit_order, fill_value=0)

    # total cells per donor x visit; 0 total (missing visit) -> NaN
    totals = counts.groupby(level=donor_col, observed=True).sum()
    pct = counts.div(totals.where(totals > 0), level=donor_col) * 100
    pct.columns.name = visits_col
    pct = pct.sort_index()

    return (pct, totals) if return_totals else pct

