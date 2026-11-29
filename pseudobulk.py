from __future__ import annotations

import copy
import warnings
from collections.abc import MutableMapping

import numpy as np
import pandas as pd
import scipy.sparse as sp


class Layers(MutableMapping):
    """Named DataFrames that must share ``owner.X``'s index and columns."""

    def __init__(self, owner, data: dict | None = None):
        self._owner = owner
        self._data: dict[str, pd.DataFrame] = {}
        for key, value in (data or {}).items():
            self[key] = value

    def __setitem__(self, key: str, value: pd.DataFrame) -> None:
        if not isinstance(key, str):
            raise TypeError("Layer names must be strings.")
        if not isinstance(value, pd.DataFrame):
            raise TypeError("A layer must be a pandas DataFrame.")
        X = self._owner.X
        if not (value.index.equals(X.index) and value.columns.equals(X.columns)):
            raise ValueError(
                f"Layer '{key}' must have exactly the same index and columns as X "
                f"(same labels, same order)."
            )
        self._data[key] = value

    def __getitem__(self, key: str) -> pd.DataFrame:
        return self._data[key]

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Layers({list(self._data)})"


class PseudobulkData:
    """Pseudobulk expression matrix aggregated from an AnnData object.

    Parameters
    ----------
    adata
        AnnData with cells in ``.obs``.
    pseudobulkby
        Column name, or list of column names, in ``adata.obs`` defining a pseudobulk.
        A list (even of length 1) gives a MultiIndex on ``X`` and ``obs``.
    metadata_columns
        Extra ``adata.obs`` columns to carry over. Each must have exactly one
        unique value within every pseudobulk, otherwise a ValueError is raised.
    use_raw
        Aggregate ``adata.raw.X``. Mutually exclusive with ``layer``.
    layer
        Aggregate ``adata.layers[layer]``. Mutually exclusive with ``use_raw``.
    agg
        ``"sum"`` (default, appropriate for raw counts) or ``"mean"``.
    min_cells
        Drop pseudobulks built from fewer than this many cells.

    Attributes
    ----------
    X : pd.DataFrame
        pseudobulks x genes.
    obs : pd.DataFrame
        One row per pseudobulk (same index as ``X``): metadata columns,
        ``n_cells`` and ``libsize``.
    var : pd.DataFrame
        Gene annotations, same index as ``X.columns``.
    params : dict
        Parameters used to build the object (for reproducibility).
    layers : Layers
        Dict-like of extra DataFrames aligned to ``X`` (e.g. normalized versions;
        see :func:`normalize_total` and :func:`log1p`). Subsetting, ``copy()`` and
        ``to_anndata()`` carry layers along.

    Subsetting works like AnnData and keeps ``X``, ``obs`` and ``var`` aligned::

        pb[mask]                    # boolean mask over pseudobulks
        pb[["A", "B"]]              # pseudobulk labels
        pb[:, ["Gad1", "Slc17a7"]]  # genes
        pb[mask, gene_mask]         # both

    For a MultiIndex use a boolean mask or a list of tuples (a bare tuple is
    interpreted as ``(obs_selector, var_selector)``). With duplicated gene names,
    select genes with a boolean mask.
    """

    N_CELLS = "n_cells"
    LIBSIZE = "libsize"

    def __init__(
        self,
        adata,
        pseudobulkby: str | list[str],
        metadata_columns: list[str] | None = None,
        *,
        use_raw: bool = False,
        layer: str | None = None,
        agg: str = "sum",
        min_cells: int = 0,
    ):
        if use_raw and layer is not None:
            raise ValueError("Specify either `use_raw` or `layer`, not both.")
        if agg not in ("sum", "mean"):
            raise ValueError("`agg` must be 'sum' or 'mean'.")
        if min_cells < 0:
            raise ValueError("`min_cells` must be >= 0.")

        by_is_list = not isinstance(pseudobulkby, str)
        by = list(pseudobulkby) if by_is_list else [pseudobulkby]
        if not by:
            raise ValueError("`pseudobulkby` must not be empty.")
        # Grouping keys live in the index; don't duplicate them as obs columns.
        meta = [c for c in dict.fromkeys(metadata_columns or []) if c not in by]
        reserved = {self.N_CELLS, self.LIBSIZE}
        if reserved & set(by + meta):
            raise ValueError(f"{sorted(reserved)} are reserved column names.")

        missing = [c for c in by + meta if c not in adata.obs.columns]
        if missing:
            raise KeyError(f"Columns not found in adata.obs: {missing}")

        # --- pick the matrix -------------------------------------------------
        if use_raw:
            if adata.raw is None:
                raise ValueError("`use_raw=True` but adata.raw is None.")
            matrix, var = adata.raw.X, adata.raw.var
        elif layer is not None:
            if layer not in adata.layers:
                raise KeyError(f"Layer '{layer}' not found in adata.layers.")
            matrix, var = adata.layers[layer], adata.var
        else:
            matrix, var = adata.X, adata.var

        if not var.index.is_unique:
            warnings.warn("Gene names are not unique; X.columns will contain duplicates.")

        cells = adata.obs[by + meta]

        # --- drop cells with missing grouping keys ---------------------------
        keep = cells[by].notna().all(axis=1).to_numpy()
        n_dropped_nan = int((~keep).sum())
        if n_dropped_nan:
            warnings.warn(f"Dropping {n_dropped_nan} cells with NaN in {by}.", stacklevel=2)
            idx = np.flatnonzero(keep)
            cells, matrix = cells.iloc[idx], matrix[idx]

        # --- group cells, then apply min_cells -------------------------------
        codes, n_groups = self._factorize(cells, by)
        n_dropped_small = 0
        if min_cells > 0 and n_groups:
            small = np.bincount(codes, minlength=n_groups) < min_cells
            n_dropped_small = int(small.sum())
            if n_dropped_small:
                warnings.warn(
                    f"Dropping {n_dropped_small} pseudobulks with < {min_cells} cells.",
                    stacklevel=2,
                )
                idx = np.flatnonzero(~small[codes])
                cells, matrix = cells.iloc[idx], matrix[idx]
                codes, n_groups = self._factorize(cells, by)
        if n_groups == 0:
            raise ValueError("No pseudobulks left to aggregate.")

        n_cells_per_group = np.bincount(codes, minlength=n_groups)
        _, first_pos = np.unique(codes, return_index=True)  # first cell of each group

        # --- validate metadata: exactly one unique value per pseudobulk ------
        bad = {}
        for col in meta:
            n_unique = cells[col].groupby(codes).nunique(dropna=False)
            n_bad = int((n_unique > 1).sum())
            if n_bad:
                bad[col] = n_bad
        if bad:
            detail = ", ".join(f"'{c}' ({n} pseudobulks)" for c, n in bad.items())
            raise ValueError(
                f"Metadata columns with more than one unique value within a "
                f"pseudobulk: {detail}. Add them to `pseudobulkby` or drop them."
            )

        # --- index -----------------------------------------------------------
        keys = cells[by].iloc[first_pos]
        if by_is_list:
            index = pd.MultiIndex.from_frame(keys)
        else:
            index = pd.Index(keys.iloc[:, 0].to_numpy(), name=by[0])

        # --- aggregate via a sparse group-indicator matrix -------------------
        indicator = sp.csr_matrix(
            (np.ones(len(codes)), (codes, np.arange(len(codes)))),
            shape=(n_groups, len(codes)),
        )
        summed = indicator @ matrix
        if sp.issparse(summed):
            summed = summed.toarray()
        summed = np.asarray(summed)

        cell_totals = np.asarray(matrix.sum(axis=1)).ravel()
        libsize = np.bincount(codes, weights=cell_totals, minlength=n_groups)

        agg_matrix = summed / n_cells_per_group[:, None] if agg == "mean" else summed

        self.X = pd.DataFrame(agg_matrix, index=index, columns=var.index.copy())
        self.var = var.copy()

        obs = cells[meta].iloc[first_pos].copy()
        obs.index = index
        obs[self.N_CELLS] = n_cells_per_group
        obs[self.LIBSIZE] = libsize
        self.obs = obs
        self.layers = Layers(self)

        self.params = {
            "pseudobulkby": list(pseudobulkby) if by_is_list else pseudobulkby,
            "metadata_columns": meta,
            "use_raw": use_raw,
            "layer": layer,
            "agg": agg,
            "min_cells": min_cells,
            "n_cells_dropped_nan_keys": n_dropped_nan,
            "n_pseudobulks_dropped_min_cells": n_dropped_small,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _factorize(cells: pd.DataFrame, by: list[str]) -> tuple[np.ndarray, int]:
        codes = cells.groupby(by, observed=True, sort=True).ngroup().to_numpy()
        return codes, (int(codes.max()) + 1 if len(codes) else 0)

    @classmethod
    def _from_parts(cls, X, obs, var, params, layers=None) -> "PseudobulkData":
        if not (X.index.equals(obs.index) and X.columns.equals(var.index)):
            raise ValueError("X, obs and var are not aligned.")
        new = cls.__new__(cls)
        new.X, new.obs, new.var = X, obs, var
        new.params = copy.deepcopy(params)
        new.layers = Layers(new, layers)
        return new

    @staticmethod
    def _resolve(sel, index: pd.Index) -> np.ndarray:
        """Turn a selector (slice, boolean mask, label or labels) into positions."""
        n = len(index)
        if isinstance(sel, slice):
            return np.arange(n)[index.slice_indexer(sel.start, sel.stop, sel.step)]

        if isinstance(sel, (pd.Series, pd.Index, np.ndarray)):
            arr = np.asarray(sel)
            if arr.dtype == bool:
                if len(arr) != n:
                    raise IndexError(f"Boolean mask has length {len(arr)}, expected {n}.")
                return np.flatnonzero(arr)
            labels = list(sel)
        elif isinstance(sel, (list, tuple)):
            labels = list(sel)
            if labels and all(isinstance(x, (bool, np.bool_)) for x in labels):
                if len(labels) != n:
                    raise IndexError(f"Boolean mask has length {len(labels)}, expected {n}.")
                return np.flatnonzero(np.asarray(labels))
        else:
            labels = [sel]

        pos = index.get_indexer(labels)
        if (pos < 0).any():
            missing = [lab for lab, p in zip(labels, pos) if p < 0]
            raise KeyError(f"Labels not found: {missing[:5]}")
        return pos

    def __getitem__(self, key) -> "PseudobulkData":
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Use pb[obs_selector] or pb[obs_selector, var_selector].")
            obs_sel, var_sel = key
        else:
            obs_sel, var_sel = key, slice(None)
        rows = self._resolve(obs_sel, self.X.index)
        cols = self._resolve(var_sel, self.X.columns)
        return self._from_parts(
            self.X.iloc[rows, cols],
            self.obs.iloc[rows],
            self.var.iloc[cols],
            self.params,
            {k: v.iloc[rows, cols] for k, v in self.layers.items()},
        )

    def copy(self) -> "PseudobulkData":
        return self._from_parts(
            self.X.copy(), self.obs.copy(), self.var.copy(), self.params,
            {k: v.copy() for k, v in self.layers.items()},
        )

    # ------------------------------------------------------------------
    def to_anndata(self):
        """Convert to an AnnData (pseudobulks as observations).

        AnnData needs string obs names, so index levels are joined with ``"_"`` and
        the grouping keys are added back as obs columns.
        """
        import anndata as ad

        keys = self.X.index.to_frame(index=False)
        names = keys.astype(str).agg("_".join, axis=1).to_numpy()
        obs = pd.concat([keys, self.obs.reset_index(drop=True)], axis=1)
        obs.index = pd.Index(names)

        var = self.var.copy()
        var.index = self.X.columns.copy()

        # None cannot be written to h5ad, so store it as a string.
        params = {k: ("None" if v is None else v) for k, v in self.params.items()}
        adata = ad.AnnData(
            X=self.X.to_numpy(dtype=np.float64), obs=obs, var=var,
            uns={"pseudobulk_params": params},
        )
        for name, layer in self.layers.items():
            adata.layers[name] = layer.to_numpy(dtype=np.float64)
        adata.obs_names_make_unique()
        return adata

    # ------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.X.shape

    def __len__(self) -> int:
        return self.X.shape[0]

    def __repr__(self) -> str:
        return (
            f"PseudobulkData: {self.X.shape[0]} pseudobulks x {self.X.shape[1]} genes "
            f"(by={self.params['pseudobulkby']!r}, agg={self.params['agg']!r}, "
            f"min_cells={self.params['min_cells']})\n"
            f"    obs: {list(self.obs.columns)}\n"
            f"    layers: {list(self.layers)}"
        )


# ----------------------------------------------------------------------
# Normalization (stateless: take a DataFrame, return a new DataFrame)
# ----------------------------------------------------------------------
def _check_counts_frame(X) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame (pseudobulks x genes).")
    if X.size and np.nanmin(X.to_numpy()) < 0:
        raise ValueError("Negative values found; expected non-negative data.")


def normalize_total(X: pd.DataFrame, target_sum: float | None = None) -> pd.DataFrame:
    """Scale each pseudobulk (row) so its total equals ``target_sum``.

    Parameters
    ----------
    X
        pseudobulks x genes, non-negative (typically raw summed counts).
    target_sum
        Desired row total. ``None`` uses the median of the non-zero row totals of
        ``X`` (as scanpy does). Use ``1e6`` for CPM. Note the median depends on
        which pseudobulks are in ``X``, so normalize after filtering/subsetting.

    Returns
    -------
    A new float DataFrame with the same index and columns. Rows that sum to zero
    stay zero.
    """
    _check_counts_frame(X)
    libs = X.sum(axis=1)
    if target_sum is None:
        nonzero = libs[libs > 0]
        if nonzero.empty:
            raise ValueError("All pseudobulks have zero total counts.")
        target_sum = float(nonzero.median())
    elif target_sum <= 0:
        raise ValueError("`target_sum` must be > 0.")

    scale = np.divide(
        target_sum, libs.to_numpy(dtype=float),
        out=np.zeros(len(libs)), where=libs.to_numpy() > 0,
    )
    return X.astype(float).mul(scale, axis=0)


def log1p(X: pd.DataFrame, base: float | None = None) -> pd.DataFrame:
    """Return ``log(1 + X)`` as a new DataFrame (natural log unless ``base`` is given)."""
    _check_counts_frame(X)
    if base is not None and (base <= 0 or base == 1):
        raise ValueError("`base` must be > 0 and != 1.")
    out = np.log1p(X.astype(float))
    return out if base is None else out / np.log(base)
