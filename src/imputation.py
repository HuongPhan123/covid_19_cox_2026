"""
Stage-2 imputation (MissForest) that can be run *inside* a cross-validation fold.

The manuscript imputes missing covariates in two stages:

1. **Manual stage** – missing values are filled by hand from trustworthy sources
   (already done in ``data/owid.csv``). It does not learn anything from the data,
   so it may be applied to the whole data set once.
2. **MissForest stage** – random forests trained on the data fill the remaining gaps.
   This stage *learns* from the data, so for the early-warning evaluation it has to be
   fitted on the training countries of each fold only and then applied to the held-out
   countries; otherwise the held-out countries leak into the imputation model.

``missingpy.MissForest`` cannot be used for this (it no longer installs with recent
scikit-learn, and its ``transform`` re-fits the forests on the data it is given). The class
below re-implements the same algorithm (Stekhoven & Bühlmann, 2012) with the defaults of
``missingpy`` (100 trees, all features per split, at most 10 iterations, stop when the
relative change of the imputed values increases), and keeps the forests of the returned
iteration so that new rows can be imputed with them.
"""
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.ensemble import RandomForestRegressor

from .study_period import truncate_owid

TDP_COLUMNS = ["total_tests_per_thousand", "people_fully_vaccinated_per_hundred", "stringency_index"]
RED_THRESHOLD = 250


class MissForest:
    """MissForest for numerical columns with a fit / transform split.

    Parameters follow ``missingpy.MissForest``.
    """

    def __init__(self, max_iter: int = 10, n_estimators: int = 100, max_features=1.0,
                 min_samples_leaf: int = 1, random_state: Optional[int] = 42, n_jobs: int = -1,
                 verbose: bool = False):
        self.max_iter = max_iter
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _new_forest(self) -> RandomForestRegressor:
        return RandomForestRegressor(n_estimators=self.n_estimators, max_features=self.max_features,
                                     min_samples_leaf=self.min_samples_leaf,
                                     random_state=self.random_state, n_jobs=self.n_jobs)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        mask = np.isnan(X)
        self.statistics_ = np.nanmean(X, axis=0)
        # columns to impute, by increasing amount of missing values
        miss_count = mask.sum(axis=0)
        self.order_ = [int(j) for j in np.argsort(miss_count, kind="stable") if miss_count[j] > 0]

        X_new = np.where(mask, self.statistics_, X)
        X_old = X_new
        models_old, gamma_old = None, np.inf
        self.n_iter_ = 0

        for it in range(self.max_iter):
            X_old = X_new.copy()
            X_new = X_new.copy()
            models = {}
            for j in self.order_:
                obs, mis = ~mask[:, j], mask[:, j]
                others = np.delete(np.arange(X.shape[1]), j)
                rf = self._new_forest().fit(X_new[obs][:, others], X[obs, j])
                X_new[mis, j] = rf.predict(X_new[mis][:, others])
                models[j] = rf
            gamma_new = np.sum((X_new - X_old) ** 2) / np.sum(X_new ** 2)
            if self.verbose:
                print(f"MissForest iteration {it + 1}: gamma = {gamma_new:.3e}")
            if gamma_new >= gamma_old:
                # stopping criterion: the previous iteration is returned
                X_new = X_old
                break
            gamma_old, models_old = gamma_new, models
            self.n_iter_ = it + 1

        self.models_ = models_old
        return X_new

    def transform(self, X: np.ndarray, max_iter: Optional[int] = None) -> np.ndarray:
        """Impute new rows with the forests learnt in ``fit_transform`` (no re-fitting)."""
        X = np.asarray(X, dtype=float)
        mask = np.isnan(X)
        X_new = np.where(mask, self.statistics_, X)
        for _ in range(max_iter or max(self.n_iter_, 1)):
            X_prev = X_new.copy()
            for j in self.order_:
                mis = mask[:, j]
                if mis.any():
                    others = np.delete(np.arange(X.shape[1]), j)
                    X_new[mis, j] = self.models_[j].predict(X_new[mis][:, others])
            if np.allclose(X_new, X_prev):
                break
        return X_new


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def apply_corrections(df: DataFrame, corrections_path: str) -> DataFrame:
    """Replace, for each corrected country, the rows from the first corrected date onwards by the
    rows of ``corrections_path`` (built by scripts/build_data_corrections.py)."""
    import os
    if not os.path.exists(corrections_path):
        return df
    corr = pd.read_csv(corrections_path)
    start = corr.groupby("iso_code")["date"].min()
    keep = ~(df["iso_code"].isin(start.index)
             & (df["date"] >= df["iso_code"].map(start).fillna("9999")))
    out = pd.concat([df[keep], corr[df.columns]], ignore_index=True)
    order = {iso: i for i, iso in enumerate(df["iso_code"].unique())}
    out = out.sort_values(["iso_code", "date"], key=lambda c: c.map(order) if c.name == "iso_code" else c)
    return out.reset_index(drop=True)


def load_stage1(owid_path: str, end_date: Optional[str] = None,
                corrections: bool = True) -> DataFrame:
    """Data after the manual (stage-1) imputation, cut at the end of the study period.

    With ``corrections`` (default), the reporting errors listed in
    scripts/build_data_corrections.py (data/owid_corrections.csv) are corrected first.
    """
    import os
    df = pd.read_csv(owid_path)
    if corrections:
        df = apply_corrections(df, os.path.join(os.path.dirname(owid_path), "owid_corrections.csv"))
    if end_date is not None:
        df = truncate_owid(df, end_date)
    df = df.drop(columns=["population_density"])
    df["days"] = df.groupby("iso_code").cumcount() + 1
    df["status"] = df["new_cases_smoothed_per_million"] >= RED_THRESHOLD
    return df.reset_index(drop=True)


def time_independent_table(stage1_df: DataFrame) -> DataFrame:
    """Country-level table (same as ``time-independent-variables-MissForest.csv``).

    None of these columns has missing values, so this table does not depend on stage 2.
    """
    idp = stage1_df.groupby("iso_code").agg(
        continent=("continent", "first"), population=("population", "first"),
        location=("location", "first"), median_age=("median_age", "first"),
        classification=("classification", "first"), Overall_score=("Overall_score", "first"),
        group=("group", "first"), first_case=("date", "first"),
        duration=("days", "max"), status=("status", "max"),
    ).reset_index()
    return idp


def _encode(stage1_df: DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Numerical matrix used by MissForest: same columns as missing_imputation.ipynb
    (categorical columns as integer codes, with codes fixed on the whole data set:
    this is a pure relabelling and learns nothing)."""
    cols = [c for c in stage1_df.columns if c not in ("days", "status")]
    enc = stage1_df[cols].copy()
    for c in enc.select_dtypes(include=["object", "string", "category"]).columns:
        enc[c] = enc[c].astype("category").cat.codes
    return enc.to_numpy(dtype=float), cols


def impute_fold(stage1_df: DataFrame, train_iso: List[str], test_iso: List[str],
                random_state: int = 42, n_jobs: int = -1,
                verbose: bool = False) -> Tuple[DataFrame, DataFrame]:
    """Fit MissForest on the training countries only and impute both parts.

    Returns ``(tdp_train, tdp_test)`` in the format of
    ``time-dependent-variables-MissForest.csv``.
    """
    X, cols = _encode(stage1_df)
    is_train = stage1_df["iso_code"].isin(train_iso).to_numpy()
    is_test = stage1_df["iso_code"].isin(test_iso).to_numpy()

    imputer = MissForest(random_state=random_state, n_jobs=n_jobs, verbose=verbose)
    X_train = imputer.fit_transform(X[is_train])
    X_test = imputer.transform(X[is_test]) if is_test.any() else X[is_test]

    out_cols = ["iso_code"] + TDP_COLUMNS + ["days", "status"]
    idx = [cols.index(c) for c in TDP_COLUMNS]
    parts = []
    for sel, Xi in ((is_train, X_train), (is_test, X_test)):
        part = stage1_df.loc[sel, ["iso_code", "days", "status"]].copy()
        part[TDP_COLUMNS] = Xi[:, idx]
        parts.append(part[out_cols].reset_index(drop=True))
    del imputer
    return parts[0], parts[1]
