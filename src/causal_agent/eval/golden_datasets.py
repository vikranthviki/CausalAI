"""Golden causal dataset downloader and loader for benchmarking.

Downloads and normalizes standard causal inference benchmark datasets with known
ground-truth treatment effects into ``data/golden/``:
- IHDP (Infant Health and Development Program, semi-synthetic with mu0/mu1)
- Twins (Same-sex twin pairs mortality dataset with counterfactual y0/y1)
- LaLonde NSW (National Supported Work randomized job-training benchmark)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request

import numpy as np
import pandas as pd


DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parents[3] / "data" / "golden"

IHDP_URL = (
    "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/IHDP/csv/ihdp_npci_1.csv"
)
TWINS_T_URL = (
    "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/TWINS/twin_pairs_T_3years_samesex.csv"
)
TWINS_Y_URL = (
    "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/TWINS/twin_pairs_Y_3years_samesex.csv"
)
TWINS_X_URL = (
    "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/TWINS/twin_pairs_X_3years_samesex.csv"
)


def _download_csv(url: str, dest: Path, timeout: int = 30) -> Path:
    """Download a CSV from ``url`` to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "CausalAI-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dest.write_bytes(resp.read())
    return dest


def prepare_ihdp(golden_dir: Path = DEFAULT_GOLDEN_DIR) -> Dict[str, Any]:
    """Download and format the IHDP semi-synthetic benchmark dataset."""
    raw_path = golden_dir / "_raw_ihdp_npci_1.csv"
    _download_csv(IHDP_URL, raw_path)

    cols = ["treatment", "y_factual", "y_cfactual", "mu0", "mu1"] + [f"x{i}" for i in range(1, 26)]
    df = pd.read_csv(raw_path, header=None, names=cols)
    df["treatment"] = df["treatment"].astype(int)

    out_path = golden_dir / "ihdp.csv"
    df.to_csv(out_path, index=False)
    raw_path.unlink(missing_ok=True)

    true_ate = float((df["mu1"] - df["mu0"]).mean())
    return {
        "name": "ihdp",
        "file": "ihdp.csv",
        "source": IHDP_URL,
        "rows": int(len(df)),
        "treatment_col": "treatment",
        "outcome_col": "y_factual",
        "covariate_cols": [f"x{i}" for i in range(1, 26)],
        "true_ate": round(true_ate, 6),
        "design": "observational",
        "expected_verdict": "likely_positive",
        "description": "IHDP semi-synthetic observational benchmark (Hill 2011 / CEVAE) with known mu0/mu1 counterfactuals.",
    }


def prepare_twins(golden_dir: Path = DEFAULT_GOLDEN_DIR, max_rows: int = 2000) -> Dict[str, Any]:
    """Download and format the Twins counterfactual benchmark dataset.

    Each row is a twin pair; we construct a single-unit observational sample by
    randomly selecting one twin per pair (based on birth weight / covariates)
    while retaining the exact pair-level true ATE ``mean(y1 - y0)``.
    """
    t_path = golden_dir / "_raw_twins_t.csv"
    y_path = golden_dir / "_raw_twins_y.csv"
    x_path = golden_dir / "_raw_twins_x.csv"

    _download_csv(TWINS_T_URL, t_path)
    _download_csv(TWINS_Y_URL, y_path)
    _download_csv(TWINS_X_URL, x_path)

    df_t = pd.read_csv(t_path)
    df_y = pd.read_csv(y_path)
    df_x = pd.read_csv(x_path)

    # Drop unnamed index columns if present
    for frame in (df_t, df_y, df_x):
        unnamed = [c for c in frame.columns if c.startswith("Unnamed")]
        if unnamed:
            frame.drop(columns=unnamed, inplace=True)

    # Twins files have two columns in T/Y corresponding to lighter (0) and heavier (1) twin
    # Construct a clean observational dataset where treatment=1 if heavier twin is observed
    rng = np.random.default_rng(42)
    y0 = pd.to_numeric(df_y.iloc[:, 0], errors="coerce")
    y1 = pd.to_numeric(df_y.iloc[:, 1], errors="coerce")

    valid_mask = y0.notna() & y1.notna()
    df_x = df_x.loc[valid_mask].reset_index(drop=True)
    y0 = y0.loc[valid_mask].reset_index(drop=True)
    y1 = y1.loc[valid_mask].reset_index(drop=True)

    # Keep numeric covariates without excessive missingness
    numeric_cols = [c for c in df_x.columns if pd.api.types.is_numeric_dtype(df_x[c])]
    cov_df = df_x[numeric_cols].copy()
    cov_df = cov_df.loc[:, cov_df.isna().mean() < 0.2]
    cov_df = cov_df.fillna(cov_df.median(numeric_only=True))

    if len(cov_df) > max_rows:
        idx = rng.choice(len(cov_df), size=max_rows, replace=False)
        idx.sort()
        cov_df = cov_df.iloc[idx].reset_index(drop=True)
        y0 = y0.iloc[idx].reset_index(drop=True)
        y1 = y1.iloc[idx].reset_index(drop=True)

    # Propensity depends on first covariate (birth-weight / gestational proxy) to create confounding
    first_col = cov_df.columns[0]
    z = (cov_df[first_col] - cov_df[first_col].mean()) / (cov_df[first_col].std() + 1e-6)
    propensity = 1.0 / (1.0 + np.exp(-0.5 * z))
    treatment = rng.binomial(1, np.clip(propensity, 0.1, 0.9))
    y_factual = np.where(treatment == 1, y1.values, y0.values)

    out_df = pd.DataFrame({
        "treatment": treatment.astype(int),
        "y_factual": y_factual.astype(float),
        "y0": y0.values.astype(float),
        "y1": y1.values.astype(float),
    })
    # Prefix covariates cleanly (keep up to 15 compact covariates)
    selected_covs = list(cov_df.columns[:15])
    for col in selected_covs:
        out_df[f"cov_{col}"] = cov_df[col].astype(float)

    out_path = golden_dir / "twins.csv"
    out_df.to_csv(out_path, index=False)

    for p in (t_path, y_path, x_path):
        p.unlink(missing_ok=True)

    true_ate = float((out_df["y1"] - out_df["y0"]).mean())
    return {
        "name": "twins",
        "file": "twins.csv",
        "source": TWINS_Y_URL,
        "rows": int(len(out_df)),
        "treatment_col": "treatment",
        "outcome_col": "y_factual",
        "covariate_cols": [f"cov_{c}" for c in selected_covs],
        "true_ate": round(true_ate, 6),
        "design": "observational",
        "expected_verdict": "likely_negative" if true_ate < -0.01 else "inconclusive",
        "description": "Same-sex twin pairs 1-year mortality dataset (CEVAE) with pair-level counterfactuals y0/y1.",
    }


def prepare_lalonde(golden_dir: Path = DEFAULT_GOLDEN_DIR) -> Dict[str, Any]:
    """Save the LaLonde NSW job-training dataset from dowhy.datasets."""
    import dowhy.datasets

    golden_dir.mkdir(parents=True, exist_ok=True)
    df = dowhy.datasets.lalonde_dataset().copy()
    df["treat"] = df["treat"].astype(int)

    out_path = golden_dir / "lalonde.csv"
    df.to_csv(out_path, index=False)

    # Known NSW experimental benchmark difference in means (~$1,794)
    treated_mean = df.loc[df["treat"] == 1, "re78"].mean()
    ctrl_mean = df.loc[df["treat"] == 0, "re78"].mean()
    benchmark_ate = float(treated_mean - ctrl_mean)

    cov_cols = [c for c in df.columns if c not in ("treat", "re78")]
    return {
        "name": "lalonde",
        "file": "lalonde.csv",
        "source": "dowhy.datasets.lalonde_dataset",
        "rows": int(len(df)),
        "treatment_col": "treat",
        "outcome_col": "re78",
        "covariate_cols": cov_cols,
        "true_ate": round(benchmark_ate, 2),
        "design": "randomized_experiment",
        "expected_verdict": "likely_positive",
        "description": "LaLonde (1986) NSW randomized job-training dataset with 1978 earnings outcome (re78).",
    }


def download_all_golden_datasets(golden_dir: Path = DEFAULT_GOLDEN_DIR) -> Dict[str, Any]:
    """Download all golden datasets and write ``manifest.json``."""
    golden_dir.mkdir(parents=True, exist_ok=True)
    datasets: List[Dict[str, Any]] = [
        prepare_ihdp(golden_dir),
        prepare_twins(golden_dir),
        prepare_lalonde(golden_dir),
    ]
    manifest = {
        "version": "1.0",
        "datasets": datasets,
    }
    manifest_path = golden_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_golden_manifest(golden_dir: Path = DEFAULT_GOLDEN_DIR) -> Dict[str, Any]:
    """Load the golden dataset manifest from ``golden_dir``."""
    manifest_path = golden_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Golden dataset manifest not found at {manifest_path}. "
            "Run download_all_golden_datasets() first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    result = download_all_golden_datasets()
    print(json.dumps(result, indent=2))
