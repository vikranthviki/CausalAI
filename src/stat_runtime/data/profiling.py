"""Data profiling module for detecting data structure and variable characteristics.

Rule (§5 of plan.md):
The profiling step flags candidate confounders/mediators/colliders with supporting statistics,
not silently deciding the causal role of a variable. All functions return structured measurements.
"""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from stat_runtime.data.schema import ColumnProfile


def profile_column(series: pd.Series) -> ColumnProfile:
    """Compute structured summary statistics for a column."""
    name = str(series.name)
    n = len(series)
    missing = int(series.isna().sum())
    missing_rate = float(missing / n) if n > 0 else 0.0
    unique = int(series.nunique(dropna=True))
    is_num = bool(pd.api.types.is_numeric_dtype(series))
    is_dt = bool(pd.api.types.is_datetime64_any_dtype(series))

    summary: Dict[str, Any] = {}
    if is_num and not series.dropna().empty:
        clean = series.dropna()
        summary = {
            "mean": float(clean.mean()),
            "std": float(clean.std()) if len(clean) > 1 else 0.0,
            "min": float(clean.min()),
            "p25": float(clean.quantile(0.25)),
            "median": float(clean.median()),
            "p75": float(clean.quantile(0.75)),
            "max": float(clean.max()),
        }

    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        missing_count=missing,
        missing_rate=missing_rate,
        unique_count=unique,
        is_numeric=is_num,
        is_datetime=is_dt,
        summary=summary,
    )


def detect_data_structure(
    df: pd.DataFrame,
    unit_col: Optional[str] = None,
    time_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Detect whether data is cross-sectional, time-series, or panel.

    Returns structured measurements.
    """
    n_rows = len(df)

    # Auto-detect potential unit and time columns if not given
    detected_unit = unit_col
    detected_time = time_col

    if detected_unit is None:
        for col in df.columns:
            if "id" in col.lower() or "user" in col.lower():
                detected_unit = col
                break

    if detected_time is None:
        for col in df.columns:
            if (
                pd.api.types.is_datetime64_any_dtype(df[col])
                or "time" in col.lower()
                or "date" in col.lower()
            ):
                detected_time = col
                break

    structure = "cross_sectional"
    unit_repeated = False
    time_points = 0

    if detected_unit and detected_unit in df.columns:
        n_units = df[detected_unit].nunique()
        unit_repeated = bool(n_units < n_rows)

    if detected_time and detected_time in df.columns:
        time_points = int(df[detected_time].nunique())

    if unit_repeated and time_points > 1:
        structure = "panel"
    elif time_points > 1 and (not detected_unit or df[detected_unit].nunique() == 1):
        structure = "time_series"
    else:
        structure = "cross_sectional"

    return {
        "tool": "detect_data_structure",
        "result": {
            "data_type": structure,
            "unit_col": detected_unit,
            "time_col": detected_time,
            "total_rows": n_rows,
            "unique_units": (
                int(df[detected_unit].nunique())
                if detected_unit and detected_unit in df.columns
                else None
            ),
            "time_periods": time_points if detected_time and detected_time in df.columns else None,
            "is_balanced_panel": (
                bool(n_rows == (df[detected_unit].nunique() * time_points))
                if (structure == "panel" and detected_unit and detected_time)
                else False
            ),
        },
        "status": "informational",
    }


def flag_variable_candidates(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariate_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Calculate statistical associations for covariates with treatment and outcome.

    Flags candidate confounders/mediators/colliders with supporting statistics,
    NOT silently deciding the causal role of a variable (§5).
    """
    if covariate_cols is None:
        covariate_cols = [c for c in df.columns if c not in [treatment_col, outcome_col]]

    associations = []
    for cov in covariate_cols:
        if not pd.api.types.is_numeric_dtype(df[cov]):
            continue

        clean = df[[cov, treatment_col, outcome_col]].dropna()
        if len(clean) < 5:
            continue

        corr_treat = (
            float(clean[cov].corr(clean[treatment_col]))
            if pd.api.types.is_numeric_dtype(clean[treatment_col])
            else 0.0
        )
        corr_out = (
            float(clean[cov].corr(clean[outcome_col]))
            if pd.api.types.is_numeric_dtype(clean[outcome_col])
            else 0.0
        )

        associations.append(
            {
                "variable": cov,
                "corr_with_treatment": round(corr_treat, 4),
                "corr_with_outcome": round(corr_out, 4),
                "potential_confounder_flag": bool(abs(corr_treat) > 0.05 and abs(corr_out) > 0.05),
            }
        )

    return {
        "tool": "flag_variable_candidates",
        "result": {
            "treatment_col": treatment_col,
            "outcome_col": outcome_col,
            "associations": associations,
        },
        "status": "informational",
    }


def detect_analysis_context(df, question=None):
    """Detect data structure and analysis context.

    DATA-DRIVEN approach: columns scored by statistical properties.
    Name keywords are tie-breakers only -- not gates.
    """
    from typing import Dict, List

    structure = detect_data_structure(df)
    data_type = structure["result"]["data_type"]
    n_rows = len(df)

    # Step 1: statistical shape per column
    col_meta = {}
    for col in df.columns:
        s = df[col]
        is_num = bool(pd.api.types.is_numeric_dtype(s))
        is_dt = bool(pd.api.types.is_datetime64_any_dtype(s))
        is_str = bool(
            pd.api.types.is_string_dtype(s)
            or pd.api.types.is_object_dtype(s)
            or pd.api.types.is_categorical_dtype(s)
            or str(s.dtype).lower() in ("object", "string", "str", "category")
        )
        n_unique = int(s.nunique(dropna=True))
        clean = s.dropna()
        is_binary_01 = is_proportion = is_sequential_id = is_monotone = has_variance = False
        val_min = val_max = val_std = 0.0
        if is_num and len(clean) > 0:
            val_min, val_max = float(clean.min()), float(clean.max())
            val_std = float(clean.std()) if len(clean) > 1 else 0.0
            uv = set(clean.unique())
            is_binary_01 = n_unique == 2 and uv.issubset({0, 1, 0.0, 1.0})
            is_proportion = not is_binary_01 and val_min >= 0 and val_max <= 1 and n_unique > 5
            is_sequential_id = (
                n_unique >= 0.9 * n_rows
                and val_min >= 0
                and abs(val_max - n_rows) < 0.1 * n_rows
                and val_std > 0
            )
            try:
                is_monotone = bool(clean.is_monotonic_increasing or clean.is_monotonic_decreasing)
            except Exception:
                is_monotone = False
            has_variance = val_std > 1e-9
        # Check if non-numeric column is high-cardinality free text vs categorical
        is_high_cardinality_text = bool(is_str and n_rows >= 20 and n_unique > 0.5 * n_rows)

        col_meta[col] = dict(
            is_num=is_num,
            is_dt=is_dt,
            is_str=is_str,
            n_unique=n_unique,
            missing_rate=int(s.isna().sum()) / n_rows if n_rows > 0 else 0.0,
            is_binary_01=is_binary_01,
            is_proportion=is_proportion,
            is_sequential_id=is_sequential_id,
            is_monotone=is_monotone,
            has_variance=has_variance,
            is_group_col=(is_str and 2 <= n_unique <= 10),
            is_high_cardinality_text=is_high_cardinality_text,
            val_min=val_min,
            val_max=val_max,
            val_std=val_std,
        )

    # Step 2: name hints (tie-breakers only)
    _T = {
        "treat",
        "variant",
        "group",
        "arm",
        "condition",
        "intervention",
        "exposure",
        "policy",
        "campaign",
        "is_treated",
    }
    _O = {
        "revenue",
        "sales",
        "profit",
        "conversion",
        "purchase",
        "purchased",
        "churn",
        "churned",
        "retention",
        "order",
        "orders",
        "click",
        "clicked",
        "signup",
        "activation",
        "refund",
        "complaint",
        "ticket",
        "metric",
        "outcome",
        "response",
        "rate",
        "score",
        "pct",
        "percent",
        "value",
        "spend",
        "visit",
        "session",
        "pageview",
        "bounce",
        "kpi",
        "result",
        "target",
        "label",
    }
    _TI = {
        "time",
        "date",
        "period",
        "month",
        "year",
        "quarter",
        "week",
        "day",
        "timestamp",
        "datetime",
    }
    _U = {
        "id",
        "user",
        "customer",
        "account",
        "entity",
        "unit",
        "subject",
        "store",
        "product",
        "item",
    }
    _OP = {"_id", "id_", "_number", "_index", "_key", "row_num", "sequence"}

    # Additional names that are time-period indicators, not treatment variables
    _POST_INDICATORS = {
        "is_post",
        "post",
        "after",
        "pre",
        "is_pre",
        "period",
        "is_before",
        "is_after",
        "treated_period",
        "intervention_period",
    }

    def _h(col, hints):
        cl = col.lower()
        return 2.0 if any(h in cl for h in hints) else 0.0

    def _p(col, pens):
        cl = col.lower()
        return -5.0 if any(p in cl for p in pens) else 0.0

    # Step 3: scorers
    def _ts(col):
        m = col_meta[col]
        s = 0.0
        has_name_hint = bool(_h(col, _T))
        if m["is_binary_01"]:
            # Named treatment columns (is_treated, variant, etc.) score high
            # Unnamed binary columns score low -- they could be any event flag
            s += 12.0 if has_name_hint else 4.0
        if m["is_group_col"] and 2 <= m["n_unique"] <= 5:
            s += 12.0 if has_name_hint else 2.0
        if m["is_sequential_id"]:
            s -= 15.0  # Only penalise seq IDs, not panel indicators
        if m["is_dt"]:
            s -= 20.0
        # Time-period indicators should never be treatment columns
        if any(p in col.lower() for p in _POST_INDICATORS):
            s -= 20.0
        return s + (2.0 if has_name_hint else 0.0)

    def _os(col, tc):
        m = col_meta[col]
        if not m["is_num"] or m["is_sequential_id"] or col == tc:
            return -999.0
        if m["is_monotone"] and m["n_unique"] > 0.5 * n_rows:
            return -999.0
        # Time-period indicators should not be outcomes
        if col.lower() in _POST_INDICATORS or any(p in col.lower() for p in _POST_INDICATORS):
            return -999.0
        s = 0.0
        if m["is_binary_01"] and m["has_variance"]:
            cl = col.lower()
            # 'is_*' structural flag columns (is_weekend, is_holiday, is_post) score lower
            # than named business-event flags (purchased, churned) -- name hint differentiates
            if cl.startswith("is_") and not _h(col, _O):
                s += 4.0  # structural flag: lower than business event
            else:
                s += 12.0  # binary business metric
        elif m["is_proportion"]:
            s += 8.0
        elif m["has_variance"]:
            s += 4.0
            # Continuous outcomes with large scale (revenue, counts) deserve a bonus
            if m["val_std"] > 100:
                s += 4.0
            elif m["val_std"] > 10:
                s += 2.0
        else:
            s -= 5.0
        s += _p(col, _OP) + _h(col, _O)
        ci = list(df.columns).index(col)
        ti = list(df.columns).index(tc) if tc and tc in df.columns else 0
        if ci > ti:
            s += 1.0
        # Data-driven tie-breaker: correlation with treatment
        if tc and tc in df.columns and pd.api.types.is_numeric_dtype(df[tc]):
            try:
                corr = abs(float(df[col].corr(df[tc])))
                if not (corr != corr):  # not NaN
                    s += corr * 3.0
            except Exception:
                pass
        return s

    def _tis(col):
        m = col_meta[col]
        s = 20.0 if m["is_dt"] else 0.0
        if (
            m["is_num"]
            and m["is_monotone"]
            and not m["is_sequential_id"]
            and m["n_unique"] < 0.5 * n_rows
        ):
            s += 10.0
        return s + _h(col, _TI)

    def _us(col):
        m = col_meta[col]
        return (10.0 if m["is_sequential_id"] else 0.0) + _h(col, _U)

    # Step 4: elect treatment
    # Two tiers:
    # - HIGH_CONFIDENCE (score >= 12): named treatment columns (is_treated, variant, ...)
    # - LOW_CONFIDENCE  (score >=  4): unnamed binary/group columns (may be treatment or outcome)
    # We elect from high-confidence first; low-confidence as fallback.
    # Only high-confidence columns are suppressed from outcomes.
    t_sc = {c: _ts(c) for c in df.columns}
    HIGH_T = 12.0
    LOW_T = 4.0
    high_conf_t = sorted(
        [c for c in df.columns if t_sc[c] >= HIGH_T], key=t_sc.__getitem__, reverse=True
    )
    all_t = sorted([c for c in df.columns if t_sc[c] >= LOW_T], key=t_sc.__getitem__, reverse=True)

    treatment_candidates = high_conf_t if high_conf_t else all_t
    has_experiment_structure = bool(treatment_candidates)
    best_treatment_col = treatment_candidates[0] if treatment_candidates else None

    # String fallback: only if no scored candidates at all
    if not has_experiment_structure:
        for col in df.columns:
            if col_meta[col]["is_str"] and col_meta[col]["n_unique"] == 2:
                vals = {str(v).lower() for v in df[col].dropna().unique()}
                if vals.issubset(
                    {
                        "control",
                        "treatment",
                        "a",
                        "b",
                        "0",
                        "1",
                        "baseline",
                        "test",
                        "treated",
                        "untreated",
                    }
                ):
                    has_experiment_structure, best_treatment_col, treatment_candidates = (
                        True,
                        col,
                        [col],
                    )
                    high_conf_t = [col]
                    break

    # Step 5: rank outcomes -- only HIGH-CONFIDENCE treatment columns excluded from outcomes
    o_sc = {c: _os(c, best_treatment_col) for c in df.columns}
    for tc in high_conf_t:
        o_sc[tc] = -999.0  # a named treatment column cannot be an outcome
    outcome_candidates = sorted(
        [c for c in df.columns if o_sc[c] > -100], key=o_sc.__getitem__, reverse=True
    )

    # Step 6: time & unit
    ti_sc = {c: _tis(c) for c in df.columns}
    time_candidates = sorted(
        [c for c in df.columns if ti_sc[c] > 0], key=ti_sc.__getitem__, reverse=True
    )
    u_sc = {c: _us(c) for c in df.columns}
    unit_candidates = sorted(
        [c for c in df.columns if u_sc[c] > 0], key=u_sc.__getitem__, reverse=True
    )

    # ------------------------------------------------------------------ #
    # Step 7: Detect non-analytical / identifier / constant / excluded cols
    # ------------------------------------------------------------------ #
    identifier_columns: List[str] = []
    constant_columns: List[str] = []
    excluded_columns: Dict[str, str] = {}

    for col in df.columns:
        m = col_meta[col]
        col_lower = col.lower()
        unique_pct = (m["n_unique"] / n_rows * 100.0) if n_rows > 0 else 0.0

        # A) Zero variance / constant columns
        if m["n_unique"] <= 1 or (m["is_num"] and not m["has_variance"]):
            constant_columns.append(col)
            excluded_columns[col] = f"Constant column (zero variance, {m['n_unique']} unique value)"
            continue

        # B) High missingness (>85% missing)
        if m["missing_rate"] >= 0.85:
            excluded_columns[col] = (
                f"High missingness ({m['missing_rate'] * 100:.1f}% missing values)"
            )
            continue

        # C) Identifiers & Keys
        is_id_named = any(h in col_lower for h in _U) or any(p in col_lower for p in _OP)
        if m["is_sequential_id"]:
            identifier_columns.append(col)
            excluded_columns[col] = (
                f"Sequential primary identifier ({unique_pct:.1f}% unique range)"
            )
        elif is_id_named and (unique_pct >= 80.0 or m["n_unique"] == n_rows):
            identifier_columns.append(col)
            excluded_columns[col] = (
                f"Entity identifier / key ({unique_pct:.1f}% unique, matches ID patterns)"
            )
        elif unique_pct >= 98.0 and n_rows >= 30 and not m["is_num"]:
            identifier_columns.append(col)
            excluded_columns[col] = (
                f"Unique text / identifier ({unique_pct:.1f}% unique non-numeric values)"
            )

        # D) High-cardinality unstructured text
        elif m["is_high_cardinality_text"] and col not in identifier_columns:
            excluded_columns[col] = (
                f"High cardinality free text ({unique_pct:.1f}% unique non-categorical strings)"
            )

    # Step 8: question-driven boost (before assigning confounders)
    if question:
        q_lower = question.lower()
        bumped = False
        for col in df.columns:
            if col.lower() in q_lower:
                o_sc[col] = o_sc.get(col, 0) + 20.0
                bumped = True
        if bumped:
            outcome_candidates = sorted(
                [c for c in df.columns if o_sc[c] > -100], key=o_sc.__getitem__, reverse=True
            )

    # Confounders (must not be assigned to treatment/outcome/time/unit or excluded)
    primary_outcome = outcome_candidates[0] if outcome_candidates else None
    assigned = set(
        treatment_candidates[:1]
        + ([primary_outcome] if primary_outcome else [])
        + time_candidates[:1]
        + unit_candidates[:1]
        + list(excluded_columns.keys())
    )
    confounder_candidates = [
        c
        for c in df.columns
        if c not in assigned
        and not col_meta[c]["is_sequential_id"]
        and ((col_meta[c]["is_num"] and col_meta[c]["has_variance"]) or col_meta[c]["is_group_col"])
    ]

    # Helper: detect observational confounding via pre-treatment covariate imbalance (max |SMD| or prop diff)
    max_cov_smd = 0.0
    if (
        has_experiment_structure
        and data_type == "cross_sectional"
        and best_treatment_col
        and confounder_candidates
    ):
        t_series = df[best_treatment_col]
        t_vals = [v for v in t_series.dropna().unique()]
        if len(t_vals) == 2:
            mask_c = t_series == t_vals[0]
            mask_t = t_series == t_vals[1]
            for cov in confounder_candidates:
                if col_meta[cov]["is_num"]:
                    vc = pd.to_numeric(df.loc[mask_c, cov], errors="coerce").dropna()
                    vt = pd.to_numeric(df.loc[mask_t, cov], errors="coerce").dropna()
                    if len(vc) >= 5 and len(vt) >= 5:
                        pooled_std = float(np.sqrt((vc.var(ddof=1) + vt.var(ddof=1)) / 2.0))
                        if pooled_std > 1e-9:
                            smd = abs(float(vt.mean() - vc.mean())) / pooled_std
                            max_cov_smd = max(max_cov_smd, smd)
                elif col_meta[cov]["is_group_col"]:
                    pc = df.loc[mask_c, cov].value_counts(normalize=True)
                    pt = df.loc[mask_t, cov].value_counts(normalize=True)
                    cats = set(pc.index).union(pt.index)
                    max_diff = max(abs(float(pt.get(k, 0.0)) - float(pc.get(k, 0.0))) for k in cats)
                    # Convert proportion difference to approximate SMD scale (2*diff)
                    max_cov_smd = max(max_cov_smd, 2.0 * max_diff)

    # Step 9: context routing
    context, feasible_methods, warnings = "descriptive", ["descriptive_stats"], []
    q_forces_obs = bool(
        question and any(k in question.lower() for k in ["observational", "confound", "dml"])
    )
    if has_experiment_structure and data_type == "cross_sectional":
        if max_cov_smd > 0.15 or q_forces_obs:
            context, feasible_methods = "observational", ["dml", "dml_with_covariates"]
            warnings.append(
                f"Covariate imbalance detected (max |SMD|={max_cov_smd:.2f}) -- routing cross-sectional data to DML observational adjustment."
            )
        else:
            context, feasible_methods = "experiment", ["ab_test", "welch_t_test"]
            if confounder_candidates:
                feasible_methods.append("dml")
    elif has_experiment_structure and data_type == "panel":
        context, feasible_methods = "panel_did", ["did", "panel_regression"]
        if confounder_candidates:
            feasible_methods.append("dml")
    elif has_experiment_structure and data_type == "time_series":
        context, feasible_methods = "time_series_causal", ["did", "interrupted_time_series"]
    elif data_type == "time_series" and not has_experiment_structure:
        context, feasible_methods = "time_series", ["trend_analysis", "structural_break_detection"]
        warnings.append("No treatment variable detected. Trend/break analysis possible.")
    elif has_experiment_structure:
        context, feasible_methods = "observational", ["dml"]
        if confounder_candidates:
            feasible_methods.append("dml_with_covariates")
        warnings.append("No randomization detected -- estimates are observational.")
    else:
        warnings.append("No treatment or time structure detected. Descriptive only.")

    if question:
        q_lower = question.lower()
        if any(k in q_lower for k in ["why", "falling", "declining", "dropping", "decreased"]):
            if "trend_analysis" not in feasible_methods:
                feasible_methods.append("trend_analysis")
        if any(k in q_lower for k in ["cause", "effect", "impact", "increase", "should"]):
            if has_experiment_structure and "dml" not in feasible_methods:
                feasible_methods.append("dml")

    return {
        "tool": "detect_analysis_context",
        "result": {
            **structure["result"],
            "analysis_context": context,
            "has_experiment_structure": has_experiment_structure,
            "best_treatment_col": best_treatment_col,
            "treatment_candidates": treatment_candidates,
            "outcome_candidates": outcome_candidates,
            "confounder_candidates": confounder_candidates,
            "time_candidates": time_candidates,
            "unit_candidates": unit_candidates,
            "identifier_columns": identifier_columns,
            "constant_columns": constant_columns,
            "excluded_columns": excluded_columns,
            "feasible_methods": feasible_methods,
            "warnings": warnings,
            "total_columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "status": "informational",
    }
