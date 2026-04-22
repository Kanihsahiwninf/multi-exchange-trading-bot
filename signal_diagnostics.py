"""
signal_diagnostics.py -- Pre-Training Statistical Signal Validation
====================================================================
Validates that features contain predictive signal BEFORE PPO training.

For each feature computes:
    - Pearson correlation with forward 1h return
    - Spearman rank correlation
    - Information Coefficient (IC) = Spearman per time window
    - Rolling IC stability (mean, std across time folds)
    - t-statistic of mean IC
    - p-value

Gate rule:
    Keep features with |IC| > 0.02 AND p < 0.05.
    If ZERO features pass -> "No alpha detected", halt.

Cross-validation across 5 time folds (NOT random — sequential).
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Tuple, Optional


def compute_feature_diagnostics(
    df: pd.DataFrame,
    feature_cols: List[str],
    forward_return_col: str = 'log_ret',
    n_folds: int = 5,
    ic_threshold: float = 0.02,
    p_threshold: float = 0.05,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Run full signal validation on all features.

    Parameters
    ----------
    df : DataFrame with features and forward return column.
    feature_cols : List of feature column names to validate.
    forward_return_col : Column containing the return to predict.
    n_folds : Number of sequential time folds for IC stability.
    ic_threshold : Minimum |IC| to pass.
    p_threshold : Maximum p-value to pass.

    Returns
    -------
    diagnostics_df : DataFrame with per-feature diagnostics.
    passed_features : List of feature names that pass the gate.
    """
    # Compute forward 1h return (shift -1 = next bar's return)
    fwd_ret = df[forward_return_col].shift(-1).fillna(0).values

    # Drop last row (no forward return)
    n = len(df) - 1
    fwd_ret = fwd_ret[:n]

    results = []

    for col in feature_cols:
        if col not in df.columns:
            continue

        x = df[col].values[:n]

        # Skip if constant or all NaN
        valid = np.isfinite(x) & np.isfinite(fwd_ret)
        if valid.sum() < 50:
            continue

        xv = x[valid]
        yv = fwd_ret[valid]

        if np.std(xv) < 1e-10:
            continue

        # Pearson correlation
        pearson_r, pearson_p = stats.pearsonr(xv, yv)

        # Spearman rank correlation (full sample IC)
        spearman_r, spearman_p = stats.spearmanr(xv, yv)

        # Rolling IC across time folds
        fold_size = len(xv) // n_folds
        fold_ics = []
        for i in range(n_folds):
            start = i * fold_size
            end = start + fold_size
            if end > len(xv):
                end = len(xv)
            if end - start < 30:
                continue
            fold_x = xv[start:end]
            fold_y = yv[start:end]
            if np.std(fold_x) < 1e-10 or np.std(fold_y) < 1e-10:
                fold_ics.append(0.0)
                continue
            ic, _ = stats.spearmanr(fold_x, fold_y)
            fold_ics.append(ic)

        if len(fold_ics) >= 2:
            ic_mean = np.mean(fold_ics)
            ic_std = np.std(fold_ics)
            # t-statistic: IC_mean / (IC_std / sqrt(n_folds))
            ic_tstat = ic_mean / (ic_std / np.sqrt(len(fold_ics)) + 1e-10)
            # two-sided p-value from t-distribution
            ic_pvalue = 2 * (1 - stats.t.cdf(abs(ic_tstat), df=len(fold_ics) - 1))
        else:
            ic_mean = spearman_r
            ic_std = 0.0
            ic_tstat = 0.0
            ic_pvalue = 1.0

        # Gate: |IC| > threshold AND p < p_threshold
        passed = abs(ic_mean) > ic_threshold and ic_pvalue < p_threshold

        results.append({
            'feature': col,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_r': spearman_r,
            'spearman_p': spearman_p,
            'ic_mean': ic_mean,
            'ic_std': ic_std,
            'ic_tstat': ic_tstat,
            'ic_pvalue': ic_pvalue,
            'passed': passed,
        })

    diagnostics_df = pd.DataFrame(results)
    if len(diagnostics_df) == 0:
        return diagnostics_df, []

    # Sort by |IC| descending
    diagnostics_df['abs_ic'] = diagnostics_df['ic_mean'].abs()
    diagnostics_df = diagnostics_df.sort_values('abs_ic', ascending=False).reset_index(drop=True)

    passed_features = diagnostics_df[diagnostics_df['passed']]['feature'].tolist()

    return diagnostics_df, passed_features


def print_signal_report(diagnostics_df: pd.DataFrame, passed_features: List[str]):
    """Print formatted signal validation report."""
    print("\n" + "=" * 80)
    print("  SIGNAL VALIDATION REPORT")
    print("=" * 80)
    print(f"  Features analyzed: {len(diagnostics_df)}")
    print(f"  Features passed:   {len(passed_features)}")
    print(f"  Gate: |IC| > 0.02 AND p < 0.05")
    print("-" * 80)
    print(f"  {'Feature':<30} {'IC_mean':>8} {'IC_std':>8} {'t-stat':>8} {'p-val':>8} {'Pass':>6}")
    print("-" * 80)

    for _, row in diagnostics_df.iterrows():
        marker = "  *" if row['passed'] else ""
        print(
            f"  {row['feature']:<30} "
            f"{row['ic_mean']:>8.4f} "
            f"{row['ic_std']:>8.4f} "
            f"{row['ic_tstat']:>8.3f} "
            f"{row['ic_pvalue']:>8.4f} "
            f"{'YES' if row['passed'] else 'no':>6}"
            f"{marker}"
        )

    print("=" * 80)

    if len(passed_features) == 0:
        print("\n  *** NO ALPHA DETECTED ***")
        print("  No features have statistically significant predictive power.")
        print("  Training PPO on noise will produce noise.")
        print("  Recommendation: Improve feature engineering or accept no edge.\n")
    else:
        print(f"\n  {len(passed_features)} features with significant IC:")
        for f in passed_features:
            print(f"    - {f}")
        print()


def run_signal_gate(
    df: pd.DataFrame,
    feature_cols: List[str],
    forward_return_col: str = 'log_ret',
    ic_threshold: float = 0.02,
    p_threshold: float = 0.05,
    halt_on_no_alpha: bool = False,
) -> List[str]:
    """
    Run signal validation and return passed features.

    If halt_on_no_alpha is True and no features pass, raises SystemExit.
    If False, returns all features as fallback (with warning).
    """
    diagnostics_df, passed = compute_feature_diagnostics(
        df, feature_cols,
        forward_return_col=forward_return_col,
        ic_threshold=ic_threshold,
        p_threshold=p_threshold,
    )

    print_signal_report(diagnostics_df, passed)

    if len(passed) == 0:
        if halt_on_no_alpha:
            raise SystemExit("HALT: No alpha detected. Training would amplify noise.")
        else:
            print("  WARNING: No features passed IC gate. Using all features (training may fail).")
            return feature_cols

    return passed
