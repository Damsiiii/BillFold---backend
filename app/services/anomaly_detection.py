"""
Anomaly Detection Engine for Personal Finance Recommendation System.

Provides pure functions to detect unusual transactions in transaction DataFrames:
- Statistical outliers (Leave-One-Out to avoid self-masking):
  - Per category: flag leave-one-out z-score > 3 or Tukey 3x IQR fence if category has >= 5 transactions.
  - Otherwise, fallback to leave-one-out global threshold across expense transactions,
    except for scheduled/fixed essential categories (Rent, Utilities, Health/Healthcare,
    Education, Fees) which are not compared against small daily global averages when
    category history is insufficient (< 5 transactions).
- Possible duplicate charges:
  - Flag transactions with identical normalized description (lowercase, collapsed whitespace)
    and identical amount occurring within duplicate_window_days (default 2 days).
- Large transaction at a new merchant:
  - Flag high-value transactions at merchants not seen earlier in history (when baseline history is sufficient).
- Wording policy:
  - All reasons and descriptions use 'unusual transaction', NEVER 'fraud'.

Rules:
- Pure functions: takes a pandas DataFrame, returns a plain Python dict.
- No database or LLM calls.
- All numbers computed in code.
- Contract enforcement: excludes 'transfer', 'refund', 'income', and 'unknown' rows from expense anomaly detection.
- Edge case handling: empty data, short history, missing category -> 'Uncategorized',
  missing optional columns, mixed currency.
"""

from typing import Any
import numpy as np
import pandas as pd
from app.services.analytics_engine import prepare_transactions

# Fixed/periodic essential categories typically occur once or a few times a month at higher
# ticket sizes than daily expenses, so comparing < 5 samples against global mean creates false positives.
FIXED_ESSENTIAL_CATEGORIES = {
    "rent",
    "utilities",
    "education",
    "health",
    "healthcare",
    "fees",
}


def _normalize_description(description: Any) -> str:
    """Normalize description using lowercase and collapsed internal whitespace."""
    return " ".join(str(description or "").strip().lower().split())


def _compute_leave_one_out_stats(
    amounts: np.ndarray, exclude_idx: int
) -> dict[str, float]:
    """Compute baseline statistics excluding the transaction under evaluation."""
    others = np.delete(amounts, exclude_idx)
    count = int(len(others))
    if count == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "iqr": 0.0,
        }

    q25 = float(np.percentile(others, 25))
    q75 = float(np.percentile(others, 75))
    return {
        "count": count,
        "mean": float(np.mean(others)),
        "std": float(np.std(others, ddof=0)) if count > 1 else 0.0,
        "median": float(np.median(others)),
        "q25": q25,
        "q75": q75,
        "iqr": q75 - q25,
    }


def _evaluate_outlier(
    amount: float,
    stats: dict[str, float],
    z_threshold: float,
) -> tuple[bool, bool, float]:
    """Evaluate z-score and Tukey 3x IQR outlier checks against a leave-one-out baseline."""
    mean_val = stats["mean"]
    std_val = stats["std"]
    iqr_val = stats["iqr"]
    iqr_fence = stats["q75"] + (3.0 * iqr_val)

    z_score = float((amount - mean_val) / std_val) if std_val > 0 else 0.0
    is_z_outlier = std_val > 0 and z_score > z_threshold
    is_iqr_outlier = (iqr_val > 0 and amount > iqr_fence and amount > mean_val) or (
        std_val == 0 and mean_val > 0 and amount >= (2.0 * mean_val)
    )
    return is_z_outlier, is_iqr_outlier, z_score


def _classify_severity(rules_triggered: list[str], metrics: dict[str, Any]) -> str:
    """Assign evidence-based severity ('low', 'medium', 'high') without classifying as fraud."""
    z_val = float(metrics.get("z_score", 0.0) or 0.0)
    ratio_val = float(
        metrics.get("ratio_to_avg", metrics.get("new_merchant_ratio", 0.0)) or 0.0
    )

    if len(rules_triggered) >= 2 or z_val >= 5.0 or ratio_val >= 5.0:
        return "high"
    if (
        "statistical_outlier" in rules_triggered
        or "duplicate_charge" in rules_triggered
        or float(metrics.get("new_merchant_ratio", 0.0) or 0.0) >= 3.5
    ):
        return "medium"
    return "low"


def detect_anomalies(
    df: pd.DataFrame,
    currency: str | None = None,
    month: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    z_threshold: float = 3.0,
    min_category_samples: int = 5,
    duplicate_window_days: int = 2,
    large_new_merchant_multiplier: float = 2.5,
    min_new_merchant_history: int = 5,
    min_new_merchant_days: int = 1,
) -> dict[str, Any]:
    """Detect unusual transactions based on statistical outliers, duplicates, and new merchants.

    Args:
        df: Input transactions DataFrame.
        currency: Optional currency code.
        month: Optional month filter ('YYYY-MM') for reported anomalies.
        start_date: Optional start date filter for reported anomalies.
        end_date: Optional end date filter for reported anomalies.
        z_threshold: Z-score cutoff for statistical outliers (default 3.0).
        min_category_samples: Minimum category sample size to use category stats (default 5).
        duplicate_window_days: Max days between identical charges to flag duplicate (default 2).
        large_new_merchant_multiplier: Multiplier over baseline avg to flag new merchant (default 2.5).
        min_new_merchant_history: Minimum prior expense transactions required before flagging a new merchant.
        min_new_merchant_days: Minimum days elapsed since dataset start before flagging a new merchant.

    Returns:
        dict containing flagged unusual transactions, counts by rule, history status, and metadata.
    """
    clean_df, active_curr = prepare_transactions(df, currency=currency)

    # Filter for expense transactions (exclude transfers, income, refunds, unknown)
    expenses_df = clean_df[clean_df["transaction_type"] == "expense"].copy()

    if expenses_df.empty:
        return {
            "anomalies": [],
            "total_anomalies": 0,
            "currency": active_curr,
            "filter_month": month,
            "filter_start_date": start_date,
            "filter_end_date": end_date,
            "history_status": "insufficient_history",
            "insufficient_history_categories": [],
            "explanation": "Insufficient historical data: no expense transactions are available to evaluate anomalies.",
            "summary_by_type": {
                "statistical_outlier": 0,
                "duplicate_charge": 0,
                "new_merchant_large_spend": 0,
            },
        }

    # Sort chronologically for sequence and merchant history analysis
    expenses_df = expenses_df.sort_values(
        by=["transaction_date", "transaction_id"]
    ).reset_index(drop=True)
    expenses_df["_norm_desc"] = expenses_df["description"].apply(_normalize_description)

    n_rows = len(expenses_df)
    has_sufficient_global_history = n_rows >= min_category_samples

    # Pre-index category amounts and position mapping for fast leave-one-out baselines
    global_amounts = expenses_df["amount"].to_numpy(dtype=float)
    category_groups: dict[str, tuple[np.ndarray, dict[int, int]]] = {}
    insufficient_history_categories: set[str] = set()

    for cat, group in expenses_df.groupby("category"):
        cat_name = str(cat)
        cat_indices = list(group.index)
        cat_amounts = group["amount"].to_numpy(dtype=float)
        pos_map = {df_idx: pos for pos, df_idx in enumerate(cat_indices)}
        category_groups[cat_name] = (cat_amounts, pos_map)
        if len(cat_amounts) < min_category_samples:
            insufficient_history_categories.add(cat_name)

    # --------------------------------------------------------------------------
    # Duplicate Detection (normalized description and amount within duplicate_window_days)
    # --------------------------------------------------------------------------
    parsed_dates = pd.to_datetime(expenses_df["transaction_date"])
    duplicate_flags: dict[str, list[dict[str, Any]]] = {}

    for i in range(n_rows):
        row_i = expenses_df.iloc[i]
        desc_i = str(row_i["_norm_desc"])
        if not desc_i or desc_i == "unknown":
            continue

        date_i = parsed_dates.iloc[i]
        amt_i = float(row_i["amount"])
        id_i = str(row_i["transaction_id"])

        for j in range(i + 1, n_rows):
            row_j = expenses_df.iloc[j]
            date_j = parsed_dates.iloc[j]
            day_diff = abs((date_j - date_i).days)

            if day_diff > duplicate_window_days:
                break

            desc_j = str(row_j["_norm_desc"])
            amt_j = float(row_j["amount"])
            id_j = str(row_j["transaction_id"])

            if desc_i == desc_j and abs(amt_i - amt_j) < 0.01:
                duplicate_flags.setdefault(id_i, []).append(
                    {
                        "matched_txn_id": id_j,
                        "matched_date": str(row_j["transaction_date"]),
                        "days_apart": int(day_diff),
                    }
                )
                duplicate_flags.setdefault(id_j, []).append(
                    {
                        "matched_txn_id": id_i,
                        "matched_date": str(row_i["transaction_date"]),
                        "days_apart": int(day_diff),
                    }
                )

    # --------------------------------------------------------------------------
    # Merchant History & Anomaly Evaluation per Transaction
    # --------------------------------------------------------------------------
    first_dataset_date = parsed_dates.iloc[0]
    seen_merchants: set[str] = set()
    anomalies = []

    for idx in range(n_rows):
        row = expenses_df.iloc[idx]
        t_id = str(row["transaction_id"])
        t_date = str(row["transaction_date"])
        t_desc = str(row["description"]).strip()
        t_cat = str(row["category"])
        t_amt = float(row["amount"])
        t_month = str(row.get("year_month", t_date[:7]))
        days_since_start = int((parsed_dates.iloc[idx] - first_dataset_date).days)
        has_new_merchant_history = (
            idx >= min_new_merchant_history and days_since_start >= min_new_merchant_days
        )

        norm_desc = str(row["_norm_desc"])
        has_known_merchant = bool(norm_desc and norm_desc != "unknown")
        is_first_time_merchant = has_known_merchant and (norm_desc not in seen_merchants)
        if has_known_merchant:
            seen_merchants.add(norm_desc)

        rules_triggered: list[str] = []
        reasons: list[str] = []
        explanation_details: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        cat_amounts, cat_pos_map = category_groups[t_cat]
        c_count = int(len(cat_amounts))
        is_fixed_essential = t_cat.strip().lower() in FIXED_ESSENTIAL_CATEGORIES
        baseline_mean = 0.0

        # Rule A: Statistical Outlier (Leave-One-Out Z-Score & Tukey 3x IQR)
        if not has_sufficient_global_history:
            metrics["insufficient_history"] = True
        elif c_count >= min_category_samples:
            loo_stats = _compute_leave_one_out_stats(cat_amounts, cat_pos_map[idx])
            is_z_outlier, is_iqr_outlier, z_score = _evaluate_outlier(
                t_amt, loo_stats, z_threshold
            )
            c_mean = loo_stats["mean"]
            ratio = (t_amt / c_mean) if c_mean > 0 else 1.0
            baseline_mean = c_mean

            if is_z_outlier or is_iqr_outlier:
                rules_triggered.append("statistical_outlier")
                threshold_name = (
                    "category_z_score" if is_z_outlier else "category_iqr_fence"
                )
                threshold_desc = (
                    f"z_score > {z_threshold}"
                    if is_z_outlier
                    else f"amount > {round(loo_stats['q75'] + (3.0 * loo_stats['iqr']), 2):,.2f} {active_curr} (Tukey 3x IQR fence)"
                )
                why_msg = (
                    f"Unusual transaction: {ratio:.1f}x larger than your usual {t_cat} spend "
                    f"({t_amt:,.2f} {active_curr} vs avg {c_mean:,.2f} {active_curr})"
                )
                reasons.append(why_msg)
                explanation_details.append(
                    {
                        "rule": "statistical_outlier",
                        "transaction_amount": round(t_amt, 2),
                        "baseline_value": round(c_mean, 2),
                        "threshold": threshold_desc,
                        "why_flagged": why_msg,
                    }
                )
                metrics.update(
                    {
                        "z_score": round(z_score, 2),
                        "category_avg": round(c_mean, 2),
                        "ratio_to_avg": round(ratio, 2),
                        "threshold_used": threshold_name,
                        "category_sample_count": c_count,
                        "insufficient_category_history": False,
                    }
                )
        elif is_fixed_essential:
            # Avoid falsely flagging normal Rent/Utilities bills against small daily global averages
            # when the category itself has fewer than min_category_samples transactions.
            if c_count >= 2:
                loo_stats = _compute_leave_one_out_stats(cat_amounts, cat_pos_map[idx])
                is_z_outlier, _, z_score = _evaluate_outlier(
                    t_amt, loo_stats, z_threshold
                )
                cat_med = loo_stats["median"]
                ratio = (t_amt / cat_med) if cat_med > 0 else 1.0
                if is_z_outlier and ratio >= 3.0:
                    rules_triggered.append("statistical_outlier")
                    why_msg = (
                        f"Unusual transaction: {ratio:.1f}x larger than your prior {t_cat} spend "
                        f"({t_amt:,.2f} {active_curr} vs median {cat_med:,.2f} {active_curr})"
                    )
                    reasons.append(why_msg)
                    explanation_details.append(
                        {
                            "rule": "statistical_outlier",
                            "transaction_amount": round(t_amt, 2),
                            "baseline_value": round(cat_med, 2),
                            "threshold": f"z_score > {z_threshold} and >= 3.0x category median",
                            "why_flagged": why_msg,
                        }
                    )
                    metrics.update(
                        {
                            "z_score": round(z_score, 2),
                            "category_avg": round(loo_stats["mean"], 2),
                            "ratio_to_avg": round(ratio, 2),
                            "threshold_used": "category_short_history_check",
                            "category_sample_count": c_count,
                            "insufficient_category_history": True,
                        }
                    )
                baseline_mean = cat_med
            else:
                metrics["insufficient_category_history"] = True
        else:
            # Fallback to leave-one-out global threshold for non-fixed categories with < 5 samples
            loo_stats = _compute_leave_one_out_stats(global_amounts, idx)
            is_z_outlier, is_iqr_outlier, z_score = _evaluate_outlier(
                t_amt, loo_stats, z_threshold
            )
            g_mean = loo_stats["mean"]
            ratio = (t_amt / g_mean) if g_mean > 0 else 1.0
            baseline_mean = g_mean

            if is_z_outlier or is_iqr_outlier:
                rules_triggered.append("statistical_outlier")
                threshold_name = (
                    "global_z_score" if is_z_outlier else "global_iqr_fence"
                )
                threshold_desc = (
                    f"global z_score > {z_threshold}"
                    if is_z_outlier
                    else f"amount > {round(loo_stats['q75'] + (3.0 * loo_stats['iqr']), 2):,.2f} {active_curr} (global Tukey 3x IQR fence)"
                )
                why_msg = (
                    f"Unusual transaction: {ratio:.1f}x larger than your overall typical spend "
                    f"({t_amt:,.2f} {active_curr} vs global avg {g_mean:,.2f} {active_curr})"
                )
                reasons.append(why_msg)
                explanation_details.append(
                    {
                        "rule": "statistical_outlier",
                        "transaction_amount": round(t_amt, 2),
                        "baseline_value": round(g_mean, 2),
                        "threshold": threshold_desc,
                        "why_flagged": why_msg,
                    }
                )
                metrics.update(
                    {
                        "z_score": round(z_score, 2),
                        "global_avg": round(g_mean, 2),
                        "ratio_to_avg": round(ratio, 2),
                        "threshold_used": threshold_name,
                        "category_sample_count": c_count,
                        "insufficient_category_history": True,
                    }
                )

        # Rule B: Possible Duplicate (same normalized description and amount within duplicate_window_days)
        if t_id in duplicate_flags:
            dup_matches = duplicate_flags[t_id]
            rules_triggered.append("duplicate_charge")
            match_details = ", ".join(
                [f"{m['matched_txn_id']} on {m['matched_date']}" for m in dup_matches]
            )
            why_msg = (
                f"Unusual transaction: Possible duplicate charge of {t_amt:,.2f} {active_curr} "
                f"matching {match_details} within {duplicate_window_days} days"
            )
            reasons.append(why_msg)
            explanation_details.append(
                {
                    "rule": "duplicate_charge",
                    "transaction_amount": round(t_amt, 2),
                    "baseline_value": round(t_amt, 2),
                    "threshold": f"identical normalized merchant & amount within <= {duplicate_window_days} days",
                    "why_flagged": why_msg,
                }
            )
            metrics["duplicate_matches"] = dup_matches

        # Rule C: Large transaction at a merchant not seen before (requires sufficient baseline
        # and avoids cold-start false positives at the beginning of the dataset)
        if (
            has_sufficient_global_history
            and has_new_merchant_history
            and is_first_time_merchant
            and baseline_mean > 0
            and not (is_fixed_essential and c_count < min_category_samples)
        ):
            is_large = t_amt >= (large_new_merchant_multiplier * baseline_mean)
            if is_large:
                rules_triggered.append("new_merchant_large_spend")
                ratio_new = t_amt / baseline_mean
                why_msg = (
                    f"Unusual transaction: Large spend of {t_amt:,.2f} {active_curr} at a new merchant "
                    f"not seen before ('{t_desc}'), {ratio_new:.1f}x higher than benchmark"
                )
                reasons.append(why_msg)
                explanation_details.append(
                    {
                        "rule": "new_merchant_large_spend",
                        "transaction_amount": round(t_amt, 2),
                        "baseline_value": round(baseline_mean, 2),
                        "threshold": f">= {large_new_merchant_multiplier:.1f}x benchmark after >= {min_new_merchant_history} prior transactions",
                        "why_flagged": why_msg,
                    }
                )
                metrics["new_merchant"] = True
                metrics["new_merchant_ratio"] = round(ratio_new, 2)

        if rules_triggered:
            severity = _classify_severity(rules_triggered, metrics)
            anomalies.append(
                {
                    "transaction_id": t_id,
                    "transaction_date": t_date,
                    "month": t_month,
                    "description": t_desc,
                    "amount": round(t_amt, 2),
                    "currency": active_curr,
                    "category": t_cat,
                    "severity": severity,
                    "rules_triggered": rules_triggered,
                    "reason": "; ".join(reasons),
                    "explanation_details": explanation_details,
                    "metrics": metrics,
                }
            )

    # --------------------------------------------------------------------------
    # Apply optional filters to returned anomalies
    # --------------------------------------------------------------------------
    filtered_anomalies = anomalies
    if month:
        filtered_anomalies = [a for a in filtered_anomalies if a["month"] == month]
    if start_date:
        filtered_anomalies = [
            a for a in filtered_anomalies if a["transaction_date"] >= start_date
        ]
    if end_date:
        filtered_anomalies = [
            a for a in filtered_anomalies if a["transaction_date"] <= end_date
        ]

    filtered_type_counts = {
        "statistical_outlier": sum(
            1 for a in filtered_anomalies if "statistical_outlier" in a["rules_triggered"]
        ),
        "duplicate_charge": sum(
            1 for a in filtered_anomalies if "duplicate_charge" in a["rules_triggered"]
        ),
        "new_merchant_large_spend": sum(
            1
            for a in filtered_anomalies
            if "new_merchant_large_spend" in a["rules_triggered"]
        ),
    }

    history_status = (
        "sufficient" if has_sufficient_global_history else "insufficient_history"
    )
    if not has_sufficient_global_history:
        top_explanation = (
            f"Insufficient historical evidence: only {n_rows} expense transaction(s) available "
            f"(minimum {min_category_samples} required for statistical outlier and new-merchant baselines)."
        )
    elif filtered_anomalies:
        top_explanation = (
            f"Detected {len(filtered_anomalies)} unusual transaction(s): "
            f"{filtered_type_counts['statistical_outlier']} statistical outlier(s), "
            f"{filtered_type_counts['duplicate_charge']} possible duplicate(s), and "
            f"{filtered_type_counts['new_merchant_large_spend']} new-merchant large spend(s)."
        )
    else:
        top_explanation = "No unusual transactions were detected in the analyzed records."

    if insufficient_history_categories:
        top_explanation += (
            f" Categories with limited history (< {min_category_samples} transactions): "
            f"{', '.join(sorted(insufficient_history_categories))}."
        )

    return {
        "anomalies": filtered_anomalies,
        "total_anomalies": len(filtered_anomalies),
        "currency": active_curr,
        "filter_month": month,
        "filter_start_date": start_date,
        "filter_end_date": end_date,
        "history_status": history_status,
        "insufficient_history_categories": sorted(insufficient_history_categories),
        "explanation": top_explanation,
        "summary_by_type": filtered_type_counts,
    }
