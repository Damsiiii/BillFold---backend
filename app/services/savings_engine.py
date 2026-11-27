"""
Savings Engine for Personal Finance Recommendation System.

Provides pure functions to analyze savings performance and generate recommendations:
1. Savings Gap Analysis:
   - Evaluates current savings rate vs a target savings rate (default 20%).
   - Validates target_rate (0.0 <= target_rate <= 1.0) and avoids divide-by-zero.
2. Discretionary Spending Cuts:
   - Identifies and ranks discretionary categories by monthly spending.
   - When month=None, averages multi-month category spending over active months.
   - Adapts recommended cut percentages to the savings shortfall from target_rate.
3. Subscription Detection:
   - Normalizes merchant descriptions (lowercase + collapsed whitespace).
   - Detects recurring monthly subscriptions using amount similarity and interval consistency.
   - Computes annualized costs and cancellation savings.

Rules:
- Pure functions: takes a pandas DataFrame, returns a plain Python dict.
- No database or LLM calls.
- All numbers computed in code.
- Contract enforcement: excludes 'transfer', 'refund', and non-expense transactions from calculations.
- Edge case handling: empty data, zero income (no divide-by-zero), missing category -> 'Uncategorized',
  mixed currency, insufficient history.
"""

import math
from typing import Any
import numpy as np
import pandas as pd
from app.services.analytics_engine import compute_financial_summary, prepare_transactions
from app.services.budget_engine import is_discretionary_category

DEFAULT_TARGET_SAVINGS_RATE = 0.20  # 20% savings target

# Essential fixed recurring categories should be tracked for budgeting rather than
# recommended for cancellation as discretionary subscriptions.
ESSENTIAL_RECURRING_CATEGORIES = {
    "rent",
    "utilities",
    "education",
    "health",
    "healthcare",
    "fees",
}


def _is_essential_recurring_category(category_name: str) -> bool:
    """Return True if a recurring payment category represents an essential fixed bill."""
    return category_name.strip().lower() in ESSENTIAL_RECURRING_CATEGORIES


def _validate_target_rate(target_rate: float) -> float:
    """Validate that target_rate is a finite number in [0.0, 1.0]."""
    if isinstance(target_rate, bool) or not isinstance(target_rate, (int, float)):
        raise ValueError("target_rate must be a numeric value between 0.0 and 1.0.")
    rate = float(target_rate)
    if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
        raise ValueError(
            "target_rate must be between 0.0 and 1.0 (for example, 0.20 for 20%)."
        )
    return rate


def _normalize_merchant_name(description: str) -> str:
    """Normalize merchant description for consistent grouping."""
    return " ".join(str(description or "").strip().lower().split())


def _count_active_months(clean_df: pd.DataFrame) -> int:
    """Count distinct active income/expense months for multi-month monthly averaging."""
    active = clean_df[clean_df["transaction_type"].isin(["income", "expense"])]
    if active.empty:
        return 1
    return max(1, int(active["year_month"].nunique()))


def analyze_savings_gap(
    df: pd.DataFrame,
    target_rate: float = DEFAULT_TARGET_SAVINGS_RATE,
    month: str | None = None,
    currency: str | None = None,
) -> dict[str, Any]:
    """Calculate the gap between current savings rate and target rate (default 20%).

    Rule: Validate target_rate in [0.0, 1.0].
    Rule: Avoid division by zero when income is zero or negative.
    Rule: Exclude transfers and refunds from income calculations.

    Args:
        df: Input transactions DataFrame.
        target_rate: Target savings rate as a decimal (e.g. 0.20 for 20%).
        month: Optional month filter ('YYYY-MM').
        currency: Optional currency code.

    Returns:
        dict containing current rate, target rate, gap, and monetary shortfall.
    """
    validated_rate = _validate_target_rate(target_rate)
    summary = compute_financial_summary(df, currency=currency, month=month)

    total_income = float(summary["total_income"])
    total_expenses = float(summary["total_expenses"])
    net_savings = float(summary["net_savings"])
    current_savings_rate = float(summary["savings_rate"])
    active_curr = str(summary["currency"])

    # Target savings in currency
    target_savings_amount = (
        round(total_income * validated_rate, 2) if total_income > 0 else 0.0
    )

    # Rate gap: target - current
    rate_gap = round(validated_rate - current_savings_rate, 4)
    rate_gap_pct = round(rate_gap * 100, 2)

    # Monetary shortfall needed to hit the target
    if current_savings_rate >= validated_rate:
        meets_target = True
        savings_shortfall = 0.0
    else:
        meets_target = False
        savings_shortfall = max(0.0, round(target_savings_amount - net_savings, 2))

    return {
        "total_income": total_income,
        "total_expenses": total_expenses,
        "net_savings": net_savings,
        "current_savings_rate": current_savings_rate,
        "current_savings_rate_pct": round(current_savings_rate * 100, 2),
        "target_savings_rate": validated_rate,
        "target_savings_rate_pct": round(validated_rate * 100, 2),
        "savings_rate_gap": rate_gap,
        "savings_rate_gap_pct": rate_gap_pct,
        "target_savings_amount": target_savings_amount,
        "savings_shortfall": savings_shortfall,
        "meets_target": meets_target,
        "currency": active_curr,
        "month": month,
    }


def _select_cut_percentage(
    rank_idx: int, monthly_shortfall: float, total_monthly_disc: float
) -> float:
    """Compute a realistic category cut percentage informed by the monthly savings gap."""
    if monthly_shortfall <= 0.0 or total_monthly_disc <= 0.0:
        return 5.0

    needed_pct = (monthly_shortfall / total_monthly_disc) * 100.0
    if rank_idx < 2:
        return round(min(25.0, max(10.0, needed_pct)), 1)
    return round(min(20.0, max(5.0, needed_pct * 0.75)), 1)


def rank_discretionary_cuts(
    df: pd.DataFrame,
    target_rate: float = DEFAULT_TARGET_SAVINGS_RATE,
    month: str | None = None,
    currency: str | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Rank discretionary categories by monthly spend and compute realistic spending cuts.

    When month is None, category totals are averaged across active months so reported
    monthly savings represent genuine monthly reductions rather than multi-month totals.
    Cut percentages adapt to the savings shortfall implied by target_rate.

    Args:
        df: Input transactions DataFrame.
        target_rate: Target savings rate in [0.0, 1.0].
        month: Optional month filter ('YYYY-MM').
        currency: Optional currency code.

    Returns:
        tuple[list[dict], float]: List of ranked cut recommendations and total potential monthly savings.
    """
    validated_rate = _validate_target_rate(target_rate)
    clean_df, active_curr = prepare_transactions(df, currency=currency, month=month)
    expenses_df = clean_df[clean_df["transaction_type"] == "expense"]

    if expenses_df.empty:
        return [], 0.0

    num_months = 1 if month else _count_active_months(clean_df)
    gap_info = analyze_savings_gap(
        df, target_rate=validated_rate, month=month, currency=currency
    )
    monthly_shortfall = float(gap_info["savings_shortfall"]) / num_months

    # Group by category and convert multi-month totals to monthly average spend when month=None
    cat_spend = expenses_df.groupby("category")["amount"].sum().reset_index()
    cat_spend["monthly_spend"] = cat_spend["amount"] / num_months

    # Filter for discretionary categories
    cat_spend["is_discretionary"] = cat_spend["category"].apply(is_discretionary_category)
    disc_spend = cat_spend[cat_spend["is_discretionary"]].copy()

    if disc_spend.empty:
        return [], 0.0

    # Sort descending by monthly spend
    disc_spend = disc_spend.sort_values(
        by="monthly_spend", ascending=False
    ).reset_index(drop=True)
    total_disc_spend = float(disc_spend["monthly_spend"].sum())

    recommendations = []
    total_potential_savings = 0.0

    for rank_idx, row in disc_spend.iterrows():
        cat = str(row["category"])
        spend = round(float(row["monthly_spend"]), 2)
        share_of_disc = (spend / total_disc_spend * 100.0) if total_disc_spend > 0 else 0.0

        cut_pct = _select_cut_percentage(
            int(rank_idx), monthly_shortfall, total_disc_spend
        )
        potential_saving = round(spend * (cut_pct / 100.0), 2)
        new_spend_target = round(spend - potential_saving, 2)
        total_potential_savings += potential_saving

        target_note = (
            f"savings target of {validated_rate * 100:.0f}% is already met, so a gentle {cut_pct:.1f}% optimization cut is suggested"
            if monthly_shortfall <= 0.0
            else f"sized toward your {validated_rate * 100:.0f}% savings target (monthly shortfall: {monthly_shortfall:,.2f} {active_curr})"
        )

        recommendations.append(
            {
                "rank": int(rank_idx + 1),
                "category": cat,
                "current_spend": spend,
                "percentage_of_discretionary": round(share_of_disc, 2),
                "recommended_cut_percentage": cut_pct,
                "potential_monthly_saving": potential_saving,
                "suggested_new_monthly_spend": new_spend_target,
                "reason": (
                    f"Reduce {cat} spend by {cut_pct:.1f}% to save "
                    f"{potential_saving:,.2f} {active_curr}/month "
                    f"(new target: {new_spend_target:,.2f} {active_curr}; "
                    f"ranked #{int(rank_idx + 1)} discretionary category at {share_of_disc:.1f}% share over "
                    f"{str(num_months) + ' months avg' if num_months > 1 else 'target month'}; {target_note})"
                ),
            }
        )

    return recommendations, round(total_potential_savings, 2)


def _find_recurring_payments(
    df: pd.DataFrame,
    currency: str | None = None,
    min_occurrences: int = 3,
    min_interval_days: int = 20,
    max_interval_days: int = 40,
    max_amount_cv: float = 0.15,
    min_interval_consistency: float = 0.60,
    max_interval_cv: float = 0.35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect recurring monthly payments and separate discretionary subscriptions from essential bills."""
    clean_df, active_curr = prepare_transactions(df, currency=currency)
    expenses_df = clean_df[clean_df["transaction_type"] == "expense"].copy()

    if (
        expenses_df.empty
        or len(expenses_df) < min_occurrences
        or min_occurrences < 2
    ):
        return [], []

    expenses_df["dt"] = pd.to_datetime(expenses_df["transaction_date"])
    expenses_df["normalized_description"] = expenses_df["description"].apply(
        _normalize_merchant_name
    )
    expenses_df = expenses_df[expenses_df["normalized_description"] != ""].copy()
    expenses_df = expenses_df.sort_values(
        by=["dt", "transaction_id"]
    ).reset_index(drop=True)

    subscriptions: list[dict[str, Any]] = []
    essential_bills: list[dict[str, Any]] = []

    # Group by normalized merchant description
    for _, group in expenses_df.groupby("normalized_description"):
        if len(group) < min_occurrences:
            continue

        amounts = group["amount"]
        mean_amt = float(amounts.mean())
        std_amt = float(amounts.std(ddof=0)) if len(amounts) > 1 else 0.0

        # Check amount similarity (low coefficient of variation)
        cv = (std_amt / mean_amt) if mean_amt > 0 else 0.0
        if cv > max_amount_cv:
            continue

        # Check date intervals across distinct dates
        unique_dates = group["dt"].drop_duplicates().sort_values()
        if len(unique_dates) < min_occurrences:
            continue

        intervals = (unique_dates.diff().dt.days).dropna().tolist()
        if not intervals:
            continue

        avg_interval = float(np.mean(intervals))
        if not (min_interval_days <= avg_interval <= max_interval_days):
            continue

        # Consistency checks: reject irregular gaps whose average happens to land in [20, 40]
        in_window_count = sum(
            1 for gap in intervals if min_interval_days <= gap <= max_interval_days
        )
        consistency_ratio = in_window_count / len(intervals)
        if consistency_ratio < min_interval_consistency:
            continue

        interval_std = float(np.std(intervals, ddof=0)) if len(intervals) > 1 else 0.0
        interval_cv = (interval_std / avg_interval) if avg_interval > 0 else 0.0
        if interval_cv > max_interval_cv:
            continue

        display_merchant = str(group["description"].mode().iloc[0])
        monthly_cost = round(mean_amt, 2)
        annual_cost = round(monthly_cost * 12.0, 2)
        cat = str(group["category"].mode().iloc[0])
        first_date = str(group["transaction_date"].min())
        last_date = str(group["transaction_date"].max())

        base_record = {
            "merchant": display_merchant,
            "category": cat,
            "occurrence_count": int(len(group)),
            "average_amount": monthly_cost,
            "estimated_monthly_cost": monthly_cost,
            "estimated_annual_cost": annual_cost,
            "average_interval_days": round(avg_interval, 1),
            "first_seen_date": first_date,
            "last_seen_date": last_date,
            "currency": active_curr,
        }

        if _is_essential_recurring_category(cat):
            essential_bills.append(
                {
                    **base_record,
                    "payment_type": "essential_fixed",
                    "note": (
                        f"'{display_merchant}' is a recurring essential {cat} bill "
                        f"(~{monthly_cost:,.2f} {active_curr}/month, {len(group)} charges every ~{avg_interval:.1f} days) "
                        "and is excluded from cancellation recommendations."
                    ),
                }
            )
        else:
            subscriptions.append(
                {
                    **base_record,
                    "payment_type": "discretionary_subscription",
                    "detection_reason": (
                        f"Identified as a recurring discretionary subscription: {len(group)} charges for "
                        f"'{display_merchant}' averaging {monthly_cost:,.2f} {active_curr} every {avg_interval:.1f} days "
                        f"({round(consistency_ratio * 100)}% of intervals within {min_interval_days}-{max_interval_days} days)."
                    ),
                    "savings_tip": (
                        f"Canceling or pausing '{display_merchant}' would save {monthly_cost:,.2f} {active_curr}/month "
                        f"({annual_cost:,.2f} {active_curr}/year)"
                    ),
                }
            )

    subscriptions.sort(key=lambda s: s["estimated_monthly_cost"], reverse=True)
    essential_bills.sort(key=lambda s: s["estimated_monthly_cost"], reverse=True)
    return subscriptions, essential_bills


def detect_recurring_subscriptions(
    df: pd.DataFrame,
    currency: str | None = None,
    min_occurrences: int = 3,
    min_interval_days: int = 20,
    max_interval_days: int = 40,
    max_amount_cv: float = 0.15,
    min_interval_consistency: float = 0.60,
    max_interval_cv: float = 0.35,
) -> list[dict[str, Any]]:
    """Detect recurring monthly discretionary subscriptions eligible for cancellation review.

    Excludes essential fixed bills (Rent, Utilities, Education, Health, Healthcare, Fees).
    """
    subscriptions, _ = _find_recurring_payments(
        df,
        currency=currency,
        min_occurrences=min_occurrences,
        min_interval_days=min_interval_days,
        max_interval_days=max_interval_days,
        max_amount_cv=max_amount_cv,
        min_interval_consistency=min_interval_consistency,
        max_interval_cv=max_interval_cv,
    )
    return subscriptions


def detect_recurring_fixed_bills(
    df: pd.DataFrame,
    currency: str | None = None,
    min_occurrences: int = 3,
    min_interval_days: int = 20,
    max_interval_days: int = 40,
    max_amount_cv: float = 0.15,
    min_interval_consistency: float = 0.60,
    max_interval_cv: float = 0.35,
) -> list[dict[str, Any]]:
    """Detect recurring monthly essential fixed bills (Rent, Utilities, Education, Health, Fees)."""
    _, essential_bills = _find_recurring_payments(
        df,
        currency=currency,
        min_occurrences=min_occurrences,
        min_interval_days=min_interval_days,
        max_interval_days=max_interval_days,
        max_amount_cv=max_amount_cv,
        min_interval_consistency=min_interval_consistency,
        max_interval_cv=max_interval_cv,
    )
    return essential_bills


def calculate_savings_recommendations(
    df: pd.DataFrame,
    target_rate: float = DEFAULT_TARGET_SAVINGS_RATE,
    month: str | None = None,
    currency: str | None = None,
) -> dict[str, Any]:
    """Unified savings engine entry point combining gap analysis, spending cuts, and subscriptions.

    Args:
        df: Input transactions DataFrame.
        target_rate: Target savings rate (default 0.20 for 20%).
        month: Optional month filter ('YYYY-MM').
        currency: Optional currency code.

    Returns:
        dict containing gap analysis, ranked discretionary cuts, cancelable subscriptions,
        and tracked essential recurring bills.
    """
    validated_rate = _validate_target_rate(target_rate)
    clean_df, _ = prepare_transactions(df, currency=currency, month=month)
    num_months = 1 if month else _count_active_months(clean_df)

    gap_info = analyze_savings_gap(
        df, target_rate=validated_rate, month=month, currency=currency
    )
    cuts, potential_savings = rank_discretionary_cuts(
        df, target_rate=validated_rate, month=month, currency=currency
    )
    subscriptions, essential_bills = _find_recurring_payments(df, currency=currency)

    total_sub_monthly = round(
        sum(s["estimated_monthly_cost"] for s in subscriptions), 2
    )
    shortfall = float(gap_info["savings_shortfall"])
    monthly_shortfall = shortfall / num_months

    if monthly_shortfall > 0:
        shortfall_covered_pct = round((potential_savings / monthly_shortfall) * 100.0, 2)
    else:
        shortfall_covered_pct = 100.0

    # Prevent double-counting subscriptions that already sit inside discretionary category cuts
    cut_rate_by_cat = {
        c["category"].strip().lower(): float(c["recommended_cut_percentage"]) / 100.0
        for c in cuts
    }
    double_counting_avoided = 0.0
    incremental_sub_savings = 0.0
    for sub in subscriptions:
        sub_monthly = float(sub["estimated_monthly_cost"])
        overlap_rate = cut_rate_by_cat.get(sub["category"].strip().lower(), 0.0)
        overlap_amt = sub_monthly * overlap_rate
        double_counting_avoided += overlap_amt
        incremental_sub_savings += sub_monthly - overlap_amt

    double_counting_avoided = round(double_counting_avoided, 2)
    combined_unique_monthly_savings = round(
        potential_savings + incremental_sub_savings, 2
    )

    curr = gap_info["currency"]
    if gap_info["meets_target"]:
        target_msg = (
            f"Your current savings rate ({gap_info['current_savings_rate_pct']:.2f}%) already meets "
            f"the {validated_rate * 100:.0f}% target, so light optional cuts (5.0%) are suggested."
        )
    else:
        target_msg = (
            f"Your current savings rate is {gap_info['current_savings_rate_pct']:.2f}% versus the "
            f"{validated_rate * 100:.0f}% target (monthly shortfall: {monthly_shortfall:,.2f} {curr}), "
            "which scales discretionary cut recommendations accordingly."
        )

    cuts_msg = (
        f"Top discretionary cut is {cuts[0]['category']} (-{cuts[0]['recommended_cut_percentage']:.1f}% = "
        f"{cuts[0]['potential_monthly_saving']:,.2f} {curr}/month); total discretionary cuts save "
        f"{potential_savings:,.2f} {curr}/month."
        if cuts
        else "No discretionary spending categories are available for spending cuts."
    )
    subs_msg = (
        f"Detected {len(subscriptions)} cancelable discretionary subscription(s) totaling "
        f"{total_sub_monthly:,.2f} {curr}/month; avoiding {double_counting_avoided:,.2f} {curr}/month "
        f"of overlap with discretionary cuts yields {combined_unique_monthly_savings:,.2f} {curr}/month "
        "in non-overlapping monthly savings."
        if subscriptions
        else "No cancelable discretionary subscriptions were detected."
    )
    fixed_msg = (
        f" {len(essential_bills)} essential recurring bill(s) (such as Rent/Utilities) were tracked "
        "separately and excluded from cancellation recommendations."
        if essential_bills
        else ""
    )

    return {
        "savings_summary": gap_info,
        "discretionary_cuts": cuts,
        "total_potential_monthly_savings": potential_savings,
        "shortfall_covered_percentage": shortfall_covered_pct,
        "recurring_subscriptions": subscriptions,
        "recurring_fixed_bills": essential_bills,
        "total_subscription_monthly_spend": total_sub_monthly,
        "savings_plan": {
            "discretionary_cut_monthly_savings": potential_savings,
            "subscription_cancellation_monthly_savings": total_sub_monthly,
            "double_counting_avoided_amount": double_counting_avoided,
            "combined_unique_monthly_savings": combined_unique_monthly_savings,
        },
        "explanation": f"{target_msg} {cuts_msg} {subs_msg}{fixed_msg}".strip(),
        "currency": curr,
    }

