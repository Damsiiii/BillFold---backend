"""
Analytics Engine for Personal Finance Recommendation System.

Provides pure functions to calculate financial analytics from transaction DataFrames:
- Overall summary (income, expenses, net savings, savings rate)
- Monthly summaries (income, expenses, net per month)
- Category-wise spending breakdown (total, count, average, % share for expenses)

Rules:
- Pure functions: takes a pandas DataFrame, returns a plain Python dict.
- No database or LLM calls.
- All numbers computed in code.
- Contract enforcement: excludes 'transfer' transactions from income/expense metrics.
- Edge case handling: empty data, 1 month of history, missing category -> 'Uncategorized',
  zero income (no divide-by-zero), mixed currencies.
"""

import os
import re
from typing import Any
import numpy as np
import pandas as pd

VALID_TRANSACTION_TYPES = {"income", "expense", "transfer", "unknown", "refund"}
REFUND_DESCRIPTION_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:refund|refunded|reversal|reversed|chargeback)(?![a-z0-9])",
    re.IGNORECASE,
)


def load_transactions(csv_path: str = "data/mock_transactions.csv") -> pd.DataFrame:
    """Load transactions DataFrame from CSV file.

    Central data loader helper function designed to be swapped later
    for Thamindu's database function get_transactions().

    Args:
        csv_path: Path to transactions CSV file.

    Returns:
        pd.DataFrame containing transactions.
    """
    if not os.path.exists(csv_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        alt_path = os.path.join(base_dir, "data", "mock_transactions.csv")
        if os.path.exists(alt_path):
            csv_path = alt_path
        else:
            from data.generate_mock_data import save_mock_data
            return save_mock_data(csv_path)

    return pd.read_csv(csv_path)


def _ensure_optional_columns(clean_df: pd.DataFrame) -> None:
    """Ensure optional schema columns exist and have safe non-null defaults."""
    if "transaction_id" in clean_df.columns:
        raw_ids = clean_df["transaction_id"]
        missing_id_mask = raw_ids.isna() | (raw_ids.astype(str).str.strip() == "")
        if missing_id_mask.any():
            fallback_ids = pd.Series(
                [f"TXN-{i + 1}" for i in range(len(clean_df))],
                index=clean_df.index,
            )
            clean_df["transaction_id"] = raw_ids.where(~missing_id_mask, fallback_ids).astype(str)
        else:
            clean_df["transaction_id"] = raw_ids.astype(str)
    else:
        clean_df["transaction_id"] = [f"TXN-{i + 1}" for i in range(len(clean_df))]

    if "description" in clean_df.columns:
        clean_df["description"] = (
            clean_df["description"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
        )
    else:
        clean_df["description"] = "Unknown"

    if "source_dataset" in clean_df.columns:
        clean_df["source_dataset"] = (
            clean_df["source_dataset"]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "nan": "unknown", "None": "unknown"})
        )
    else:
        clean_df["source_dataset"] = "unknown"


def _normalize_transaction_types(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize transaction types and reclassify refund/reversal credits as 'refund'."""
    if "transaction_type" in clean_df.columns:
        normalized = (
            clean_df["transaction_type"].fillna("unknown").astype(str).str.strip().str.lower()
        )
        normalized = normalized.replace(
            {"debit": "expense", "credit": "income", "reversal": "refund"}
        )
    else:
        normalized = pd.Series("unknown", index=clean_df.index, dtype=str)

    clean_df["transaction_type"] = normalized
    clean_df = clean_df[clean_df["transaction_type"].isin(VALID_TRANSACTION_TYPES)].copy()

    # Upstream parsers currently tag refunds/reversals as 'credit' -> 'income'.
    # Reclassify clear refund/reversal descriptions so they offset expenses instead of inflating income.
    if not clean_df.empty:
        refund_desc_mask = clean_df["description"].str.contains(
            REFUND_DESCRIPTION_PATTERN, na=False
        )
        income_refund_mask = (clean_df["transaction_type"] == "income") & refund_desc_mask
        clean_df.loc[income_refund_mask, "transaction_type"] = "refund"

    return clean_df


def _resolve_currency(
    clean_df: pd.DataFrame, requested_currency: str | None = None
) -> tuple[pd.DataFrame, str]:
    """Normalize currencies and filter to a single active currency without combining currencies."""
    if "currency" in clean_df.columns:
        clean_df["currency"] = (
            clean_df["currency"]
            .fillna("UNKNOWN")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"": "UNKNOWN", "NAN": "UNKNOWN", "NONE": "UNKNOWN"})
        )
    else:
        clean_df["currency"] = "UNKNOWN"

    if requested_currency:
        active_curr = requested_currency.upper().strip()
        return clean_df[clean_df["currency"] == active_curr], active_curr

    counts = clean_df["currency"].value_counts()
    unique_currencies = list(counts.index)
    if not unique_currencies:
        return clean_df, "LKR"

    if len(unique_currencies) == 1:
        active_curr = str(unique_currencies[0])
        return clean_df, active_curr

    # Mixed currencies: never combine amounts across currencies.
    # Prefer LKR when present (backward-compatible default), otherwise choose the
    # most frequent known currency (tie-breaking alphabetically) before UNKNOWN.
    known_currencies = [c for c in unique_currencies if c != "UNKNOWN"]
    if "LKR" in known_currencies:
        active_curr = "LKR"
    elif known_currencies:
        active_curr = sorted(
            known_currencies, key=lambda code: (-int(counts[code]), str(code))
        )[0]
    else:
        active_curr = "UNKNOWN"

    return clean_df[clean_df["currency"] == active_curr], active_curr


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse transaction dates safely across mixed valid date formats."""
    return pd.to_datetime(series, format="mixed", errors="coerce")


def prepare_transactions(
    df: pd.DataFrame,
    currency: str | None = None,
    month: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Clean and filter transaction DataFrame adhering to the system contract.

    Args:
        df: Raw transactions DataFrame.
        currency: Optional ISO currency code filter.
        month: Optional filter by month in 'YYYY-MM' format.
        start_date: Optional filter for transaction_date >= start_date ('YYYY-MM-DD').
        end_date: Optional filter for transaction_date <= end_date ('YYYY-MM-DD').

    Returns:
        tuple[pd.DataFrame, str]: Cleaned DataFrame and active currency string.
    """
    if df is None or df.empty:
        active_curr = currency.upper().strip() if currency else "LKR"
        empty_df = pd.DataFrame(
            columns=[
                "transaction_id",
                "transaction_date",
                "description",
                "amount",
                "currency",
                "transaction_type",
                "category",
                "source_dataset",
                "year_month",
            ]
        )
        return empty_df, active_curr

    # Work on a copy to ensure function purity
    clean_df = df.copy()

    # 1. Ensure optional columns exist with safe defaults
    _ensure_optional_columns(clean_df)

    # 2. Standardize category: treat missing / null / blank as 'Uncategorized'
    if "category" in clean_df.columns:
        clean_df["category"] = (
            clean_df["category"]
            .fillna("Uncategorized")
            .astype(str)
            .str.strip()
            .replace(
                {
                    "": "Uncategorized",
                    "nan": "Uncategorized",
                    "None": "Uncategorized",
                    "Unknown": "Uncategorized",
                    "unknown": "Uncategorized",
                }
            )
        )
    else:
        clean_df["category"] = "Uncategorized"

    # 3. Standardize transaction_type (income | expense | transfer | unknown | refund)
    clean_df = _normalize_transaction_types(clean_df)

    # 4. Reject malformed, non-finite, zero, and negative amounts instead of
    # turning them into zero or silently reversing their financial meaning.
    if "amount" in clean_df.columns:
        numeric_amount = pd.to_numeric(clean_df["amount"], errors="coerce")
        valid_amount = np.isfinite(numeric_amount) & (numeric_amount > 0)
        clean_df = clean_df.loc[valid_amount].copy()
        clean_df["amount"] = numeric_amount.loc[valid_amount].astype(float)
    else:
        clean_df = clean_df.iloc[0:0].copy()
        clean_df["amount"] = pd.Series(dtype=float)

    # 5. Standardize transaction_date (ISO YYYY-MM-DD) across mixed valid formats
    if "transaction_date" in clean_df.columns:
        parsed_dates = _parse_dates(clean_df["transaction_date"])
        valid_dates = parsed_dates.notna()
        clean_df = clean_df.loc[valid_dates].copy()
        parsed_dates = parsed_dates.loc[valid_dates]
        clean_df["year_month"] = parsed_dates.dt.strftime("%Y-%m")
        clean_df["transaction_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    else:
        clean_df = clean_df.iloc[0:0].copy()
        clean_df["year_month"] = pd.Series(dtype=str)
        clean_df["transaction_date"] = pd.Series(dtype=str)

    # 6. Resolve currency without silently relabeling USD/EUR or combining currencies
    clean_df, active_curr = _resolve_currency(clean_df, currency)

    # 7. Apply optional date filters
    if month:
        clean_df = clean_df[clean_df["year_month"] == month]
    if start_date:
        clean_df = clean_df[clean_df["transaction_date"] >= start_date]
    if end_date:
        clean_df = clean_df[clean_df["transaction_date"] <= end_date]

    return clean_df.reset_index(drop=True), active_curr


def compute_financial_summary(
    df: pd.DataFrame,
    currency: str | None = None,
    month: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Compute overall financial summary: total income, expenses, net savings, and savings rate.

    Rule: Exclude 'transfer' transactions from all calculations.
    Rule: Zero income edge case -> savings rate is 0.0 (no divide-by-zero).

    Args:
        df: Transactions DataFrame.
        currency: Optional currency code.
        month: Optional month filter (YYYY-MM).
        start_date: Optional start date filter (YYYY-MM-DD).
        end_date: Optional end date filter (YYYY-MM-DD).

    Returns:
        dict with total_income, total_expenses, net_savings, savings_rate, savings_rate_percentage.
    """
    clean_df, active_curr = prepare_transactions(
        df, currency=currency, month=month, start_date=start_date, end_date=end_date
    )

    if clean_df.empty:
        return {
            "total_income": 0.0,
            "total_expenses": 0.0,
            "net_savings": 0.0,
            "savings_rate": 0.0,
            "savings_rate_percentage": 0.0,
            "currency": active_curr,
            "income_transaction_count": 0,
            "expense_transaction_count": 0,
            "total_transaction_count": 0,
        }

    # Contract Rule: Exclude transfer and unknown transactions; offset expenses by refunds
    income_mask = clean_df["transaction_type"] == "income"
    expense_mask = clean_df["transaction_type"] == "expense"
    refund_mask = clean_df["transaction_type"] == "refund"

    total_income = float(clean_df.loc[income_mask, "amount"].sum())
    gross_expenses = float(clean_df.loc[expense_mask, "amount"].sum())
    total_refunds = float(clean_df.loc[refund_mask, "amount"].sum())
    total_expenses = max(0.0, gross_expenses - total_refunds)
    net_savings = float(total_income - total_expenses)

    # Rule: Zero income edge case -> savings rate = 0.0 (no division by zero)
    if total_income > 0:
        savings_rate = float(net_savings / total_income)
    else:
        savings_rate = 0.0

    income_count = int(income_mask.sum())
    expense_count = int(expense_mask.sum())
    total_count = income_count + expense_count

    return {
        "total_income": round(total_income, 2),
        "total_expenses": round(total_expenses, 2),
        "net_savings": round(net_savings, 2),
        "savings_rate": round(savings_rate, 4),
        "savings_rate_percentage": round(savings_rate * 100, 2),
        "currency": active_curr,
        "income_transaction_count": income_count,
        "expense_transaction_count": expense_count,
        "total_transaction_count": total_count,
    }


def compute_monthly_summary(
    df: pd.DataFrame,
    currency: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Compute monthly breakdown of income, expenses, and net savings.

    Rule: Exclude 'transfer' and 'unknown' transactions from totals and counts.
    Rule: Handles single month and multi-month history properly.

    Args:
        df: Transactions DataFrame.
        currency: Optional currency code.
        start_date: Optional start date filter.
        end_date: Optional end date filter.

    Returns:
        list of dicts, each representing a month sorted chronologically.
    """
    clean_df, active_curr = prepare_transactions(
        df, currency=currency, start_date=start_date, end_date=end_date
    )

    if clean_df.empty:
        return []

    # Exclude transfers and unknown transactions consistently
    valid_df = clean_df[clean_df["transaction_type"].isin(["income", "expense"])]
    if valid_df.empty:
        return []

    refund_df = clean_df[clean_df["transaction_type"] == "refund"]
    all_months = sorted(valid_df["year_month"].unique())
    monthly_results = []

    for m in all_months:
        m_df = valid_df[valid_df["year_month"] == m]
        m_income = float(m_df.loc[m_df["transaction_type"] == "income", "amount"].sum())
        m_gross_expense = float(
            m_df.loc[m_df["transaction_type"] == "expense", "amount"].sum()
        )
        m_refund = (
            float(refund_df.loc[refund_df["year_month"] == m, "amount"].sum())
            if not refund_df.empty
            else 0.0
        )
        m_expense = max(0.0, m_gross_expense - m_refund)
        m_net = float(m_income - m_expense)

        m_savings_rate = float(m_net / m_income) if m_income > 0 else 0.0

        monthly_results.append(
            {
                "month": str(m),
                "income": round(m_income, 2),
                "expenses": round(m_expense, 2),
                "net": round(m_net, 2),
                "savings_rate": round(m_savings_rate, 4),
                "savings_rate_percentage": round(m_savings_rate * 100, 2),
                "transaction_count": int(len(m_df)),
                "currency": active_curr,
            }
        )

    return monthly_results


def compute_category_spending(
    df: pd.DataFrame,
    currency: str | None = None,
    month: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Compute category-wise spending breakdown for expense transactions only.

    Metrics per category:
    - total: Net amount spent in category (expenses minus category-matched refunds)
    - count: Number of expense transactions in category
    - average: Average net expense per transaction in category
    - percentage_share: % of total net category expenses

    Rule: Expenses only (exclude income, transfer, unknown); subtract matched refunds.
    Rule: Missing categories are grouped under 'Uncategorized'.

    Args:
        df: Transactions DataFrame.
        currency: Optional currency filter.
        month: Optional month filter (YYYY-MM).
        start_date: Optional start date filter.
        end_date: Optional end date filter.

    Returns:
        list of dicts sorted descending by total spending amount.
    """
    clean_df, active_curr = prepare_transactions(
        df, currency=currency, month=month, start_date=start_date, end_date=end_date
    )

    if clean_df.empty:
        return []

    # Filter for expenses only
    expenses_df = clean_df[clean_df["transaction_type"] == "expense"]
    if expenses_df.empty:
        return []

    refund_df = clean_df[clean_df["transaction_type"] == "refund"]
    refunds_by_cat = (
        refund_df.groupby("category")["amount"].sum().to_dict()
        if not refund_df.empty
        else {}
    )

    # Group by category
    grouped = (
        expenses_df.groupby("category")
        .agg(
            total_amount=("amount", "sum"),
            transaction_count=("amount", "count"),
        )
        .reset_index()
    )

    adjusted_rows = []
    for _, row in grouped.iterrows():
        cat_name = str(row["category"])
        gross_total = float(row["total_amount"])
        cat_count = int(row["transaction_count"])
        net_total = max(0.0, gross_total - float(refunds_by_cat.get(cat_name, 0.0)))
        if net_total > 0:
            adjusted_rows.append(
                {
                    "category": cat_name,
                    "total_amount": net_total,
                    "transaction_count": cat_count,
                    "average_amount": net_total / cat_count,
                }
            )

    if not adjusted_rows:
        return []

    adjusted_rows.sort(key=lambda item: item["total_amount"], reverse=True)
    total_expense_sum = float(sum(item["total_amount"] for item in adjusted_rows))

    category_results = []
    for item in adjusted_rows:
        cat_total = item["total_amount"]
        pct_share = (cat_total / total_expense_sum * 100.0) if total_expense_sum > 0 else 0.0

        category_results.append(
            {
                "category": item["category"],
                "total_amount": round(cat_total, 2),
                "transaction_count": item["transaction_count"],
                "average_amount": round(item["average_amount"], 2),
                "percentage_share": round(pct_share, 2),
                "currency": active_curr,
            }
        )

    return category_results


def _compute_category_month_deltas(
    clean_df: pd.DataFrame, prev_month: str, latest_month: str
) -> list[dict[str, Any]]:
    """Compute category-level expense changes between two months from actual transactions."""
    expenses = clean_df[clean_df["transaction_type"] == "expense"]
    if expenses.empty:
        return []

    prev_map = (
        expenses[expenses["year_month"] == prev_month]
        .groupby("category")["amount"]
        .sum()
        .to_dict()
    )
    latest_map = (
        expenses[expenses["year_month"] == latest_month]
        .groupby("category")["amount"]
        .sum()
        .to_dict()
    )
    all_cats = sorted(set(prev_map.keys()).union(latest_map.keys()))
    deltas = []
    for cat in all_cats:
        prev_val = float(prev_map.get(cat, 0.0))
        latest_val = float(latest_map.get(cat, 0.0))
        diff = latest_val - prev_val
        deltas.append(
            {
                "category": str(cat),
                "previous_amount": round(prev_val, 2),
                "latest_amount": round(latest_val, 2),
                "change_amount": round(diff, 2),
            }
        )
    deltas.sort(key=lambda item: item["change_amount"], reverse=True)
    return deltas


def generate_analytics_explanations(
    clean_df: pd.DataFrame,
    summary: dict[str, Any],
    monthly_summary: list[dict[str, Any]],
    category_spending: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build grounded plain-English explanations from computed analytics values."""
    curr = str(summary.get("currency", "LKR"))
    total_income = float(summary.get("total_income", 0.0))
    total_expenses = float(summary.get("total_expenses", 0.0))
    net_savings = float(summary.get("net_savings", 0.0))
    savings_rate_pct = float(summary.get("savings_rate_percentage", 0.0))

    if clean_df.empty or (
        summary.get("total_transaction_count", 0) == 0 and not monthly_summary
    ):
        msg = "No valid income or expense transactions are available to generate analytics explanations."
        return {
            "history_status": "no_data",
            "summary": msg,
            "monthly_spending_change": msg,
            "highest_spending_categories": "No expense transactions recorded.",
            "income_vs_expense": msg,
            "net_savings_change": msg,
            "spending_patterns": ["No transaction history available."],
            "top_category_drivers": [],
        }

    # Highest-spending categories explanation
    if category_spending:
        top_cat = category_spending[0]
        cat_msg = (
            f"Highest-spending category is {top_cat['category']} "
            f"({top_cat['total_amount']:,.2f} {curr}, {top_cat['percentage_share']:.2f}% of expenses across "
            f"{top_cat['transaction_count']} transaction(s))."
        )
        if len(category_spending) > 1:
            second = category_spending[1]
            cat_msg += (
                f" Second highest is {second['category']} "
                f"({second['total_amount']:,.2f} {curr}, {second['percentage_share']:.2f}%)."
            )
    else:
        cat_msg = "No expense transactions were recorded in the selected period."

    # Overall income vs expense
    if total_income > total_expenses:
        inc_exp_msg = (
            f"Total income ({total_income:,.2f} {curr}) exceeded total expenses "
            f"({total_expenses:,.2f} {curr}) by {net_savings:,.2f} {curr} "
            f"(savings rate: {savings_rate_pct:.2f}%)."
        )
    elif total_expenses > total_income:
        deficit = abs(net_savings)
        inc_exp_msg = (
            f"Total expenses ({total_expenses:,.2f} {curr}) exceeded total income "
            f"({total_income:,.2f} {curr}) by {deficit:,.2f} {curr} "
            f"(savings rate: {savings_rate_pct:.2f}%)."
        )
    else:
        inc_exp_msg = (
            f"Total income and total expenses were equal at {total_income:,.2f} {curr} "
            f"(net savings: 0.00 {curr})."
        )

    # Multi-month comparison vs insufficient history
    if len(monthly_summary) < 2:
        history_status = "insufficient_history"
        only_month = monthly_summary[0]["month"] if monthly_summary else "selected period"
        monthly_msg = (
            f"Insufficient historical data: only 1 month ({only_month}) is available, "
            "so month-over-month spending changes cannot be calculated."
        )
        net_change_msg = (
            f"Net savings for {only_month} is {net_savings:,.2f} {curr} "
            "(at least 2 months are needed to compare net savings changes)."
        )
        top_drivers: list[dict[str, Any]] = []
        patterns = [
            f"Only 1 month ({only_month}) of data is present; trend comparisons require at least 2 months."
        ]
        if category_spending:
            patterns.append(
                f"{category_spending[0]['category']} accounts for {category_spending[0]['percentage_share']:.2f}% of expenses."
            )
    else:
        history_status = "sufficient"
        prev_m = monthly_summary[-2]
        latest_m = monthly_summary[-1]
        exp_diff = float(latest_m["expenses"]) - float(prev_m["expenses"])
        exp_pct = (
            (exp_diff / float(prev_m["expenses"]) * 100.0)
            if float(prev_m["expenses"]) > 0
            else 0.0
        )
        direction = (
            "increased" if exp_diff > 0 else ("decreased" if exp_diff < 0 else "remained unchanged")
        )
        monthly_msg = (
            f"Monthly expenses {direction} from {prev_m['expenses']:,.2f} {curr} in {prev_m['month']} "
            f"to {latest_m['expenses']:,.2f} {curr} in {latest_m['month']} "
            f"({exp_diff:+,.2f} {curr}, {exp_pct:+.1f}%)."
        )

        cat_deltas = _compute_category_month_deltas(
            clean_df, prev_m["month"], latest_m["month"]
        )
        increases = [d for d in cat_deltas if d["change_amount"] > 0]
        decreases = sorted(
            [d for d in cat_deltas if d["change_amount"] < 0],
            key=lambda d: d["change_amount"],
        )
        top_drivers = increases[:3]

        if increases:
            driver_parts = [
                f"{d['category']} ({d['change_amount']:+,.2f} {curr})"
                for d in increases[:2]
            ]
            monthly_msg += f" Largest category spending increase(s): {', '.join(driver_parts)}."
        if decreases and exp_diff < 0:
            drop_parts = [
                f"{d['category']} ({d['change_amount']:+,.2f} {curr})"
                for d in decreases[:2]
            ]
            monthly_msg += f" Largest category decrease(s): {', '.join(drop_parts)}."

        inc_diff = float(latest_m["income"]) - float(prev_m["income"])
        inc_exp_msg += (
            f" From {prev_m['month']} to {latest_m['month']}, income changed by "
            f"{inc_diff:+,.2f} {curr} while expenses changed by {exp_diff:+,.2f} {curr}."
        )

        net_diff = float(latest_m["net"]) - float(prev_m["net"])
        net_dir = "improved" if net_diff > 0 else ("declined" if net_diff < 0 else "stayed flat")
        net_change_msg = (
            f"Net savings {net_dir} from {prev_m['net']:,.2f} {curr} in {prev_m['month']} "
            f"to {latest_m['net']:,.2f} {curr} in {latest_m['month']} ({net_diff:+,.2f} {curr})."
        )

        deficit_months = [m["month"] for m in monthly_summary if float(m["net"]) < 0]
        patterns = [
            f"Analyzed {len(monthly_summary)} months ({monthly_summary[0]['month']} to {monthly_summary[-1]['month']})."
        ]
        if category_spending:
            patterns.append(
                f"Top spending category {category_spending[0]['category']} represents "
                f"{category_spending[0]['percentage_share']:.2f}% of total expenses."
            )
        if deficit_months:
            patterns.append(
                f"Expenses exceeded income in {len(deficit_months)} month(s): {', '.join(deficit_months)}."
            )
        else:
            patterns.append("Income covered expenses in every analyzed month.")

    return {
        "history_status": history_status,
        "summary": f"{inc_exp_msg} {cat_msg}".strip(),
        "monthly_spending_change": monthly_msg,
        "highest_spending_categories": cat_msg,
        "income_vs_expense": inc_exp_msg,
        "net_savings_change": net_change_msg,
        "spending_patterns": patterns,
        "top_category_drivers": top_drivers,
    }


def calculate_analytics(
    df: pd.DataFrame,
    currency: str | None = None,
    month: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Execute the full analytics engine pipeline and return a structured dictionary.

    Pure function combining summary, monthly breakdown, category spending, and explanations.

    Args:
        df: Input transactions DataFrame.
        currency: Optional currency code.
        month: Optional month filter ('YYYY-MM').
        start_date: Optional start date filter ('YYYY-MM-DD').
        end_date: Optional end date filter ('YYYY-MM-DD').

    Returns:
        dict containing:
        - summary: Overall metrics (total_income, total_expenses, net_savings, savings_rate)
        - monthly_summary: Month-by-month trajectory
        - category_spending: Category-wise breakdown (expenses only)
        - explanations: Grounded explanations based on actual transaction values
        - metadata: Active currency, record counts, active filters
    """
    clean_df, _ = prepare_transactions(
        df, currency=currency, month=month, start_date=start_date, end_date=end_date
    )
    summary = compute_financial_summary(
        df, currency=currency, month=month, start_date=start_date, end_date=end_date
    )
    monthly = compute_monthly_summary(
        df, currency=currency, start_date=start_date, end_date=end_date
    )
    categories = compute_category_spending(
        df, currency=currency, month=month, start_date=start_date, end_date=end_date
    )
    explanations = generate_analytics_explanations(
        clean_df, summary, monthly, categories
    )

    return {
        "summary": summary,
        "monthly_summary": monthly,
        "category_spending": categories,
        "explanations": explanations,
        "metadata": {
            "currency": summary.get("currency", "LKR"),
            "filter_month": month,
            "filter_start_date": start_date,
            "filter_end_date": end_date,
            "total_records_analyzed": summary.get("total_transaction_count", 0),
        },
    }
