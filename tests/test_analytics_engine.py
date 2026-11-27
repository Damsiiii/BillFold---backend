"""
Unit tests for the Financial Analytics Engine (app/services/analytics_engine.py)
and Mock Data Generator (data/generate_mock_data.py).
"""

import pandas as pd
import pytest
from app.services.analytics_engine import (
    calculate_analytics,
    compute_category_spending,
    compute_financial_summary,
    compute_monthly_summary,
    prepare_transactions,
)
from data.generate_mock_data import generate_mock_transactions


@pytest.fixture
def mock_df() -> pd.DataFrame:
    """Fixture providing 6 months of generated mock transactions."""
    return generate_mock_transactions(seed=42)


# ==============================================================================
# Mock Data Contract & Planted Problems Tests
# ==============================================================================

def test_mock_data_contract(mock_df: pd.DataFrame):
    """Verify that generated mock data strictly conforms to the transaction contract."""
    required_cols = [
        "transaction_id",
        "transaction_date",
        "description",
        "amount",
        "currency",
        "transaction_type",
        "category",
        "source_dataset",
    ]
    for col in required_cols:
        assert col in mock_df.columns, f"Missing required contract column: {col}"

    assert len(mock_df) > 0
    # Amount must always be positive
    assert (mock_df["amount"] > 0).all(), "Found non-positive amounts"
    # Currency should default to LKR
    assert (mock_df["currency"] == "LKR").all()
    # Transaction types should only be income, expense, transfer, unknown
    valid_types = {"income", "expense", "transfer", "unknown"}
    assert set(mock_df["transaction_type"].unique()).issubset(valid_types)


def test_mock_data_planted_problems(mock_df: pd.DataFrame):
    """Verify that all four required planted anomalies and problems are present in mock data."""
    # 1. Overspent category: Shopping in 2026-10 should be substantially higher than average
    shopping_df = mock_df[(mock_df["category"] == "Shopping") & (mock_df["transaction_type"] == "expense")].copy()
    shopping_df["month"] = shopping_df["transaction_date"].str.slice(0, 7)
    monthly_shopping = shopping_df.groupby("month")["amount"].sum()
    assert "2026-10" in monthly_shopping.index
    assert monthly_shopping["2026-10"] > 100000.0, "Planted October shopping overspending not found"
    earlier_mean = monthly_shopping.drop("2026-10").mean()
    assert monthly_shopping["2026-10"] > (2 * earlier_mean), "October shopping not significantly overspent"

    # 2. Very large transaction: Single transaction > 400,000 LKR
    large_txns = mock_df[mock_df["amount"] >= 400000.0]
    assert len(large_txns) == 1, "Planted very large transaction not found or multiple found"
    assert "SriLankan Airlines" in large_txns.iloc[0]["description"]
    assert large_txns.iloc[0]["category"] == "Transport"

    # 3. Duplicate charge: Same merchant and amount within 2 days
    dinner_txns = mock_df[mock_df["description"] == "Ministry of Crab Seafood Dinner"]
    assert len(dinner_txns) == 2, "Duplicate charges not found"
    dates = pd.to_datetime(dinner_txns["transaction_date"]).sort_values()
    diff_days = (dates.iloc[1] - dates.iloc[0]).days
    assert diff_days <= 2, f"Planted duplicate charges are {diff_days} days apart (expected <= 2)"
    assert dinner_txns.iloc[0]["amount"] == dinner_txns.iloc[1]["amount"]

    # 4. Recurring monthly subscription: Netflix across all 6 months
    sub_txns = mock_df[mock_df["description"] == "Netflix Monthly Subscription"]
    assert len(sub_txns) == 6, f"Expected 6 monthly subscription entries, got {len(sub_txns)}"
    assert sub_txns["amount"].nunique() == 1
    assert sub_txns.iloc[0]["amount"] == 2200.00


# ==============================================================================
# Analytics Engine Mathematical & Core Functionality Tests
# ==============================================================================

def test_financial_summary_calculation(mock_df: pd.DataFrame):
    """Test overall income, expenses, net savings, and savings rate calculations."""
    summary = compute_financial_summary(mock_df)

    assert summary["total_income"] > 0
    assert summary["total_expenses"] > 0
    # Mathematical identities
    expected_net = round(summary["total_income"] - summary["total_expenses"], 2)
    assert summary["net_savings"] == expected_net

    expected_rate = round(expected_net / summary["total_income"], 4)
    assert summary["savings_rate"] == expected_rate
    assert summary["savings_rate_percentage"] == round(expected_rate * 100, 2)

    # Exclude transfers check: ensure transfer amounts are not added to income or expenses
    transfer_amount = mock_df[mock_df["transaction_type"] == "transfer"]["amount"].sum()
    raw_income = mock_df[mock_df["transaction_type"] == "income"]["amount"].sum()
    raw_expense = mock_df[mock_df["transaction_type"] == "expense"]["amount"].sum()

    assert summary["total_income"] == round(raw_income, 2)
    assert summary["total_expenses"] == round(raw_expense, 2)
    assert summary["total_income"] != round(raw_income + transfer_amount, 2)


def test_monthly_summary(mock_df: pd.DataFrame):
    """Test monthly summary aggregation."""
    monthly = compute_monthly_summary(mock_df)

    assert len(monthly) == 6  # 6 months of data
    # Check chronological ordering
    months = [item["month"] for item in monthly]
    assert months == sorted(months)
    assert months[0] == "2026-05"
    assert months[-1] == "2026-10"

    for entry in monthly:
        assert "month" in entry
        assert "income" in entry
        assert "expenses" in entry
        assert "net" in entry
        assert "savings_rate" in entry
        assert entry["net"] == round(entry["income"] - entry["expenses"], 2)


def test_category_spending_breakdown(mock_df: pd.DataFrame):
    """Test category spending breakdown for expenses only."""
    categories = compute_category_spending(mock_df)

    assert len(categories) > 0
    # Must be sorted descending by total_amount
    amounts = [c["total_amount"] for c in categories]
    assert amounts == sorted(amounts, reverse=True)

    # Percentage shares must sum to ~100%
    total_pct = sum(c["percentage_share"] for c in categories)
    assert pytest.approx(total_pct, rel=1e-2) == 100.0

    # Ensure each item has required metrics
    for cat in categories:
        assert cat["total_amount"] > 0
        assert cat["transaction_count"] > 0
        assert cat["average_amount"] == round(cat["total_amount"] / cat["transaction_count"], 2)
        assert 0.0 <= cat["percentage_share"] <= 100.0

    # Ensure "Salary" (income) or "Transfer" are not in category spending
    cat_names = [c["category"] for c in categories]
    assert "Salary" not in cat_names
    assert "Transfer" not in cat_names


# ==============================================================================
# Edge Cases Handling Tests
# ==============================================================================

def test_edge_case_empty_dataframe():
    """Empty DataFrame must return graceful zero-values and empty lists without error."""
    empty_df = pd.DataFrame()
    res = calculate_analytics(empty_df)

    assert res["summary"]["total_income"] == 0.0
    assert res["summary"]["total_expenses"] == 0.0
    assert res["summary"]["net_savings"] == 0.0
    assert res["summary"]["savings_rate"] == 0.0
    assert res["summary"]["savings_rate_percentage"] == 0.0
    assert res["monthly_summary"] == []
    assert res["category_spending"] == []


def test_edge_case_only_transfers():
    """DataFrame containing only transfer transactions must result in 0 income and 0 expenses."""
    transfer_df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-10",
                "description": "Pot transfer",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            }
        ]
    )
    summary = compute_financial_summary(transfer_df)
    assert summary["total_income"] == 0.0
    assert summary["total_expenses"] == 0.0
    assert summary["net_savings"] == 0.0
    assert summary["savings_rate"] == 0.0

    categories = compute_category_spending(transfer_df)
    assert categories == []


def test_edge_case_one_month_history():
    """Handles single month history gracefully."""
    single_month_df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-07-01",
                "description": "Salary",
                "amount": 200000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
                "source_dataset": "test",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-07-05",
                "description": "Groceries",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
        ]
    )
    monthly = compute_monthly_summary(single_month_df)
    assert len(monthly) == 1
    assert monthly[0]["month"] == "2026-07"
    assert monthly[0]["income"] == 200000.0
    assert monthly[0]["expenses"] == 50000.0
    assert monthly[0]["net"] == 150000.0
    assert monthly[0]["savings_rate"] == 0.75


def test_edge_case_zero_income_no_division_by_zero():
    """When income is zero, savings_rate must be 0.0 and not raise ZeroDivisionError."""
    expense_only_df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-08-01",
                "description": "Rent",
                "amount": 60000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Rent",
                "source_dataset": "test",
            }
        ]
    )
    summary = compute_financial_summary(expense_only_df)
    assert summary["total_income"] == 0.0
    assert summary["total_expenses"] == 60000.0
    assert summary["net_savings"] == -60000.0
    assert summary["savings_rate"] == 0.0
    assert summary["savings_rate_percentage"] == 0.0


def test_edge_case_missing_category_treated_as_uncategorized():
    """Transactions with missing/NaN/empty category must be categorized as 'Uncategorized'."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-09-01",
                "description": "Mystery Shop",
                "amount": 1500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": None,
                "source_dataset": "test",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-09-02",
                "description": "Cash Withdrawal",
                "amount": 2500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "",
                "source_dataset": "test",
            },
        ]
    )
    categories = compute_category_spending(df)
    assert len(categories) == 1
    assert categories[0]["category"] == "Uncategorized"
    assert categories[0]["total_amount"] == 4000.0
    assert categories[0]["transaction_count"] == 2


def test_edge_case_mixed_currency():
    """When mixed currencies exist, filter by target_currency or default to LKR."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-01",
                "description": "Local Income",
                "amount": 100000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
                "source_dataset": "test",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-05-02",
                "description": "Foreign Freelance",
                "amount": 500.0,
                "currency": "USD",
                "transaction_type": "income",
                "category": "Salary",
                "source_dataset": "test",
            },
        ]
    )
    # Default behavior: filters to LKR
    summary_default = compute_financial_summary(df)
    assert summary_default["currency"] == "LKR"
    assert summary_default["total_income"] == 100000.0

    # Explicit USD filter
    summary_usd = compute_financial_summary(df, currency="USD")
    assert summary_usd["currency"] == "USD"
    assert summary_usd["total_income"] == 500.0


def test_invalid_transactions_are_excluded_from_analytics_and_recommendations():
    from app.services.budget_engine import generate_suggested_budgets

    df = pd.DataFrame(
        [
            {
                "transaction_date": "2026-03-01",
                "description": "Salary",
                "amount": 200.0,
                "currency": "LKR",
                "transaction_type": "credit",
                "category": "Salary",
            },
            {
                "transaction_date": "2026-03-02",
                "description": "Groceries",
                "amount": 100.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_date": "2026-03-03",
                "description": "Negative stored amount",
                "amount": -900.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_date": "2026-03-04",
                "description": "Malformed amount",
                "amount": "not money",
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_date": "2026-03-05",
                "description": "Zero amount",
                "amount": 0.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_date": "not a date",
                "description": "Invalid date",
                "amount": 300.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_date": "2026-03-06",
                "description": "Invalid type",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "refund-ish",
                "category": "Shopping",
            },
        ]
    )

    summary = compute_financial_summary(df)
    categories = compute_category_spending(df)
    budgets = generate_suggested_budgets(df, target_month="2026-04")

    assert summary["total_income"] == 200.0
    assert summary["total_expenses"] == 100.0
    assert summary["net_savings"] == 100.0
    assert summary["savings_rate"] == 0.5
    assert summary["total_transaction_count"] == 2
    assert categories == [
        {
            "category": "Food",
            "total_amount": 100.0,
            "transaction_count": 1,
            "average_amount": 100.0,
            "percentage_share": 100.0,
            "currency": "LKR",
        }
    ]
    assert budgets["total_suggested_budget"] == 100.0
    assert [item["category"] for item in budgets["category_budgets"]] == ["Food"]


def test_filters_by_month_and_dates(mock_df: pd.DataFrame):
    """Test filtering by month, start_date, and end_date."""
    # Month filter
    june_summary = compute_financial_summary(mock_df, month="2026-06")
    assert june_summary["total_income"] == 275000.0

    # Date range filter
    range_summary = compute_financial_summary(
        mock_df, start_date="2026-06-01", end_date="2026-06-30"
    )
    assert range_summary["total_income"] == june_summary["total_income"]
    assert range_summary["total_expenses"] == june_summary["total_expenses"]


# ==============================================================================
# Phase 1 Verification Fixes Tests
# ==============================================================================

def test_monthly_summary_excludes_transfer_and_unknown_months_and_counts():
    """Monthly summary must exclude transfer/unknown rows from both totals and counts."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "M1",
                "transaction_date": "2026-05-01",
                "description": "Salary",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "M2",
                "transaction_date": "2026-05-05",
                "description": "Groceries",
                "amount": 10000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "M3",
                "transaction_date": "2026-05-10",
                "description": "Internal Transfer",
                "amount": 20000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
            },
            {
                "transaction_id": "M4",
                "transaction_date": "2026-05-11",
                "description": "Unclassified Row",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "unknown",
                "category": "Other",
            },
            # June only has transfer and unknown -> must not appear in monthly summary
            {
                "transaction_id": "M5",
                "transaction_date": "2026-06-01",
                "description": "June Transfer",
                "amount": 15000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
            },
            {
                "transaction_id": "M6",
                "transaction_date": "2026-06-02",
                "description": "June Unknown",
                "amount": 750.0,
                "currency": "LKR",
                "transaction_type": "unknown",
                "category": "Other",
            },
        ]
    )

    monthly = compute_monthly_summary(df)
    assert len(monthly) == 1
    assert monthly[0]["month"] == "2026-05"
    assert monthly[0]["income"] == 50000.0
    assert monthly[0]["expenses"] == 10000.0
    assert monthly[0]["net"] == 40000.0
    assert monthly[0]["transaction_count"] == 2


def test_financial_summary_total_transaction_count_consistency():
    """total_transaction_count must equal income_transaction_count + expense_transaction_count."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-01",
                "description": "Salary",
                "amount": 1000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-05-02",
                "description": "Food",
                "amount": 300.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "T3",
                "transaction_date": "2026-05-03",
                "description": "Transfer",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
            },
            {
                "transaction_id": "T4",
                "transaction_date": "2026-05-04",
                "description": "Unknown",
                "amount": 100.0,
                "currency": "LKR",
                "transaction_type": "unknown",
                "category": "Other",
            },
        ]
    )

    summary = compute_financial_summary(df)
    assert summary["income_transaction_count"] == 1
    assert summary["expense_transaction_count"] == 1
    assert summary["total_transaction_count"] == 2


def test_prepare_transactions_mixed_valid_date_formats():
    """Mixed valid date formats should all parse to ISO YYYY-MM-DD without dropping valid rows."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "D1",
                "transaction_date": "2026-05-01",
                "description": "ISO Date",
                "amount": 100.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "D2",
                "transaction_date": "15/05/2026",
                "description": "Slash Date",
                "amount": 200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "D3",
                "transaction_date": "03 Nov 2026",
                "description": "Text Month Date",
                "amount": 300.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "D4",
                "transaction_date": "not-a-date",
                "description": "Bad Date",
                "amount": 400.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )

    clean_df, _ = prepare_transactions(df)
    assert len(clean_df) == 3
    assert list(clean_df["transaction_date"]) == ["2026-05-01", "2026-05-15", "2026-11-03"]


def test_prepare_transactions_optional_columns_defaults():
    """Missing description, transaction_id, and source_dataset get safe defaults."""
    df = pd.DataFrame(
        [
            {
                "transaction_date": "2026-05-01",
                "amount": 1500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_date": "2026-05-02",
                "amount": 2500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )

    clean_df, _ = prepare_transactions(df)
    assert list(clean_df["transaction_id"]) == ["TXN-1", "TXN-2"]
    assert list(clean_df["description"]) == ["Unknown", "Unknown"]
    assert list(clean_df["source_dataset"]) == ["unknown", "unknown"]

    summary = compute_financial_summary(df)
    assert summary["total_expenses"] == 4000.0


def test_currency_selection_does_not_relabel_or_mix_non_lkr():
    """USD/EUR or missing-currency data must not be silently labeled LKR or mixed."""
    usd_only = pd.DataFrame(
        [
            {
                "transaction_id": "U1",
                "transaction_date": "2026-05-01",
                "description": "USD Salary",
                "amount": 2000.0,
                "currency": "USD",
                "transaction_type": "income",
                "category": "Salary",
            }
        ]
    )
    usd_summary = compute_financial_summary(usd_only)
    assert usd_summary["currency"] == "USD"
    assert usd_summary["total_income"] == 2000.0

    no_curr_col = pd.DataFrame(
        [
            {
                "transaction_id": "N1",
                "transaction_date": "2026-05-01",
                "description": "No Currency Col",
                "amount": 500.0,
                "transaction_type": "expense",
                "category": "Food",
            }
        ]
    )
    unknown_summary = compute_financial_summary(no_curr_col)
    assert unknown_summary["currency"] == "UNKNOWN"
    assert unknown_summary["total_expenses"] == 500.0

    mixed_non_lkr = pd.DataFrame(
        [
            {
                "transaction_id": "M1",
                "transaction_date": "2026-05-01",
                "description": "USD Income",
                "amount": 1000.0,
                "currency": "USD",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "M2",
                "transaction_date": "2026-05-02",
                "description": "USD Expense",
                "amount": 250.0,
                "currency": "USD",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "M3",
                "transaction_date": "2026-05-03",
                "description": "EUR Expense",
                "amount": 400.0,
                "currency": "EUR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
        ]
    )
    # Without currency filter, selects dominant known currency (USD) and never combines EUR
    dominant_summary = compute_financial_summary(mixed_non_lkr)
    assert dominant_summary["currency"] == "USD"
    assert dominant_summary["total_income"] == 1000.0
    assert dominant_summary["total_expenses"] == 250.0

    # With explicit EUR filter, selects EUR cleanly
    eur_summary = compute_financial_summary(mixed_non_lkr, currency="EUR")
    assert eur_summary["currency"] == "EUR"
    assert eur_summary["total_income"] == 0.0
    assert eur_summary["total_expenses"] == 400.0


def test_refund_and_reversal_handling():
    """Refunds/reversals offset expenses instead of inflating ordinary income."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "R1",
                "transaction_date": "2026-05-01",
                "description": "Monthly Salary",
                "amount": 10000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "R2",
                "transaction_date": "2026-05-02",
                "description": "Shoe Store Purchase",
                "amount": 2000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_id": "R3",
                "transaction_date": "2026-05-03",
                "description": "Shoe Store Refund",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Shopping",
            },
            {
                "transaction_id": "R4",
                "transaction_date": "2026-05-04",
                "description": "Card Charge Reversal",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "reversal",
                "category": "Shopping",
            },
        ]
    )

    summary = compute_financial_summary(df)
    assert summary["total_income"] == 10000.0
    assert summary["total_expenses"] == 1000.0
    assert summary["net_savings"] == 9000.0
    assert summary["savings_rate"] == 0.9
    assert summary["income_transaction_count"] == 1
    assert summary["expense_transaction_count"] == 1
    assert summary["total_transaction_count"] == 2

    monthly = compute_monthly_summary(df)
    assert len(monthly) == 1
    assert monthly[0]["income"] == 10000.0
    assert monthly[0]["expenses"] == 1000.0
    assert monthly[0]["net"] == 9000.0
    assert monthly[0]["transaction_count"] == 2

    categories = compute_category_spending(df)
    assert len(categories) == 1
    assert categories[0]["category"] == "Shopping"
    assert categories[0]["total_amount"] == 1000.0
    assert categories[0]["percentage_share"] == 100.0

    # Excess refund clamps expenses safely at 0.0 without negative expenses
    excess_refund_df = pd.DataFrame(
        [
            {
                "transaction_id": "E1",
                "transaction_date": "2026-05-01",
                "description": "Item Purchase",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_id": "E2",
                "transaction_date": "2026-05-02",
                "description": "Full Refund",
                "amount": 800.0,
                "currency": "LKR",
                "transaction_type": "refund",
                "category": "Shopping",
            },
        ]
    )
    excess_summary = compute_financial_summary(excess_refund_df)
    assert excess_summary["total_income"] == 0.0
    assert excess_summary["total_expenses"] == 0.0
    assert compute_category_spending(excess_refund_df) == []


# ==============================================================================
# Explainability Layer Tests
# ==============================================================================

def test_analytics_explanations_multi_month_grounded_values(mock_df: pd.DataFrame):
    """Analytics explanations cite actual month-over-month values and top category drivers."""
    res = calculate_analytics(mock_df)
    exp = res["explanations"]

    assert exp["history_status"] == "sufficient"
    assert "2026-09" in exp["monthly_spending_change"]
    assert "2026-10" in exp["monthly_spending_change"]
    assert "Shopping" in exp["monthly_spending_change"]
    assert "Transport" in exp["highest_spending_categories"]
    assert "33.80%" in exp["highest_spending_categories"]
    assert "1,650,000.00" in exp["income_vs_expense"]
    assert "2,001,039.19" in exp["income_vs_expense"]
    assert len(exp["top_category_drivers"]) >= 1
    assert exp["top_category_drivers"][0]["category"] == "Shopping"
    assert len(exp["spending_patterns"]) >= 2


def test_analytics_explanations_insufficient_history_and_empty():
    """Single-month and empty datasets report insufficient/no history without inventing trends."""
    empty_res = calculate_analytics(pd.DataFrame())
    assert empty_res["explanations"]["history_status"] == "no_data"
    assert "no valid income or expense" in empty_res["explanations"]["summary"].lower()

    single_df = pd.DataFrame(
        [
            {
                "transaction_id": "S1",
                "transaction_date": "2026-06-01",
                "description": "Salary",
                "amount": 150000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "S2",
                "transaction_date": "2026-06-05",
                "description": "Groceries",
                "amount": 40000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )
    single_res = calculate_analytics(single_df)
    exp = single_res["explanations"]
    assert exp["history_status"] == "insufficient_history"
    assert "1 month (2026-06)" in exp["monthly_spending_change"]
    assert "150,000.00" in exp["income_vs_expense"]
    assert exp["top_category_drivers"] == []


