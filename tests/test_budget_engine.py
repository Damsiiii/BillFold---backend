"""
Unit tests for the Budget Engine (app/services/budget_engine.py).
Tests:
- Suggested monthly budget per category = median of last 3 months.
- 10% reduction target for discretionary vs 0% for essentials.
- Overspending detection status thresholds: 'ok' (<80%), 'warning' (80-100%), 'over' (>100%).
- Planted overspent category (Shopping in October 2026).
- Edge cases (empty df, single month, transfers excluded).
"""

import pandas as pd
import pytest
from app.services.budget_engine import (
    detect_overspending,
    generate_suggested_budgets,
    is_discretionary_category,
)
from data.generate_mock_data import generate_mock_transactions


@pytest.fixture
def mock_df() -> pd.DataFrame:
    """Fixture providing 6 months of generated mock transactions."""
    return generate_mock_transactions(seed=42)


# ==============================================================================
# Suggested Budget & Category Reduction Rules
# ==============================================================================

def test_discretionary_classification():
    """Verify classification of categories into discretionary and essentials."""
    assert is_discretionary_category("Entertainment") is True
    assert is_discretionary_category("Shopping") is True
    assert is_discretionary_category("Dining") is True
    assert is_discretionary_category("Other") is True
    assert is_discretionary_category("Uncategorized") is True

    assert is_discretionary_category("Rent") is False
    assert is_discretionary_category("Utilities") is False
    assert is_discretionary_category("Food") is False
    assert is_discretionary_category("Transport") is False
    assert is_discretionary_category("Health") is False
    assert is_discretionary_category("Education") is False


def test_suggested_budget_median_of_last_3_months(mock_df: pd.DataFrame):
    """Verify that suggested budget computes the median of the 3 baseline months with appropriate reduction."""
    # When targeting October 2026, baseline months should be July, August, September (2026-07, 2026-08, 2026-09)
    result = generate_suggested_budgets(mock_df, target_month="2026-10")
    assert result["baseline_months"] == ["2026-07", "2026-08", "2026-09"]

    budgets = {b["category"]: b for b in result["category_budgets"]}

    # Check Rent (Essential: 0% reduction)
    rent_budget = budgets["Rent"]
    assert rent_budget["category_type"] == "essential"
    assert rent_budget["reduction_target_percentage"] == 0.0
    assert rent_budget["suggested_budget"] == rent_budget["historical_median"]

    # Check Entertainment (Discretionary: 10% reduction)
    ent_budget = budgets["Entertainment"]
    assert ent_budget["category_type"] == "discretionary"
    assert ent_budget["reduction_target_percentage"] == 10.0
    expected_ent = round(ent_budget["historical_median"] * 0.90, 2)
    assert ent_budget["suggested_budget"] == expected_ent


# ==============================================================================
# Overspending Detection & Planted Problem Verification
# ==============================================================================

def test_overspending_detection_planted_october_shopping(mock_df: pd.DataFrame):
    """Verify that planted October 2026 Shopping splurge is detected as 'over' budget."""
    result = detect_overspending(mock_df, target_month="2026-10")

    assert result["overall_status"] == "over"
    assert result["summary"]["over_count"] >= 1

    # Locate Shopping category detail
    categories = {c["category"]: c for c in result["categories"]}
    assert "Shopping" in categories
    shop = categories["Shopping"]

    # Verify status is 'over' (>100% of budget)
    assert shop["status"] == "over"
    assert shop["actual_spending"] > shop["suggested_budget"]
    assert shop["percentage_of_budget"] > 100.0
    assert shop["overspend_amount"] > 100000.0  # Spent ~190,000 vs budget ~25,000
    assert shop["percentage_change_vs_historical_avg"] > 100.0


def test_overspending_status_thresholds():
    """Verify exact status thresholds: ok (<80%), warning (80-100%), over (>100%)."""
    # Create 3 baseline months (May, June, July) where each month category has 1,000 spend
    # So historical median = 1,000. For an essential category, suggested budget = 1,000.
    baseline_records = []
    for month in ["2026-05", "2026-06", "2026-07"]:
        for cat in ["CatOK", "CatWarn", "CatOver"]:
            baseline_records.append(
                {
                    "transaction_id": f"T-{month}-{cat}",
                    "transaction_date": f"{month}-10",
                    "description": "Baseline Spend",
                    "amount": 1000.0,
                    "currency": "LKR",
                    "transaction_type": "expense",
                    "category": cat,
                    "source_dataset": "test",
                }
            )

    # In target month August 2026:
    # CatOK: spend 700 (<80% of 900 discretionary budget = 720) -> ok
    # CatWarn: spend 850 (between 80% and 100% of 900) -> warning
    # CatOver: spend 1200 (>100% of 900) -> over
    target_records = [
        {
            "transaction_id": "T-AUG-OK",
            "transaction_date": "2026-08-10",
            "description": "August Spend",
            "amount": 700.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "CatOK",
            "source_dataset": "test",
        },
        {
            "transaction_id": "T-AUG-WARN",
            "transaction_date": "2026-08-10",
            "description": "August Spend",
            "amount": 850.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "CatWarn",
            "source_dataset": "test",
        },
        {
            "transaction_id": "T-AUG-OVER",
            "transaction_date": "2026-08-10",
            "description": "August Spend",
            "amount": 1200.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "CatOver",
            "source_dataset": "test",
        },
    ]

    df = pd.DataFrame(baseline_records + target_records)
    res = detect_overspending(df, target_month="2026-08")

    cat_map = {c["category"]: c for c in res["categories"]}
    assert cat_map["CatOK"]["status"] == "ok"
    assert cat_map["CatWarn"]["status"] == "warning"
    assert cat_map["CatOver"]["status"] == "over"


# ==============================================================================
# Edge Cases
# ==============================================================================

def test_budget_engine_empty_dataframe():
    """Empty DataFrame returns zero budget and 'ok' status."""
    res = detect_overspending(pd.DataFrame())
    assert res["total_budget"] == 0.0
    assert res["total_actual_spending"] == 0.0
    assert res["overall_status"] == "ok"
    assert res["categories"] == []


def test_budget_engine_single_month():
    """Handles single month history without crashing."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-15",
                "description": "Dining",
                "amount": 5000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Dining",
                "source_dataset": "test",
            }
        ]
    )
    res = detect_overspending(df, target_month="2026-05")
    assert len(res["baseline_months"]) == 1
    assert res["categories"][0]["category"] == "Dining"


def test_budget_engine_excludes_transfers():
    """Transfers must never be counted as expense budgets or actual spending."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-15",
                "description": "Pot transfer",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            }
        ]
    )
    res = detect_overspending(df, target_month="2026-05")
    assert res["total_budget"] == 0.0
    assert res["total_actual_spending"] == 0.0
    assert res["categories"] == []


# ==============================================================================
# Phase 1 Step 2: Budget Engine Fixes & Edge Cases Tests
# ==============================================================================

def test_multi_month_budget_history_sufficient_status(mock_df: pd.DataFrame):
    """Normal multi-month history marks history_status='sufficient' and includes explanation."""
    budgets = generate_suggested_budgets(mock_df, target_month="2026-10")
    assert budgets["history_status"] == "sufficient"
    assert budgets["baseline_months"] == ["2026-07", "2026-08", "2026-09"]
    assert "2026-07" in budgets["explanation"]

    overspend = detect_overspending(mock_df, target_month="2026-10")
    assert overspend["history_status"] == "sufficient"
    assert overspend["overall_status"] == "over"
    assert overspend["summary"]["insufficient_history_count"] == 0
    assert all("explanation" in c for c in overspend["categories"])


def test_single_month_insufficient_history_no_self_overspending():
    """Single month of expense data must NOT compare against itself or flag overspending."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "S1",
                "transaction_date": "2026-05-01",
                "description": "Salary",
                "amount": 100000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "S2",
                "transaction_date": "2026-05-10",
                "description": "Mall Shopping",
                "amount": 10000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
        ]
    )

    budgets = generate_suggested_budgets(df, target_month="2026-05")
    assert budgets["history_status"] == "insufficient_history"
    assert budgets["baseline_months"] == ["2026-05"]
    assert "provisional" in budgets["explanation"].lower()

    overspend = detect_overspending(df, target_month="2026-05")
    assert overspend["overall_status"] == "insufficient_history"
    assert overspend["history_status"] == "insufficient_history"
    assert overspend["summary"]["over_count"] == 0
    assert overspend["summary"]["warning_count"] == 0
    assert overspend["summary"]["insufficient_history_count"] == 1

    shop = overspend["categories"][0]
    assert shop["category"] == "Shopping"
    assert shop["status"] == "insufficient_history"
    assert shop["overspend_amount"] == 0.0
    assert shop["percentage_of_budget"] is None
    assert "no prior expense months" in shop["explanation"].lower()


def test_income_only_months_excluded_from_budget_baselines():
    """Income-only months must not enter expense budget baselines or dilute medians."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "I1",
                "transaction_date": "2026-05-05",
                "description": "Groceries",
                "amount": 10000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "I2",
                "transaction_date": "2026-06-05",
                "description": "Groceries",
                "amount": 12000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            # July and August are income-only (zero expenses)
            {
                "transaction_id": "I3",
                "transaction_date": "2026-07-25",
                "description": "Salary July",
                "amount": 200000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "I4",
                "transaction_date": "2026-08-25",
                "description": "Salary Aug",
                "amount": 200000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
        ]
    )

    budgets = generate_suggested_budgets(df, target_month="2026-09")
    assert budgets["baseline_months"] == ["2026-05", "2026-06"]
    assert budgets["history_status"] == "sufficient"
    food = budgets["category_budgets"][0]
    assert food["category"] == "Food"
    assert food["historical_median"] == 11000.0
    assert food["historical_average"] == 11000.0
    assert food["suggested_budget"] == 11000.0


def test_zero_expense_months_and_income_only_target_month():
    """Transfer-only months are excluded from baselines; evaluating a zero-expense month is ok."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "Z1",
                "transaction_date": "2026-05-05",
                "description": "Electricity",
                "amount": 5000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Utilities",
            },
            {
                "transaction_id": "Z2",
                "transaction_date": "2026-06-05",
                "description": "Electricity",
                "amount": 6000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Utilities",
            },
            # July has only transfer and income (zero expenses)
            {
                "transaction_id": "Z3",
                "transaction_date": "2026-07-10",
                "description": "Savings Transfer",
                "amount": 25000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
            },
            {
                "transaction_id": "Z4",
                "transaction_date": "2026-07-25",
                "description": "Salary",
                "amount": 150000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
        ]
    )

    overspend = detect_overspending(df, target_month="2026-07")
    assert overspend["baseline_months"] == ["2026-05", "2026-06"]
    assert overspend["total_actual_spending"] == 0.0
    assert overspend["overall_status"] == "ok"


def test_missing_category_grouped_as_uncategorized_discretionary():
    """Missing or blank categories map to 'Uncategorized' as discretionary (10% cut)."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "U1",
                "transaction_date": "2026-05-05",
                "description": "Misc Charge",
                "amount": 2000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": None,
            },
            {
                "transaction_id": "U2",
                "transaction_date": "2026-06-05",
                "description": "Misc Charge",
                "amount": 2000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "",
            },
        ]
    )

    budgets = generate_suggested_budgets(df, target_month="2026-07")
    assert len(budgets["category_budgets"]) == 1
    uncat = budgets["category_budgets"][0]
    assert uncat["category"] == "Uncategorized"
    assert uncat["category_type"] == "discretionary"
    assert uncat["reduction_target_percentage"] == 10.0
    assert uncat["suggested_budget"] == 1800.0


def test_fees_and_cash_classification():
    """Fees are essential (0% cut) while Cash withdrawals are discretionary (10% cut)."""
    assert is_discretionary_category("Fees") is False
    assert is_discretionary_category("Cash") is True

    df = pd.DataFrame(
        [
            {
                "transaction_id": "FC1",
                "transaction_date": "2026-05-05",
                "description": "Monthly Bank Fee",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Fees",
            },
            {
                "transaction_id": "FC2",
                "transaction_date": "2026-06-05",
                "description": "Monthly Bank Fee",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Fees",
            },
            {
                "transaction_id": "FC3",
                "transaction_date": "2026-05-10",
                "description": "ATM Cash Withdrawal",
                "amount": 10000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Cash",
            },
            {
                "transaction_id": "FC4",
                "transaction_date": "2026-06-10",
                "description": "ATM Cash Withdrawal",
                "amount": 10000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Cash",
            },
        ]
    )

    budgets = generate_suggested_budgets(df, target_month="2026-07")
    by_cat = {b["category"]: b for b in budgets["category_budgets"]}
    assert by_cat["Fees"]["category_type"] == "essential"
    assert by_cat["Fees"]["reduction_target_percentage"] == 0.0
    assert by_cat["Fees"]["suggested_budget"] == 500.0

    assert by_cat["Cash"]["category_type"] == "discretionary"
    assert by_cat["Cash"]["reduction_target_percentage"] == 10.0
    assert by_cat["Cash"]["suggested_budget"] == 9000.0


def test_insufficient_historical_data_target_before_history():
    """Target month earlier than any expense history reports insufficient_history cleanly."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "E1",
                "transaction_date": "2026-06-10",
                "description": "Groceries",
                "amount": 5000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            }
        ]
    )

    budgets = generate_suggested_budgets(df, target_month="2026-04")
    assert budgets["baseline_months"] == []
    assert budgets["history_status"] == "insufficient_history"
    assert budgets["total_suggested_budget"] == 0.0

    overspend = detect_overspending(df, target_month="2026-04")
    assert overspend["baseline_months"] == []
    assert overspend["overall_status"] == "insufficient_history"
    assert overspend["categories"] == []


# ==============================================================================
# Explainability Layer Tests
# ==============================================================================

def test_budget_category_explanations_match_formulas(mock_df: pd.DataFrame):
    """Each category budget explains its baseline, classification, reduction rule, and history status."""
    res = generate_suggested_budgets(mock_df, target_month="2026-10")
    by_cat = {b["category"]: b for b in res["category_budgets"]}

    rent = by_cat["Rent"]
    assert rent["history_status"] == "sufficient"
    assert rent["baseline_monthly_values"] == {
        "2026-07": 65000.0,
        "2026-08": 65000.0,
        "2026-09": 65000.0,
    }
    assert "essential" in rent["explanation"].lower()
    assert "0.0% reduction" in rent["explanation"].lower()
    assert "65,000.00" in rent["explanation"]

    shop = by_cat["Shopping"]
    assert shop["history_status"] == "sufficient"
    assert set(shop["baseline_monthly_values"].keys()) == {"2026-07", "2026-08", "2026-09"}
    assert "discretionary" in shop["explanation"].lower()
    assert "10.0% reduction" in shop["explanation"].lower()
    assert f"{shop['suggested_budget']:,.2f}" in shop["explanation"]

    overspend = detect_overspending(mock_df, target_month="2026-10")
    oct_shop = next(c for c in overspend["categories"] if c["category"] == "Shopping")
    assert len(oct_shop["top_merchants"]) >= 1
    assert "Top spend in 2026-10" in oct_shop["explanation"]
    assert "ODEL" in oct_shop["explanation"]


