"""
Unit tests for the Savings Engine (app/services/savings_engine.py).
Tests:
- Gap between current savings rate and 20% target.
- Discretionary cuts ranking and concrete saving amount calculations.
- Subscription detection (identifying planted Netflix subscription).
- Edge cases (zero income, target exceeded, empty df, transfers excluded).
"""

import pandas as pd
import pytest
from app.services.savings_engine import (
    analyze_savings_gap,
    calculate_savings_recommendations,
    detect_recurring_subscriptions,
    rank_discretionary_cuts,
)
from data.generate_mock_data import generate_mock_transactions


@pytest.fixture
def mock_df() -> pd.DataFrame:
    """Fixture providing 6 months of generated mock transactions."""
    return generate_mock_transactions(seed=42)


# ==============================================================================
# Savings Gap Analysis Tests
# ==============================================================================

def test_savings_gap_analysis(mock_df: pd.DataFrame):
    """Verify savings gap calculation against the 20% target."""
    gap = analyze_savings_gap(mock_df, target_rate=0.20)

    assert gap["target_savings_rate"] == 0.20
    assert gap["target_savings_rate_pct"] == 20.0
    assert gap["total_income"] > 0
    assert gap["total_expenses"] > 0

    # Mathematical identity
    expected_gap = round(0.20 - gap["current_savings_rate"], 4)
    assert gap["savings_rate_gap"] == expected_gap
    assert gap["savings_rate_gap_pct"] == round(expected_gap * 100, 2)

    expected_target_amount = round(gap["total_income"] * 0.20, 2)
    assert gap["target_savings_amount"] == expected_target_amount

    if gap["current_savings_rate"] >= 0.20:
        assert gap["meets_target"] is True
        assert gap["savings_shortfall"] == 0.0
    else:
        assert gap["meets_target"] is False
        expected_shortfall = round(expected_target_amount - gap["net_savings"], 2)
        assert gap["savings_shortfall"] == expected_shortfall


# ==============================================================================
# Discretionary Cuts Ranking Tests
# ==============================================================================

def test_rank_discretionary_cuts(mock_df: pd.DataFrame):
    """Verify discretionary categories are ranked by spend with computed saving amounts."""
    cuts, total_savings = rank_discretionary_cuts(mock_df)

    assert len(cuts) > 0
    assert total_savings > 0

    # Ensure ranked in descending order of current_spend
    spends = [c["current_spend"] for c in cuts]
    assert spends == sorted(spends, reverse=True)

    # Essentials like Rent, Food, Utilities must NOT be in discretionary cuts
    essential_categories = {"Rent", "Food", "Utilities", "Transport", "Health", "Education"}
    cut_categories = {c["category"] for c in cuts}
    assert cut_categories.isdisjoint(essential_categories)

    # Verify calculation of potential savings
    for c in cuts:
        assert c["rank"] >= 1
        expected_saving = round(c["current_spend"] * (c["recommended_cut_percentage"] / 100.0), 2)
        assert c["potential_monthly_saving"] == expected_saving
        assert c["suggested_new_monthly_spend"] == round(c["current_spend"] - expected_saving, 2)
        assert "Reduce" in c["reason"]


# ==============================================================================
# Subscription Detection & Planted Netflix Test
# ==============================================================================

def test_detect_planted_netflix_subscription(mock_df: pd.DataFrame):
    """Verify recurring subscription detection correctly identifies Netflix across 6 months."""
    subscriptions = detect_recurring_subscriptions(mock_df)

    assert len(subscriptions) >= 1
    netflix = next(
        (s for s in subscriptions if "Netflix" in s["merchant"]), None
    )
    assert netflix is not None, "Planted Netflix subscription was not detected"

    assert netflix["occurrence_count"] == 6
    assert netflix["average_amount"] == 2200.0
    assert netflix["estimated_monthly_cost"] == 2200.0
    assert netflix["estimated_annual_cost"] == 26400.0
    # Roughly monthly: ~30 days average interval
    assert 25.0 <= netflix["average_interval_days"] <= 35.0
    assert netflix["category"] == "Entertainment"
    assert "2,200.00" in netflix["savings_tip"]
    assert "26,400.00" in netflix["savings_tip"]


def test_subscription_ignores_sporadic_or_variable_charges():
    """Sporadic or highly variable charges should not be classified as monthly subscriptions."""
    # Irregular cafe visits: different amounts, irregular dates
    df = pd.DataFrame(
        [
            {
                "transaction_id": "C1",
                "transaction_date": "2026-05-01",
                "description": "City Cafe",
                "amount": 500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
            {
                "transaction_id": "C2",
                "transaction_date": "2026-05-04",  # 3 days later
                "description": "City Cafe",
                "amount": 2500.0,  # 5x amount
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
            {
                "transaction_id": "C3",
                "transaction_date": "2026-05-09",  # 5 days later
                "description": "City Cafe",
                "amount": 800.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
        ]
    )
    subs = detect_recurring_subscriptions(df)
    assert subs == []


# ==============================================================================
# Edge Cases
# ==============================================================================

def test_savings_engine_empty_dataframe():
    """Empty DataFrame returns zero values gracefully without error."""
    res = calculate_savings_recommendations(pd.DataFrame())

    summary = res["savings_summary"]
    assert summary["total_income"] == 0.0
    assert summary["total_expenses"] == 0.0
    assert summary["current_savings_rate"] == 0.0
    assert summary["savings_shortfall"] == 0.0
    assert res["discretionary_cuts"] == []
    assert res["recurring_subscriptions"] == []


def test_savings_engine_zero_income():
    """Zero income avoids divide-by-zero, sets savings rate to 0.0."""
    expense_only = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-06-01",
                "description": "Cinema",
                "amount": 3000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
                "source_dataset": "test",
            }
        ]
    )
    res = calculate_savings_recommendations(expense_only)
    summary = res["savings_summary"]
    assert summary["total_income"] == 0.0
    assert summary["current_savings_rate"] == 0.0
    assert summary["target_savings_amount"] == 0.0


def test_savings_engine_target_exceeded():
    """High savings rate (>20%) flags meets_target = True and shortfall = 0."""
    high_savings_df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-06-01",
                "description": "Income",
                "amount": 200000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
                "source_dataset": "test",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-06-05",
                "description": "Rent",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Rent",
                "source_dataset": "test",
            },
        ]
    )
    # Income = 200,000, Expense = 50,000, Net = 150,000, Savings rate = 75% > 20%
    gap = analyze_savings_gap(high_savings_df, target_rate=0.20)
    assert gap["meets_target"] is True
    assert gap["current_savings_rate"] == 0.75
    assert gap["savings_shortfall"] == 0.0


def test_savings_engine_excludes_transfers():
    """Transfers must not count as income, expense, or subscriptions."""
    transfer_df = pd.DataFrame(
        [
            {
                "transaction_id": "TR1",
                "transaction_date": "2026-05-15",
                "description": "Transfer to Pot",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            },
            {
                "transaction_id": "TR2",
                "transaction_date": "2026-06-15",
                "description": "Transfer to Pot",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            },
            {
                "transaction_id": "TR3",
                "transaction_date": "2026-07-15",
                "description": "Transfer to Pot",
                "amount": 50000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            },
        ]
    )
    subs = detect_recurring_subscriptions(transfer_df)
    assert subs == []
    gap = analyze_savings_gap(transfer_df)
    assert gap["total_income"] == 0.0
    assert gap["total_expenses"] == 0.0


# ==============================================================================
# Phase 1 Step 3: Savings Engine Fixes & Edge Cases Tests
# ==============================================================================

def test_six_month_spending_uses_average_monthly_savings(mock_df: pd.DataFrame):
    """When month=None over 6 months, current_spend and potential savings are monthly averages."""
    cuts, total_monthly_savings = rank_discretionary_cuts(mock_df)
    shopping_cut = next(c for c in cuts if c["category"] == "Shopping")

    raw_six_month_shopping = float(
        mock_df[
            (mock_df["category"] == "Shopping")
            & (mock_df["transaction_type"] == "expense")
        ]["amount"].sum()
    )
    expected_monthly_avg = round(raw_six_month_shopping / 6, 2)

    assert shopping_cut["current_spend"] == expected_monthly_avg
    assert shopping_cut["potential_monthly_saving"] < expected_monthly_avg
    assert total_monthly_savings < raw_six_month_shopping / 2


def test_specific_month_savings_calculation(mock_df: pd.DataFrame):
    """When month is provided, gap and cuts reflect only that specific month."""
    oct_res = calculate_savings_recommendations(mock_df, month="2026-10")
    summary = oct_res["savings_summary"]

    assert summary["month"] == "2026-10"
    assert summary["total_income"] == 275000.0
    assert oct_res["discretionary_cuts"][0]["category"] == "Shopping"

    raw_oct_shopping = float(
        mock_df[
            (mock_df["category"] == "Shopping")
            & (mock_df["transaction_type"] == "expense")
            & (mock_df["transaction_date"].str.startswith("2026-10"))
        ]["amount"].sum()
    )
    assert oct_res["discretionary_cuts"][0]["current_spend"] == round(raw_oct_shopping, 2)


def test_different_target_rates_adapt_recommendations():
    """Different valid target_rate values drive both gap analysis and recommended cut sizes."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-06-01",
                "description": "Salary",
                "amount": 100000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-06-05",
                "description": "Rent",
                "amount": 60000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Rent",
            },
            {
                "transaction_id": "T3",
                "transaction_date": "2026-06-10",
                "description": "Shopping",
                "amount": 25000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
        ]
    )
    # Current savings rate = 15% (15,000 / 100,000)
    res_10 = calculate_savings_recommendations(df, target_rate=0.10)
    res_20 = calculate_savings_recommendations(df, target_rate=0.20)
    res_35 = calculate_savings_recommendations(df, target_rate=0.35)

    assert res_10["savings_summary"]["meets_target"] is True
    assert res_10["savings_summary"]["savings_shortfall"] == 0.0
    assert res_20["savings_summary"]["savings_shortfall"] == 5000.0
    assert res_35["savings_summary"]["savings_shortfall"] == 20000.0

    assert (
        res_10["total_potential_monthly_savings"]
        < res_20["total_potential_monthly_savings"]
        < res_35["total_potential_monthly_savings"]
    )


@pytest.mark.parametrize("bad_rate", [-0.05, 1.05, 20.0, float("nan"), float("inf"), True])
def test_invalid_target_rates_rejected(mock_df: pd.DataFrame, bad_rate):
    """Negative, >1.0, non-finite, or boolean target_rate values raise ValueError."""
    with pytest.raises(ValueError):
        analyze_savings_gap(mock_df, target_rate=bad_rate)
    with pytest.raises(ValueError):
        rank_discretionary_cuts(mock_df, target_rate=bad_rate)
    with pytest.raises(ValueError):
        calculate_savings_recommendations(mock_df, target_rate=bad_rate)


def test_regular_monthly_subscriptions_detected():
    """Consistent ~30-day recurring charges with stable amounts are detected."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "R1",
                "transaction_date": "2026-05-10",
                "description": "Spotify Premium",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
            {
                "transaction_id": "R2",
                "transaction_date": "2026-06-10",
                "description": "Spotify Premium",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
            {
                "transaction_id": "R3",
                "transaction_date": "2026-07-10",
                "description": "Spotify Premium",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
        ]
    )
    subs = detect_recurring_subscriptions(df)
    assert len(subs) == 1
    assert subs[0]["merchant"] == "Spotify Premium"
    assert subs[0]["estimated_monthly_cost"] == 1200.0
    assert subs[0]["estimated_annual_cost"] == 14400.0


def test_irregular_subscription_intervals_rejected():
    """Irregular gaps whose mean happens to fall in 20-40 days are NOT flagged as monthly."""
    # Gaps: 1 day and 60 days -> mean = 30.5 days, but 0% of intervals are in 20-40 days
    df = pd.DataFrame(
        [
            {
                "transaction_id": "IR1",
                "transaction_date": "2026-05-01",
                "description": "Irregular Store",
                "amount": 1000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_id": "IR2",
                "transaction_date": "2026-05-02",
                "description": "Irregular Store",
                "amount": 1000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
            {
                "transaction_id": "IR3",
                "transaction_date": "2026-07-01",
                "description": "Irregular Store",
                "amount": 1000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            },
        ]
    )
    assert detect_recurring_subscriptions(df) == []


def test_subscription_description_case_and_whitespace_variations():
    """Descriptions differing only in letter case or extra whitespace group together."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "V1",
                "transaction_date": "2026-05-15",
                "description": "Netflix Monthly",
                "amount": 2200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
            {
                "transaction_id": "V2",
                "transaction_date": "2026-06-15",
                "description": "  NETFLIX   monthly ",
                "amount": 2200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
            {
                "transaction_id": "V3",
                "transaction_date": "2026-07-15",
                "description": "netflix monthly",
                "amount": 2200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
        ]
    )
    subs = detect_recurring_subscriptions(df)
    assert len(subs) == 1
    assert subs[0]["occurrence_count"] == 3
    assert subs[0]["estimated_monthly_cost"] == 2200.0


def test_insufficient_subscription_history_returns_empty():
    """Fewer than min_occurrences distinct dates returns [] safely."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "H1",
                "transaction_date": "2026-05-15",
                "description": "Cloud Plan",
                "amount": 1500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
            {
                "transaction_id": "H2",
                "transaction_date": "2026-06-15",
                "description": "Cloud Plan",
                "amount": 1500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Entertainment",
            },
        ]
    )
    assert detect_recurring_subscriptions(df) == []


def test_savings_engine_empty_transaction_data_all_functions():
    """All savings entry points handle empty DataFrames gracefully."""
    empty_df = pd.DataFrame()
    gap = analyze_savings_gap(empty_df)
    cuts, total_savings = rank_discretionary_cuts(empty_df)
    subs = detect_recurring_subscriptions(empty_df)

    assert gap["total_income"] == 0.0
    assert gap["savings_shortfall"] == 0.0
    assert cuts == []
    assert total_savings == 0.0
    assert subs == []


def test_savings_engine_no_discretionary_spending():
    """When all expenses are essential, discretionary_cuts is empty and savings potential is 0."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "ND1",
                "transaction_date": "2026-06-01",
                "description": "Salary",
                "amount": 100000.0,
                "currency": "LKR",
                "transaction_type": "income",
                "category": "Salary",
            },
            {
                "transaction_id": "ND2",
                "transaction_date": "2026-06-02",
                "description": "Apartment Rent",
                "amount": 60000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Rent",
            },
            {
                "transaction_id": "ND3",
                "transaction_date": "2026-06-05",
                "description": "Groceries",
                "amount": 30000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )
    res = calculate_savings_recommendations(df, target_rate=0.20)
    assert res["discretionary_cuts"] == []
    assert res["total_potential_monthly_savings"] == 0.0
    assert res["shortfall_covered_percentage"] == 0.0


# ==============================================================================
# Issue 1 Fixes: Essential Fixed Bills Excluded from Subscription Cancellation
# ==============================================================================

def test_monthly_rent_not_recommended_for_cancellation(mock_df: pd.DataFrame):
    """Monthly Rent must not appear in cancelable recurring_subscriptions."""
    subs = detect_recurring_subscriptions(mock_df)
    assert not any("Apartment Rental" in s["merchant"] for s in subs)
    assert not any(s["category"] == "Rent" for s in subs)

    res = calculate_savings_recommendations(mock_df)
    assert not any("Apartment Rental" in s["merchant"] for s in res["recurring_subscriptions"])
    assert any(
        b["merchant"] == "Apartment Rental Payment" and b["payment_type"] == "essential_fixed"
        for b in res["recurring_fixed_bills"]
    )


def test_monthly_utilities_not_recommended_for_cancellation(mock_df: pd.DataFrame):
    """Monthly Utilities bills must not appear in cancelable recurring_subscriptions."""
    subs = detect_recurring_subscriptions(mock_df)
    assert not any(s["category"] == "Utilities" for s in subs)
    assert not any("CEB Electricity" in s["merchant"] for s in subs)
    assert not any("Dialog Home Broadband" in s["merchant"] for s in subs)
    assert not any("NWSDB Water" in s["merchant"] for s in subs)

    res = calculate_savings_recommendations(mock_df)
    utility_bills = [b for b in res["recurring_fixed_bills"] if b["category"] == "Utilities"]
    assert len(utility_bills) >= 1
    assert all("excluded from cancellation" in b["note"].lower() for b in utility_bills)


@pytest.mark.parametrize(
    "category,merchant",
    [
        ("Education", "University Tuition Plan"),
        ("Health", "Monthly Health Checkup"),
        ("Healthcare", "Family Health Insurance"),
        ("Fees", "Monthly Bank Maintenance Fee"),
    ],
)
def test_essential_education_health_fees_not_recommended_for_cancellation(category: str, merchant: str):
    """Essential Education, Health, Healthcare, and Fees recurring payments are never recommended for cancellation."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": f"E-{m}",
                "transaction_date": f"2026-0{m}-10",
                "description": merchant,
                "amount": 5000.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": category,
            }
            for m in (5, 6, 7)
        ]
    )
    assert detect_recurring_subscriptions(df) == []

    res = calculate_savings_recommendations(df)
    assert res["recurring_subscriptions"] == []
    assert res["total_subscription_monthly_spend"] == 0.0
    assert len(res["recurring_fixed_bills"]) == 1
    assert res["recurring_fixed_bills"][0]["category"] == category


def test_genuine_discretionary_netflix_still_detected_after_essential_filter(mock_df: pd.DataFrame):
    """Genuine discretionary subscriptions like Netflix remain detected with cancellation savings."""
    subs = detect_recurring_subscriptions(mock_df)
    assert len(subs) == 1
    assert subs[0]["merchant"] == "Netflix Monthly Subscription"
    assert subs[0]["category"] == "Entertainment"
    assert subs[0]["estimated_monthly_cost"] == 2200.0
    assert subs[0]["payment_type"] == "discretionary_subscription"


# ==============================================================================
# Explainability Layer Tests
# ==============================================================================

def test_savings_explanations_and_no_double_counting(mock_df: pd.DataFrame):
    """Savings explanations match computed amounts and prevent double-counting subscriptions."""
    res = calculate_savings_recommendations(mock_df, target_rate=0.20)
    plan = res["savings_plan"]

    assert plan["discretionary_cut_monthly_savings"] == res["total_potential_monthly_savings"]
    assert plan["subscription_cancellation_monthly_savings"] == res["total_subscription_monthly_spend"]

    # Netflix (2,200 LKR in Entertainment) overlaps with Entertainment cut rate
    ent_cut = next(c for c in res["discretionary_cuts"] if c["category"] == "Entertainment")
    expected_overlap = round(2200.0 * (ent_cut["recommended_cut_percentage"] / 100.0), 2)
    assert plan["double_counting_avoided_amount"] == expected_overlap
    assert plan["combined_unique_monthly_savings"] == round(
        res["total_potential_monthly_savings"] + (2200.0 - expected_overlap), 2
    )

    assert "20% target" in res["explanation"]
    assert f"{res['total_potential_monthly_savings']:,.2f}" in res["explanation"]
    assert "excluded from cancellation" in res["explanation"].lower()

    sub = res["recurring_subscriptions"][0]
    assert "6 charges" in sub["detection_reason"]
    assert "Netflix Monthly Subscription" in sub["detection_reason"]
    assert "100%" in sub["detection_reason"]




