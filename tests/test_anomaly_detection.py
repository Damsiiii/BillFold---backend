"""
Unit tests for the Anomaly Detection Engine (app/services/anomaly_detection.py).
Verifies detection of planted anomalies (huge transaction, duplicate charge),
statistical rules (category vs global thresholds), and strict wording compliance.
"""

import pandas as pd
import pytest
from app.services.anomaly_detection import detect_anomalies
from data.generate_mock_data import generate_mock_transactions


@pytest.fixture
def mock_df() -> pd.DataFrame:
    """Fixture providing 6 months of generated mock transactions."""
    return generate_mock_transactions(seed=42)


# ==============================================================================
# Planted Anomalies Verification Tests
# ==============================================================================

def test_detect_planted_huge_transaction(mock_df: pd.DataFrame):
    """Verify that the planted very large transaction (485,000 LKR flight booking) is flagged."""
    result = detect_anomalies(mock_df)
    anomalies = result["anomalies"]

    # Locate the huge transaction
    huge_txns = [a for a in anomalies if a["amount"] >= 400000.0]
    assert len(huge_txns) == 1, "Planted very large transaction was not flagged"

    huge_txn = huge_txns[0]
    assert "SriLankan Airlines" in huge_txn["description"]
    assert huge_txn["category"] == "Transport"
    assert "statistical_outlier" in huge_txn["rules_triggered"]
    assert "new_merchant_large_spend" in huge_txn["rules_triggered"]

    # Verify reason formatting and ratio
    reason = huge_txn["reason"]
    assert "Unusual transaction" in reason
    assert "larger than your usual Transport spend" in reason
    assert "SriLankan Airlines" in reason

    # Verify metrics
    metrics = huge_txn["metrics"]
    assert metrics["z_score"] > 3.0
    assert metrics["threshold_used"] == "category_z_score"
    assert metrics["category_sample_count"] >= 5


def test_detect_planted_duplicate_charge(mock_df: pd.DataFrame):
    """Verify that planted duplicate charges (Ministry of Crab within 1 day) are flagged."""
    result = detect_anomalies(mock_df)
    anomalies = result["anomalies"]

    # Find the duplicate charges
    dup_txns = [
        a for a in anomalies if "Ministry of Crab" in a["description"]
    ]
    assert len(dup_txns) == 2, f"Expected 2 duplicate charges flagged, found {len(dup_txns)}"

    for txn in dup_txns:
        assert txn["amount"] == 14500.0
        assert txn["category"] == "Food"
        assert "duplicate_charge" in txn["rules_triggered"]
        assert "Unusual transaction: Possible duplicate charge" in txn["reason"]
        assert "duplicate_matches" in txn["metrics"]
        assert len(txn["metrics"]["duplicate_matches"]) >= 1


def test_wording_never_contains_fraud(mock_df: pd.DataFrame):
    """Strict Rule: Wording must always be 'unusual transaction', NEVER 'fraud'."""
    result = detect_anomalies(mock_df)

    for anomaly in result["anomalies"]:
        full_text = f"{anomaly['reason']} {anomaly['rules_triggered']}".lower()
        assert "fraud" not in full_text, f"Found forbidden word 'fraud' in anomaly: {anomaly}"

    # Also test an explicitly synthesized edge case
    edge_df = pd.DataFrame(
        [
            {
                "transaction_id": "T-01",
                "transaction_date": "2026-05-01",
                "description": "Suspicious Merchant",
                "amount": 999999.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
                "source_dataset": "test",
            }
        ]
    )
    edge_res = detect_anomalies(edge_df)
    for a in edge_res["anomalies"]:
        assert "fraud" not in a["reason"].lower()
        assert "unusual transaction" in a["reason"].lower()


# ==============================================================================
# Statistical Rules: Category (>= 5 txns) vs Global (< 5 txns) Thresholds
# ==============================================================================

def test_category_with_at_least_5_txns_uses_category_stats():
    """Categories with >= 5 transactions must use category-specific z-score."""
    # Build category with 6 normal txns (~1,000 LKR) and 1 extreme outlier (50,000 LKR)
    normal_txns = [
        {
            "transaction_id": f"T-{i}",
            "transaction_date": f"2026-06-{i+1:02d}",
            "description": f"Normal Spend {i}",
            "amount": 1000.0 + (i * 10),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Gym",
            "source_dataset": "test",
        }
        for i in range(6)
    ]
    outlier_txn = {
        "transaction_id": "T-OUTLIER",
        "transaction_date": "2026-06-15",
        "description": "Normal Spend 1",  # Repeat description to not trigger new merchant
        "amount": 50000.0,
        "currency": "LKR",
        "transaction_type": "expense",
        "category": "Gym",
        "source_dataset": "test",
    }
    df = pd.DataFrame(normal_txns + [outlier_txn])

    res = detect_anomalies(df)
    gym_anomalies = [a for a in res["anomalies"] if a["transaction_id"] == "T-OUTLIER"]
    assert len(gym_anomalies) == 1
    assert gym_anomalies[0]["metrics"]["threshold_used"] in ["category_z_score", "category_iqr_fence"]
    assert gym_anomalies[0]["metrics"]["category_sample_count"] == 7
    assert "larger than your usual Gym spend" in gym_anomalies[0]["reason"]


def test_category_with_fewer_than_5_txns_uses_global_threshold():
    """Categories with < 5 transactions must fall back to global threshold."""
    # Global transactions in Food (10 transactions around 2,000 LKR, std ~100)
    food_txns = [
        {
            "transaction_id": f"FOOD-{i}",
            "transaction_date": f"2026-06-{i+1:02d}",
            "description": "Grocery",
            "amount": 2000.0 + (i * 20),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
            "source_dataset": "test",
        }
        for i in range(10)
    ]
    # Small category 'Art' with only 2 transactions
    art_txns = [
        {
            "transaction_id": "ART-1",
            "transaction_date": "2026-06-05",
            "description": "Grocery",  # Seen merchant
            "amount": 1500.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Art",
            "source_dataset": "test",
        },
        {
            "transaction_id": "ART-2",
            "transaction_date": "2026-06-12",
            "description": "Grocery",  # Seen merchant
            "amount": 35000.0,  # Global outlier
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Art",
            "source_dataset": "test",
        },
    ]
    df = pd.DataFrame(food_txns + art_txns)

    res = detect_anomalies(df)
    art_anomalies = [a for a in res["anomalies"] if a["transaction_id"] == "ART-2"]
    assert len(art_anomalies) == 1
    assert art_anomalies[0]["metrics"]["threshold_used"] == "global_z_score"
    assert art_anomalies[0]["metrics"]["category_sample_count"] == 2
    assert "overall typical spend" in art_anomalies[0]["reason"]


# ==============================================================================
# Duplicate Window Boundary Tests
# ==============================================================================

def test_duplicate_window_boundaries():
    """Identical charges <= 2 days apart are flagged; >= 3 days apart are NOT flagged."""
    # Within 2 days (Day 1 and Day 3 = 2 days apart)
    df_dup = pd.DataFrame(
        [
            {
                "transaction_id": "D1",
                "transaction_date": "2026-05-01",
                "description": "Cafe Mocha",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
            {
                "transaction_id": "D2",
                "transaction_date": "2026-05-03",
                "description": "Cafe Mocha",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
            # 4 days later (Day 7) - outside the 2-day duplicate window from D2
            {
                "transaction_id": "D3",
                "transaction_date": "2026-05-07",
                "description": "Cafe Mocha",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
                "source_dataset": "test",
            },
        ]
    )

    res = detect_anomalies(df_dup)
    dup_ids = {
        a["transaction_id"] for a in res["anomalies"] if "duplicate_charge" in a["rules_triggered"]
    }
    assert "D1" in dup_ids
    assert "D2" in dup_ids
    assert "D3" not in dup_ids, "Transaction 4 days apart should not be flagged as duplicate"


# ==============================================================================
# Edge Cases & Filtering Tests
# ==============================================================================

def test_anomaly_detection_empty_df():
    """Empty DataFrame returns zero anomalies gracefully."""
    empty_res = detect_anomalies(pd.DataFrame())
    assert empty_res["total_anomalies"] == 0
    assert empty_res["anomalies"] == []
    assert empty_res["summary_by_type"] == {
        "statistical_outlier": 0,
        "duplicate_charge": 0,
        "new_merchant_large_spend": 0,
    }


def test_anomaly_detection_excludes_transfers():
    """Transfers and income must not be flagged by expense anomaly detection."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-01",
                "description": "Transfer to Pot",
                "amount": 10000000.0,  # Huge transfer
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            },
            {
                "transaction_id": "T2",
                "transaction_date": "2026-05-02",
                "description": "Transfer to Pot",
                "amount": 10000000.0,  # Duplicate transfer
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
                "source_dataset": "test",
            },
        ]
    )
    res = detect_anomalies(df)
    assert res["total_anomalies"] == 0


def test_anomaly_detection_filtering_by_month(mock_df: pd.DataFrame):
    """Filtering by month returns only anomalies occurring within that month."""
    # August should contain the Ministry of Crab duplicates
    aug_res = detect_anomalies(mock_df, month="2026-08")
    aug_anomalies = aug_res["anomalies"]
    assert len(aug_anomalies) == 2
    assert all("Ministry of Crab" in a["description"] for a in aug_anomalies)

    # September should contain the flight booking outlier
    sep_res = detect_anomalies(mock_df, month="2026-09")
    sep_anomalies = sep_res["anomalies"]
    assert any("SriLankan Airlines" in a["description"] for a in sep_anomalies)
    assert not any("Ministry of Crab" in a["description"] for a in sep_anomalies)


# ==============================================================================
# Phase 1 Step 4: Anomaly Detection Fixes & Edge Cases Tests
# ==============================================================================

def test_short_history_normal_rent_not_flagged():
    """Short history with 1-3 normal Rent bills must not flag Rent as an anomaly."""
    food_rows = [
        {
            "transaction_id": f"F-{i}",
            "transaction_date": f"2026-05-{i+1:02d}",
            "description": f"Lunch {i}",
            "amount": 500.0 + (i * 20),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
        for i in range(10)
    ]
    rent_rows = [
        {
            "transaction_id": "R-1",
            "transaction_date": "2026-05-01",
            "description": "Apartment Rent",
            "amount": 65000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Rent",
        },
        {
            "transaction_id": "R-2",
            "transaction_date": "2026-06-01",
            "description": "Apartment Rent",
            "amount": 65000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Rent",
        },
    ]
    res = detect_anomalies(pd.DataFrame(food_rows + rent_rows))
    rent_anomalies = [a for a in res["anomalies"] if a["category"] == "Rent"]
    assert rent_anomalies == []
    assert "Rent" in res["insufficient_history_categories"]


def test_short_history_normal_utilities_not_flagged():
    """Short history with normal monthly Utilities bills must not trigger false positives."""
    food_rows = [
        {
            "transaction_id": f"F-{i}",
            "transaction_date": f"2026-05-{i+1:02d}",
            "description": f"Coffee {i}",
            "amount": 450.0 + (i * 10),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
        for i in range(10)
    ]
    util_rows = [
        {
            "transaction_id": "U-1",
            "transaction_date": "2026-05-15",
            "description": "CEB Electricity Bill",
            "amount": 9200.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Utilities",
        },
        {
            "transaction_id": "U-2",
            "transaction_date": "2026-06-15",
            "description": "NWSDB Water Bill",
            "amount": 8800.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Utilities",
        },
    ]
    res = detect_anomalies(pd.DataFrame(food_rows + util_rows))
    util_anomalies = [a for a in res["anomalies"] if a["category"] == "Utilities"]
    assert util_anomalies == []
    assert "Utilities" in res["insufficient_history_categories"]


def test_genuine_unusually_large_expense_detected():
    """Genuine unusually large discretionary/variable spending is still detected cleanly."""
    rows = [
        {
            "transaction_id": f"S-{i}",
            "transaction_date": f"2026-05-{i+1:02d}",
            "description": f"Store {i}",
            "amount": 3000.0 + (i * 100),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Shopping",
        }
        for i in range(6)
    ]
    rows.append(
        {
            "transaction_id": "S-HUGE",
            "transaction_date": "2026-05-20",
            "description": "Luxury Electronics",
            "amount": 250000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Shopping",
        }
    )
    res = detect_anomalies(pd.DataFrame(rows))
    huge = [a for a in res["anomalies"] if a["transaction_id"] == "S-HUGE"]
    assert len(huge) == 1
    assert "statistical_outlier" in huge[0]["rules_triggered"]
    assert "new_merchant_large_spend" in huge[0]["rules_triggered"]


def test_outlier_detection_without_self_masking():
    """Small category (n=5) detects outlier via leave-one-out z-score without self-masking."""
    # With inclusive stats at n=5, max possible z-score is sqrt(4)=2.0 (< 3.0).
    # Leave-one-out removes the outlier from its own baseline so z_score > 3.0 fires.
    rows = [
        {
            "transaction_id": f"G-{i}",
            "transaction_date": f"2026-05-0{i+1}",
            "description": "Regular Cafe",
            "amount": 1000.0 + (i * 10),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Dining",
        }
        for i in range(4)
    ]
    rows.append(
        {
            "transaction_id": "G-OUT",
            "transaction_date": "2026-05-10",
            "description": "Regular Cafe",
            "amount": 50000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Dining",
        }
    )
    res = detect_anomalies(pd.DataFrame(rows))
    out = [a for a in res["anomalies"] if a["transaction_id"] == "G-OUT"]
    assert len(out) == 1
    assert out[0]["metrics"]["threshold_used"] == "category_z_score"
    assert out[0]["metrics"]["z_score"] > 3.0


def test_duplicate_descriptions_different_whitespace():
    """Duplicate detection collapses repeated internal whitespace."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "W1",
                "transaction_date": "2026-05-01",
                "description": "Ministry   of   Crab",
                "amount": 14500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "W2",
                "transaction_date": "2026-05-02",
                "description": "Ministry of Crab",
                "amount": 14500.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )
    res = detect_anomalies(df)
    dup_ids = {
        a["transaction_id"]
        for a in res["anomalies"]
        if "duplicate_charge" in a["rules_triggered"]
    }
    assert dup_ids == {"W1", "W2"}


def test_duplicate_descriptions_different_capitalization():
    """Duplicate detection matches equivalent descriptions regardless of letter case."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "C1",
                "transaction_date": "2026-05-01",
                "description": "CAFE MOCHA",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            {
                "transaction_id": "C2",
                "transaction_date": "2026-05-02",
                "description": "cafe mocha",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )
    res = detect_anomalies(df)
    dup_ids = {
        a["transaction_id"]
        for a in res["anomalies"]
        if "duplicate_charge" in a["rules_triggered"]
    }
    assert dup_ids == {"C1", "C2"}


def test_legitimate_repeated_purchases_not_flagged_as_duplicates():
    """Repeated purchases with different dates (>2 days), amounts, or merchants are not duplicates."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "L1",
                "transaction_date": "2026-05-01",
                "description": "Java Lounge",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            # Same merchant & date, different amount
            {
                "transaction_id": "L2",
                "transaction_date": "2026-05-01",
                "description": "Java Lounge",
                "amount": 1850.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            # Same merchant & amount, > 2 days later
            {
                "transaction_id": "L3",
                "transaction_date": "2026-05-08",
                "description": "Java Lounge",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
            # Same date & amount, different merchant
            {
                "transaction_id": "L4",
                "transaction_date": "2026-05-01",
                "description": "Barista Coffee",
                "amount": 1200.0,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Food",
            },
        ]
    )
    res = detect_anomalies(df)
    assert res["summary_by_type"]["duplicate_charge"] == 0


def test_missing_optional_columns_description_and_transaction_id():
    """DataFrames omitting description and transaction_id run safely without KeyError."""
    rows = [
        {
            "transaction_date": f"2026-05-{i+1:02d}",
            "amount": 1000.0 + (i * 10),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
        for i in range(6)
    ]
    rows.append(
        {
            "transaction_date": "2026-05-20",
            "amount": 45000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
    )
    res = detect_anomalies(pd.DataFrame(rows))
    assert res["total_anomalies"] == 1
    assert "statistical_outlier" in res["anomalies"][0]["rules_triggered"]
    assert res["summary_by_type"]["duplicate_charge"] == 0


def test_anomaly_detection_empty_transaction_data():
    """Empty transaction data returns clean structure with history_status='insufficient_history'."""
    res = detect_anomalies(pd.DataFrame())
    assert res["anomalies"] == []
    assert res["total_anomalies"] == 0
    assert res["history_status"] == "insufficient_history"
    assert res["insufficient_history_categories"] == []


def test_anomaly_detection_excludes_transfers_and_unknown_types():
    """Both transfer and unknown transaction types are excluded from expense anomaly detection."""
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_date": "2026-05-01",
                "description": "Pot Transfer",
                "amount": 500000.0,
                "currency": "LKR",
                "transaction_type": "transfer",
                "category": "Transfer",
            },
            {
                "transaction_id": "U1",
                "transaction_date": "2026-05-01",
                "description": "Mystery Entry",
                "amount": 500000.0,
                "currency": "LKR",
                "transaction_type": "unknown",
                "category": "Other",
            },
            {
                "transaction_id": "U2",
                "transaction_date": "2026-05-02",
                "description": "Mystery Entry",
                "amount": 500000.0,
                "currency": "LKR",
                "transaction_type": "unknown",
                "category": "Other",
            },
        ]
    )
    res = detect_anomalies(df)
    assert res["total_anomalies"] == 0
    assert res["anomalies"] == []


# ==============================================================================
# Issue 2 Fixes: Cold-Start New-Merchant Alert Prevention
# ==============================================================================

def test_first_transaction_and_day_one_arpico_not_flagged_as_new_merchant(mock_df: pd.DataFrame):
    """Initial dataset transactions must not trigger cold-start new_merchant_large_spend alerts."""
    res = detect_anomalies(mock_df)
    arpico = [a for a in res["anomalies"] if "Arpico Supercentre" in a["description"]]
    assert arpico == []

    # Controlled dataset where the very first transaction is higher than the rest
    rows = [
        {
            "transaction_id": "N0",
            "transaction_date": "2026-05-01",
            "description": "Opening Large Purchase",
            "amount": 12000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
    ] + [
        {
            "transaction_id": f"N{i}",
            "transaction_date": f"2026-05-{i+2:02d}",
            "description": f"Daily Meal {i}",
            "amount": 1000.0 + (i * 20),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
        for i in range(6)
    ]
    controlled = detect_anomalies(pd.DataFrame(rows))
    first_alerts = [a for a in controlled["anomalies"] if a["transaction_id"] == "N0"]
    assert all("new_merchant_large_spend" not in a["rules_triggered"] for a in first_alerts)


def test_first_time_merchant_after_sufficient_history_triggers_when_high():
    """After sufficient historical transactions, a genuinely large spend at a new merchant triggers."""
    rows = [
        {
            "transaction_id": f"H-{i}",
            "transaction_date": f"2026-05-{i+1:02d}",
            "description": f"Regular Store {i % 2}",
            "amount": 2000.0 + (i * 50),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Shopping",
        }
        for i in range(8)
    ]
    rows.append(
        {
            "transaction_id": "H-NEW",
            "transaction_date": "2026-05-20",
            "description": "Brand New Luxury Boutique",
            "amount": 15000.0,  # > 2.5x baseline mean (~2,175)
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Shopping",
        }
    )
    res = detect_anomalies(pd.DataFrame(rows))
    flagged = [a for a in res["anomalies"] if a["transaction_id"] == "H-NEW"]
    assert len(flagged) == 1
    assert "new_merchant_large_spend" in flagged[0]["rules_triggered"]
    assert "fraud" not in flagged[0]["reason"].lower()
    assert "unusual transaction" in flagged[0]["reason"].lower()


def test_normal_purchase_from_new_merchant_does_not_trigger_alert():
    """A normal-sized spend at a brand new merchant after warm-up is not flagged."""
    rows = [
        {
            "transaction_id": f"NM-{i}",
            "transaction_date": f"2026-05-{i+1:02d}",
            "description": "Regular Grocer",
            "amount": 3000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
        for i in range(7)
    ]
    rows.append(
        {
            "transaction_id": "NM-OK",
            "transaction_date": "2026-05-20",
            "description": "New Neighborhood Bakery",
            "amount": 3200.0,  # Normal amount (~1.07x)
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
    )
    res = detect_anomalies(pd.DataFrame(rows))
    assert not any(a["transaction_id"] == "NM-OK" for a in res["anomalies"])


def test_established_merchant_not_repeatedly_flagged_as_new():
    """Once a merchant has appeared before, later large purchases are not tagged as new_merchant_large_spend."""
    rows = [
        {
            "transaction_id": f"EM-{i}",
            "transaction_date": f"2026-05-{i+1:02d}",
            "description": "Established Electronics",
            "amount": 2500.0 + (i * 20),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Shopping",
        }
        for i in range(7)
    ]
    rows.append(
        {
            "transaction_id": "EM-BIG",
            "transaction_date": "2026-05-25",
            "description": "  established   electronics ",
            "amount": 50000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Shopping",
        }
    )
    res = detect_anomalies(pd.DataFrame(rows))
    big = [a for a in res["anomalies"] if a["transaction_id"] == "EM-BIG"]
    assert len(big) == 1
    assert "statistical_outlier" in big[0]["rules_triggered"]
    assert "new_merchant_large_spend" not in big[0]["rules_triggered"]


def test_unsorted_transaction_data_handled_chronologically():
    """Unsorted input rows yield identical chronological new-merchant behavior."""
    rows = [
        {
            "transaction_id": "US-0",
            "transaction_date": "2026-05-01",
            "description": "Day One Market",
            "amount": 10000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
    ] + [
        {
            "transaction_id": f"US-{i}",
            "transaction_date": f"2026-05-{i+2:02d}",
            "description": "Daily Cafe",
            "amount": 1000.0 + (i * 10),
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
        for i in range(8)
    ] + [
        {
            "transaction_id": "US-LATE",
            "transaction_date": "2026-05-25",
            "description": "New Gourmet Store",
            "amount": 20000.0,
            "currency": "LKR",
            "transaction_type": "expense",
            "category": "Food",
        }
    ]

    sorted_res = detect_anomalies(pd.DataFrame(rows))
    reversed_res = detect_anomalies(pd.DataFrame(list(reversed(rows))))

    assert [a["transaction_id"] for a in sorted_res["anomalies"]] == [
        a["transaction_id"] for a in reversed_res["anomalies"]
    ]
    assert not any(
        a["transaction_id"] == "US-0" and "new_merchant_large_spend" in a["rules_triggered"]
        for a in reversed_res["anomalies"]
    )
    late = next(a for a in reversed_res["anomalies"] if a["transaction_id"] == "US-LATE")
    assert "new_merchant_large_spend" in late["rules_triggered"]


# ==============================================================================
# Explainability & Severity Classification Tests
# ==============================================================================

def test_anomaly_explanations_details_and_severity(mock_df: pd.DataFrame):
    """Each anomaly includes severity, structured explanation_details, and never says fraud."""
    res = detect_anomalies(mock_df)
    assert "Detected" in res["explanation"]
    assert "fraud" not in res["explanation"].lower()

    flight = next(a for a in res["anomalies"] if "SriLankan Airlines" in a["description"])
    assert flight["severity"] == "high"
    assert len(flight["explanation_details"]) == len(flight["rules_triggered"])
    for detail in flight["explanation_details"]:
        assert detail["rule"] in flight["rules_triggered"]
        assert detail["transaction_amount"] == 485000.0
        assert detail["baseline_value"] > 0
        assert detail["threshold"]
        assert "fraud" not in detail["why_flagged"].lower()

    # Single duplicate rule -> medium severity
    dup = next(
        a
        for a in res["anomalies"]
        if "Ministry of Crab" in a["description"] and a["rules_triggered"] == ["duplicate_charge"]
    )
    assert dup["severity"] == "medium"
    assert dup["explanation_details"][0]["rule"] == "duplicate_charge"

    # Single new_merchant_large_spend at ~2.67x (z < 3.0, below IQR fence) -> low severity
    low_df = pd.DataFrame(
        [
            {
                "transaction_id": f"L-{i}",
                "transaction_date": f"2026-05-{i+1:02d}",
                "description": "Regular Shop",
                "amount": amt,
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            }
            for i, amt in enumerate([400.0, 2600.0, 600.0, 2400.0, 800.0, 2200.0])
        ]
        + [
            {
                "transaction_id": "L-NEW",
                "transaction_date": "2026-05-20",
                "description": "New Boutique",
                "amount": 4000.0,  # 2.67x mean (1,500), z = 2.78 < 3.0 -> only new_merchant_large_spend
                "currency": "LKR",
                "transaction_type": "expense",
                "category": "Shopping",
            }
        ]
    )
    low_res = detect_anomalies(low_df)
    low_alert = next(a for a in low_res["anomalies"] if a["transaction_id"] == "L-NEW")
    assert low_alert["rules_triggered"] == ["new_merchant_large_spend"]
    assert low_alert["severity"] == "low"



