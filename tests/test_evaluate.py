import polars as pl

from evaluate import (
    _ranked_within_day,
    recall_at_budget,
    recall_at_budget_global,
)

DAY = 86400


def scored_events(rows):
    """rows: (time, score, label) tuples -> scored alerts frame."""
    cols = ["time", "score", "label"]
    
    # label: 0 = benign; 1 = red team
    return pl.DataFrame({c: [r[i] for r in rows] for i, c in enumerate(cols)},
                        schema={"time": pl.Int64, "score": pl.Float64,
                                "label": pl.Int64})


def test_day_rank_restarts_each_day_highest_score_first():
    ranked = _ranked_within_day(
        scored_events([(10, 0.1, 0), (20, 0.9, 0), (DAY + 5, 0.5, 0)]),
        "time", "score", DAY)
    rows = ranked.select("time", "day", "day_rank").rows()
    
    # day 0 reordered high score first; day 1 restarts the rank at 0.
    assert rows == [(20, 0, 0), (10, 0, 1), (DAY + 5, 1, 0)]


def test_day_rank_breaks_ties_by_time_ascending():
    ranked = _ranked_within_day(
        scored_events([(30, 0.5, 0), (10, 0.5, 0), (20, 0.5, 0)]),
        "time", "score", DAY)
    
    assert ranked.select("time").to_series().to_list() == [10, 20, 30]


def test_recall_at_budget_caps_alerts_per_day():
    # day 0: red team event sits at rank 1, caught only at budget >= 2.
    # day 1: lone red team event, always caught.
    scored = scored_events([(10, 0.9, 0), (20, 0.8, 1), (30, 0.1, 0), (DAY + 5, 0.5, 1)])
    table = recall_at_budget(scored, total_redteam=2, budgets=[1, 2])
    
    assert table.filter(pl.col("budget") == 1)["recall"].item() == 0.5
    assert table.filter(pl.col("budget") == 2)["recall"].item() == 1.0


def test_recall_at_budget_n_alerts_short_on_sparse_day():
    # day 0 has 2 rows; a budget of 5 cannot use more than the 2 available.
    table = recall_at_budget(scored_events([(10, 0.9, 0), (20, 0.8, 0)]),
                             total_redteam=1, budgets=[5])
    
    assert table["n_alerts"].item() == 2


def test_recall_at_budget_denominator_is_total_redteam():
    # alerts carry 1 labeled row but the true test window held 4 red team.
    table = recall_at_budget(scored_events([(10, 0.9, 1)]), total_redteam=4, budgets=[1])
    
    assert table["recall"].item() == 0.25


def test_recall_at_budget_recall_zero_without_redteam():
    table = recall_at_budget(scored_events([(10, 0.9, 0)]), total_redteam=0, budgets=[1])
    
    assert table["recall"].item() == 0.0


def test_recall_at_budget_counts_and_precision_pool_across_days():
    # day 0 top-2 = one red + one benign. day 1: one red.
    # Pooled: 2 true positives of 3 alerts.
    scored = scored_events([(10, 0.9, 0), (20, 0.8, 1), (30, 0.1, 0), (DAY + 5, 0.5, 1)])
    row = recall_at_budget(scored, total_redteam=2, budgets=[2]).filter(
        pl.col("budget") == 2)
    
    assert row["n_alerts"].item() == 3       # 2 on day 0, 1 on day 1
    assert row["n_true_positives"].item() == 2
    assert row["n_false_positives"].item() == 1   # n_alerts - n_true_positives
    assert abs(row["precision"].item() - 2 / 3) < 1e-12


def test_recall_at_budget_precision_zero_without_scored_events():
    table = recall_at_budget(scored_events([]), total_redteam=1, budgets=[5])
    
    assert table["precision"].item() == 0.0
    assert table["n_false_positives"].item() == 0


def test_recall_at_budget_global_pools_budget_over_days():
    # budget 1 * 2 days = top 2 overall, both day 0 (0.9 benign, 0.8 red team).
    # day 1 red team event is missed in global, caught in per-day ranking.
    scored = scored_events([(10, 0.9, 0), (20, 0.8, 1), (30, 0.1, 0), (DAY + 5, 0.5, 1)])
    table = recall_at_budget_global(scored, total_redteam=2, budgets=[1])
    
    assert table["total_alert_budget"].item() == 2
    assert table["recall"].item() == 0.5
