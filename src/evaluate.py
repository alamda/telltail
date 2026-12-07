#!/usr/bin/env python3
"""Per-day recall at a fixed alert budget, for any detector's scored alerts.

recall@budget = n_true_positives / total_redteam
n_true_positives: red team events in each day's top budget alerts, all days pooled

--verbose: global top-N (no per-day cap) comparison

Input is a detector's scored alerts (time, score, label, ...).
"""
import polars as pl

DAY_SECONDS = 86400
DEFAULT_BUDGETS = (10, 25, 50, 100)


def _ranked_within_day(scored, time_col, score_col, day_seconds):
    """Add 'day' and 'day_rank'. 0-based, highest score first, earliest event first on ties."""
    day = (pl.col(time_col) // day_seconds).alias("day")
    rank_in_day = pl.int_range(pl.len()).over("day").alias("day_rank")

    return (scored
            .with_columns(day)
            .sort(              "day",  score_col,  time_col,
                  descending=[  False,  True,       False])
            .with_columns(rank_in_day))


def _ratio(num, den):
    """num / den, or 0.0 when den is 0"""
    return num / den if den else 0.0


def recall_at_budget(scored, total_redteam, budgets=DEFAULT_BUDGETS, *,
                     time_col="time", score_col="score", label_col="label",
                     day_seconds=DAY_SECONDS):
    """Per-day recall@budget table.

    scored: event rows with time, score, label columns, one row per scored event.
    total_redteam: test-window red team count.

    Returns frame: budget, n_alerts, n_true_positives, n_false_positives,
    recall, precision.
    """
    ranked = _ranked_within_day(scored, time_col, score_col, day_seconds)
    rows = []
    
    for budget in budgets:
        alerts_within_budget = ranked.filter(pl.col("day_rank") < budget)
        n_alerts = alerts_within_budget.height
        n_true_positives = alerts_within_budget.filter(pl.col(label_col) == 1).height
        n_false_positives = n_alerts - n_true_positives

        recall = _ratio(n_true_positives, total_redteam)
        precision = _ratio(n_true_positives, n_alerts)

        rows.append({"budget": budget,
                     "n_alerts": n_alerts,
                     "n_true_positives": n_true_positives,
                     "n_false_positives": n_false_positives,
                     "recall": recall,
                     "precision": precision})

    return pl.DataFrame(rows)


def recall_at_budget_global(scored, total_redteam, budgets=DEFAULT_BUDGETS, *,
                            time_col="time", score_col="score", label_col="label",
                            day_seconds=DAY_SECONDS):
    """Global top-N recall: same total budget, no per-day cap.

    Not deployable (needs hindsight).
    
    global > per-day: red team bursts exceed daily cap
    global < per-day: noisy days crowd out attacks on quiet days
    global ~ per-day: neither effect dominates

    Returns frame: budget, total_alert_budget, n_alerts, n_true_positives,
    n_false_positives, recall, precision.
    """
    n_days = scored.select((pl.col(time_col) // day_seconds).n_unique()).item()
    ranked = scored.sort([score_col, time_col], descending=[True, False])
    rows = []
    
    for budget in budgets:
        total_alert_budget = budget * n_days
        
        alerts_within_budget = ranked.head(total_alert_budget)
        n_alerts = alerts_within_budget.height
        n_true_positives = alerts_within_budget.filter(pl.col(label_col) == 1).height
        n_false_positives = n_alerts - n_true_positives
        
        recall = _ratio(n_true_positives, total_redteam)
        precision = _ratio(n_true_positives, n_alerts)

        rows.append({"budget": budget,
                     "total_alert_budget": total_alert_budget,
                     "n_alerts": n_alerts,
                     "n_true_positives": n_true_positives,
                     "n_false_positives": n_false_positives,
                     "recall": recall,
                     "precision": precision})

    return pl.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    from timesplit import (FIRST_REDTEAM_TIME, split_time_from_fraction,
                           eval_window)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("alerts", help="scored alerts CSV (time, score, label)")
    parser.add_argument("--events", required=True,
                        help="labeled auth subset (.csv or .csv.gz), ground-"
                             "truth source for test-window red team count")
    parser.add_argument("--split-fraction", type=float, default=None,
                        help="train/test split at this fraction of the time range "
                             "(0-1); default is first red team event timestamp")
    parser.add_argument("--budgets", type=int, nargs="+",
                        default=list(DEFAULT_BUDGETS),
                        help="per-day alert budgets to report")
    parser.add_argument("--verbose", action="store_true",
                        help="also print global top-N comparison (no per-day cap)")
    args = parser.parse_args()

    # Read only needed columns. Full CSV can OOM.
    alerts = pl.scan_csv(args.alerts).select("time", "score", "label").collect()

    # Denominator is test-window red team count from events file
    events = pl.scan_csv(args.events)
    if args.split_fraction is None:
        split = FIRST_REDTEAM_TIME
    else:
        split = split_time_from_fraction(events, args.split_fraction)
    total = int(eval_window(events, split)
                .select((pl.col("label") == 1).sum()).collect().item())

    print(f"per-day recall@budget (denominator: {total} red team)")
    with pl.Config(tbl_hide_dataframe_shape=True):
        print(recall_at_budget(alerts, total, budgets=args.budgets))
    if args.verbose:
        print("\nglobal top-N comparison (same pooled budget, no per-day cap)")
        with pl.Config(tbl_hide_dataframe_shape=True):
            print(recall_at_budget_global(alerts, total, budgets=args.budgets))
