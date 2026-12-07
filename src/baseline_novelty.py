#!/usr/bin/env python3
"""Novelty baseline over (src_comp, dst_comp, auth_type) triples.

Anti-join detector -> test triples NOT IN train triple set.

Alert tiers:
  tier 0: (dst_comp, auth_type) unseen in train
  tier 1: (dst_comp, auth_type) seen in train, src_comp new

Schema (from make_subsets.py):
  time, src_user, dst_user, src_comp, dst_comp, auth_type,
  logon_type, auth_orientation, outcome, label
"""
import polars as pl

from timesplit import train_window, eval_window

TRIPLE_KEYS = ("src_comp", "dst_comp", "auth_type")
PAIR_KEYS = ("dst_comp", "auth_type")

# Read only needed columns
NEEDED = ("time", "src_user", "src_comp", "dst_comp", "auth_type", "label")


def train_vocab(frame, split, keys=TRIPLE_KEYS):
    """Unique key combinations seen before split."""
    return (train_window(frame, split)
            .select(keys)
            .unique())


def novel_events(frame, seen, split, keys=TRIPLE_KEYS):
    """Test rows (time >= split) whose key combination is absent from seen.

    Alert on every occurrence (not just on first)
    """
    return (eval_window(frame, split)
            .join(seen, on=keys, how="anti"))


def assign_tier(alerts, seen_pairs, keys=PAIR_KEYS):
    """Tag each alert with tier:

    tier 0: (dst_comp, auth_type) unseen in train
    tier 1: (dst_comp, auth_type) seen in train, src_comp new
    """
    tier_1_pairs = seen_pairs.with_columns(tier=pl.lit(1))
    tier = pl.col("tier").fill_null(0)  # pair unseen in train

    return (alerts
            .join(tier_1_pairs, on=keys, how="left")
            .with_columns(tier))


def count_dest_users(frame, split, user_col="src_user", dest_col="dst_comp"):
    """Distinct source users per destination in the train window.

    Fewer users -> rarer host -> more sus. Unseen host gets no row.
    """
    return (train_window(frame, split)
            .group_by(dest_col)
            .agg(train_dest_users=pl.col(user_col).n_unique()))


def rank_alerts(alerts, dest_user_counts, dest_col="dst_comp"):
    """Order alerts by score, ties broken by time.

    score = (1 - tier) + 1 / (1 + distinct train users of the destination)

    tier 0 (pair also novel): score in (1, 2], unseen host score = 2
    tier 1 (only src is new): score in (0, 0.5]
    
    Within a tier, popular hosts score lowest.
    """
    n_users = pl.col("train_dest_users").fill_null(0)
    rarity = 1 / (1 + n_users)
    tier_bonus = 1 - pl.col("tier")  # tier 0 always outscores tier 1
    score = (tier_bonus + rarity).alias("score")

    return (alerts
            .join(dest_user_counts, on=dest_col, how="left")
            .with_columns(n_users, score)
            .sort(           ["score",    "time"],
                  descending=[True,       False]))


def detect_novel(events, split):
    """Ranked novelty alerts for the test window."""
    seen_triples = train_vocab(events, split)
    seen_pairs = train_vocab(events, split, keys=PAIR_KEYS)
    dest_user_counts = count_dest_users(events, split)

    alerts = novel_events(events, seen_triples, split)
    tiered = assign_tier(alerts, seen_pairs)

    return rank_alerts(tiered, dest_user_counts)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from evaluate import recall_at_budget
    from timesplit import FIRST_REDTEAM_TIME, split_time_from_fraction

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="labeled auth subset (.csv or .csv.gz)")
    parser.add_argument("--split-fraction", type=float, default=None,
                        help="train/test split at this fraction of the time range "
                             "(0-1); default is the first red team event")
    args = parser.parse_args()

    events = pl.scan_csv(args.input).select(NEEDED)
    if args.split_fraction is None:
        split = FIRST_REDTEAM_TIME
    else:
        split = split_time_from_fraction(events, args.split_fraction)

    ranked_alerts = detect_novel(events, split).collect()

    out_path = Path("outputs/novelty_alerts.csv")
    out_path.parent.mkdir(exist_ok=True)
    ranked_alerts.write_csv(out_path)

    is_redteam = pl.col("label") == 1
    n_events, n_redteam = (eval_window(events, split)
                           .select(pl.len(), is_redteam.sum())
                           .collect()
                           .row(0))
    n_caught = ranked_alerts.filter(is_redteam).height
    recall = n_caught / n_redteam if n_redteam else 0.0

    print(f"test {n_events} rows; {ranked_alerts.height} alerts; "
          f"red team caught {n_caught}/{n_redteam} ({recall:.1%}) at unlimited budget")
    print(f"ranked alerts written to {out_path}")

    pl.Config.set_tbl_hide_dataframe_shape(True)

    # tier 0 alone is the (dst_comp, auth_type) pair detector
    print("\nalerts / red team caught by tier")
    print(ranked_alerts
          .group_by("tier")
          .agg(alerts=pl.len(), caught=is_redteam.sum())
          .sort("tier"))

    # per-day budget -> analyst-facing metric
    print(f"\nper-day recall@budget (denominator: {n_redteam} red team)")
    print(recall_at_budget(ranked_alerts, n_redteam))

    print("\ntop alerts:")
    print(ranked_alerts
          .select("time", "src_comp", "dst_comp", "auth_type", "tier", "score", "label")
          .head(10))
