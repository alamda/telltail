import polars as pl

from baseline_novelty import (
    PAIR_KEYS,
    assign_tier,
    count_dest_users,
    rank_alerts,
    novel_events,
    train_vocab,
)
from evaluate import recall_at_budget

COLUMNS = ["time", "src_user", "src_comp", "dst_comp", "auth_type", "label"]
SCHEMA = {"time": pl.Int64, "src_user": pl.Utf8, "src_comp": pl.Utf8,
          "dst_comp": pl.Utf8, "auth_type": pl.Utf8, "label": pl.Int64}


def auth_lazy_frame(rows):
    """rows: (time, src_user, src_comp, dst_comp, auth_type, label) -> LazyFrame."""
    data = {col: [row[i] for row in rows] for i, col in enumerate(COLUMNS)}
    return pl.LazyFrame(data, schema=SCHEMA)


def triple_frame(triples):
    """(src_comp, dst_comp, auth_type) tuples -> train_vocab output."""
    return pl.LazyFrame(
        {"src_comp": [t[0] for t in triples],
         "dst_comp": [t[1] for t in triples],
         "auth_type": [t[2] for t in triples]},
        schema={"src_comp": pl.Utf8, "dst_comp": pl.Utf8, "auth_type": pl.Utf8},
    )


def pair_frame(pairs):
    """(dst_comp, auth_type) tuples -> train_vocab(keys=PAIR_KEYS) output."""
    return pl.LazyFrame(
        {"dst_comp": [p[0] for p in pairs], "auth_type": [p[1] for p in pairs]},
        schema={"dst_comp": pl.Utf8, "auth_type": pl.Utf8},
    )


def test_train_vocab_dedupes_before_split():
    frame = auth_lazy_frame([(1, "U1", "C1", "C2", "Kerberos", 0),
                             (2, "U1", "C1", "C2", "Kerberos", 0),
                             (99, "U1", "C1", "C9", "NTLM", 1)])
    triples = train_vocab(frame, split=50).collect()
    assert list(zip(triples["src_comp"], triples["dst_comp"],
                    triples["auth_type"])) == [("C1", "C2", "Kerberos")]


def test_train_vocab_custom_keys():
    # pair backoff key: (dst_comp, auth_type) collapses across src_comp
    frame = auth_lazy_frame([(1, "U1", "C1", "C2", "Kerberos", 0),
                             (2, "U1", "C7", "C2", "Kerberos", 0)])
    pairs = train_vocab(frame, split=99, keys=PAIR_KEYS).collect()
    assert list(zip(pairs["dst_comp"], pairs["auth_type"])) == [("C2", "Kerberos")]


def test_score_flags_only_unseen_triples():
    frame = auth_lazy_frame([(1, "U1", "C1", "C2", "Kerberos", 0),
                             (2, "U1", "C1", "C9", "Kerberos", 1)])
    alerts = novel_events(frame, triple_frame([("C1", "C2", "Kerberos")]),
                          split=0).collect()
    assert alerts["dst_comp"].to_list() == ["C9"]


def test_score_new_auth_type_on_known_pair_is_alert():
    # same src+dst but a new auth_type is an unseen triple
    frame = auth_lazy_frame([(1, "U1", "C1", "C2", "NTLM", 1)])
    alerts = novel_events(frame, triple_frame([("C1", "C2", "Kerberos")]),
                          split=0).collect()
    assert alerts["auth_type"].to_list() == ["NTLM"]


def test_score_excludes_train_window():
    frame = auth_lazy_frame([(5, "U1", "C1", "C9", "Kerberos", 0),
                             (15, "U1", "C1", "C9", "Kerberos", 1)])
    alerts = novel_events(frame, triple_frame([]), split=10).collect()
    assert alerts["time"].to_list() == [15]


def test_assign_tier_pair_novel_is_zero():
    alerts = auth_lazy_frame([(60, "U1", "C1", "C2", "NTLM", 1)])
    tiered = assign_tier(alerts, pair_frame([("C2", "Kerberos")])).collect()
    assert tiered["tier"].to_list() == [0]


def test_assign_tier_seen_pair_is_one():
    # only src_comp is new; (dst_comp, auth_type) already seen in train
    alerts = auth_lazy_frame([(60, "U1", "C7", "C2", "Kerberos", 1)])
    tiered = assign_tier(alerts, pair_frame([("C2", "Kerberos")])).collect()
    assert tiered["tier"].to_list() == [1]


def test_count_dest_users_counts_distinct_train_users():
    frame = auth_lazy_frame([(1, "U1", "C1", "C2", "Kerberos", 0),
                             (2, "U1", "C1", "C2", "Kerberos", 0),
                             (3, "U2", "C3", "C2", "Kerberos", 0),
                             (99, "U1", "C1", "C9", "NTLM", 1)])
    dest_user_counts = count_dest_users(frame, split=50).collect().sort("dst_comp")
    # only C2 shows up in train, with 2 unique users
    assert dest_user_counts.rows() == [("C2", 2)]


def test_rank_alerts_tier_outranks_rarity():
    # tier 0 on a popular dst still beats tier 1 on a rare dst
    dest_user_counts = pl.LazyFrame({"dst_comp": ["C2", "C9"], "train_dest_users": [9, 1]},
                                    schema={"dst_comp": pl.Utf8, "train_dest_users": pl.Int64})
    alerts = pl.LazyFrame(
        {"time": [60, 70], "dst_comp": ["C2", "C9"], "tier": [0, 1]},
        schema={"time": pl.Int64, "dst_comp": pl.Utf8, "tier": pl.Int64},
    )
    ranked = rank_alerts(alerts, dest_user_counts).collect()
    assert ranked["dst_comp"].to_list() == ["C2", "C9"]
    assert ranked["tier"].to_list() == [0, 1]


def test_rank_alerts_rare_dest_first_within_tier():
    dest_user_counts = pl.LazyFrame({"dst_comp": ["C2"], "train_dest_users": [2]},
                                    schema={"dst_comp": pl.Utf8, "train_dest_users": pl.Int64})
    alerts = pl.LazyFrame(
        {"time": [60, 70], "dst_comp": ["C2", "C9"], "tier": [0, 0]},
        schema={"time": pl.Int64, "dst_comp": pl.Utf8, "tier": pl.Int64},
    )
    ranked = rank_alerts(alerts, dest_user_counts).collect()
    # C9 is new dest, ranks higher than previously seen C2
    assert ranked["dst_comp"].to_list() == ["C9", "C2"]
    assert ranked["score"].to_list() == [2.0, 1 + 1 / 3]


def test_rank_alerts_ties_broken_by_time():
    dest_user_counts = pl.LazyFrame({"dst_comp": ["C1"], "train_dest_users": [1]},
                                    schema={"dst_comp": pl.Utf8, "train_dest_users": pl.Int64})
    alerts = pl.LazyFrame(
        {"time": [70, 60], "dst_comp": ["C9", "C8"], "tier": [0, 0]},
        schema={"time": pl.Int64, "dst_comp": pl.Utf8, "tier": pl.Int64},
    )
    ranked = rank_alerts(alerts, dest_user_counts).collect()
    assert ranked["time"].to_list() == [60, 70]


def test_tier_outranks_rarity_in_evaluate_recall_at_budget():
    # red team: tier 0 on a popular dst; benign: tier 1 on a rare dst
    dest_user_counts = pl.LazyFrame({"dst_comp": ["C2", "C9"], "train_dest_users": [9, 1]})
    alerts = pl.LazyFrame({"time": [60, 70], "dst_comp": ["C2", "C9"],
                           "tier": [0, 1], "label": [1, 0]})
    ranked = rank_alerts(alerts, dest_user_counts).collect()
    table = recall_at_budget(ranked, total_redteam=1, budgets=[1])
    assert table["n_true_positives"].to_list() == [1]
