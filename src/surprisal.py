#!/usr/bin/env python3
"""Per-user surprisal under Dirichlet-smoothed per-axis categoricals.

Score each auth by negative log-prob under a per-user model of normal behavior.
If user's history is sparse, model is Dirichlet smoothed towards population.

Training is two passes over the train window:
  pass 1: tally histograms per axis.
  pass 2: per-user surprisal moments for z-standardization.

Docstring notation -> code names, per axis (edge or auth):
  c_u(x)   count_user_*      times user u produced value x in train
  c(x)     count_pop_*       times anyone produced x in train
  n_u      n_events_user     user u's train events
  N        n_events_pop      all train events
  V        vocab_size_*      distinct train values on the axis
  w_u      _user_weight()    n_u/(n_u + mu), trust in the user's own history
  w_pop    w_pop             1 - w_u
  s        surprisal         -log p
  H        entropy           mean surprisal

Schema (from make_subsets.py):
  time, src_user, dst_user, src_comp, dst_comp, auth_type,
  logon_type, auth_orientation, outcome, label
"""
from dataclasses import dataclass

import polars as pl

USER = "src_user"
EDGE_KEYS = ("src_comp", "dst_comp")
WINDOW_SECONDS = 3600  # trailing window for windowed-mean observable, 1 hour

# Used columns
NEEDED = ("time", USER, *EDGE_KEYS, "auth_type", "label")


@dataclass
class CountTables:
    """Train-window histograms for surprisal model (raw counts)."""
    # over all users
    pop_edge: pl.DataFrame     # (src_comp, dst_comp)
    pop_auth: pl.DataFrame     # auth_type

    # add user key
    user_edge: pl.DataFrame    # (src_user, src_comp, dst_comp)
    user_auth: pl.DataFrame    # (src_user, auth_type)
    user_totals: pl.DataFrame

    n_events_pop: int          # total train events
    vocab_size_edge: int       # distinct edges
    vocab_size_auth: int       # distinct auth_types


@dataclass
class Hyperparams:
    """Per-axis additive smoothing (alpha) and Dirichlet prior strength (mu).

    Edges are sparser than auth types -> mu_edge > mu_auth.
    """
    # edge axis (src_comp, dst_comp)
    alpha_edge: float = 0.5
    mu_edge: float = 20.0
    # auth_type axis
    alpha_auth: float = 0.5
    mu_auth: float = 5.0


def _count_by(train, keys):
    """Count rows per key combination."""
    return train.group_by(list(keys)).agg(pl.len().alias("count"))


def _population_prob(count_pop, n_events_pop, vocab_size, alpha):
    """Add-alpha population estimate over the train vocab.

    p_pop(x) = (c(x) + alpha)/(N + alpha*V)
    """
    return (count_pop + alpha) / (n_events_pop + alpha * vocab_size)


def _user_weight(n_events_user, mu):
    """Trust in the user's own history: w_u = n_u/(n_u + mu)."""
    return n_events_user / (n_events_user + mu)


def _dirichlet_prob(count_user, n_events_user, p_pop, mu):
    """Dirichlet prior smoothing of the user distribution toward the population.

    p_u(x) = (c_u(x) + mu*p_pop(x))/(n_u + mu) = w_u*c_u(x)/n_u + w_pop*p_pop(x)

    Users with n_u=0 collapse to p_pop.
    """
    return (count_user + mu * p_pop) / (n_events_user + mu)


def count_tables(train):
    """Build all train-window count tables."""
    train = train.lazy()

    pop_edge = _count_by(train, EDGE_KEYS)
    pop_auth = _count_by(train, ("auth_type",))

    user_edge = _count_by(train, (USER, *EDGE_KEYS))
    user_auth = _count_by(train, (USER, "auth_type"))
    user_totals = train.group_by(USER).agg(pl.len().alias("n_events_user"))

    pop_edge, pop_auth, user_edge, user_auth, user_totals = pl.collect_all(
        [pop_edge, pop_auth, user_edge, user_auth, user_totals])

    return CountTables(
        pop_edge=pop_edge, pop_auth=pop_auth,
        user_edge=user_edge, user_auth=user_auth,
        user_totals=user_totals,
        n_events_pop=pop_edge["count"].sum(),
        vocab_size_edge=pop_edge.height,
        vocab_size_auth=pop_auth.height,
    )


def event_surprisal(events, counts, hyperparams=Hyperparams()):
    """Per-event surprisal: s = -log p_u(edge) - log p_u(auth).

    Runs on train (to fit moments) and on test (to score). Pass the same fitted
    `counts` to both.
    """
    # Rename each table's "count" so joined columns don't collide
    user_edge = counts.user_edge.lazy().rename({"count": "count_user_edge"})
    pop_edge = counts.pop_edge.lazy().rename({"count": "count_pop_edge"})
    user_auth = counts.user_auth.lazy().rename({"count": "count_user_auth"})
    pop_auth = counts.pop_auth.lazy().rename({"count": "count_pop_auth"})
    user_totals = counts.user_totals.lazy()

    # Left-join count tables onto logged events.
    joined = (
        events.lazy()
        .join(user_edge, on=[USER, *EDGE_KEYS], how="left")
        .join(pop_edge, on=list(EDGE_KEYS), how="left")
        .join(user_auth, on=[USER, "auth_type"], how="left")
        .join(pop_auth, on="auth_type", how="left")
        .join(user_totals, on=USER, how="left")
    )

    # Values unseen in train get count 0.
    count_cols = ["count_user_edge", "count_pop_edge",
                  "count_user_auth", "count_pop_auth", "n_events_user"]
    joined = joined.with_columns(pl.col(count_cols).fill_null(0))

    n_events_user = pl.col("n_events_user")

    # Dirichlet smoothing
    p_pop_edge = _population_prob(pl.col("count_pop_edge"), counts.n_events_pop,
                                  counts.vocab_size_edge, hyperparams.alpha_edge)
    p_user_edge = _dirichlet_prob(pl.col("count_user_edge"), n_events_user,
                                  p_pop_edge, hyperparams.mu_edge)

    p_pop_auth = _population_prob(pl.col("count_pop_auth"), counts.n_events_pop,
                                  counts.vocab_size_auth, hyperparams.alpha_auth)
    p_user_auth = _dirichlet_prob(pl.col("count_user_auth"), n_events_user,
                                  p_pop_auth, hyperparams.mu_auth)

    surprisal = -p_user_edge.log() - p_user_auth.log()

    return joined.with_columns(p_user_edge=p_user_edge,
                               p_user_auth=p_user_auth,
                               surprisal=surprisal)


@dataclass
class Moments:
    """Per-user surprisal center/scale, with pooled-train fallback for users
    absent from train."""
    per_user: pl.DataFrame   # src_user: center, scale
    pooled_center: float
    pooled_scale: float


def _center_scale(method):
    """(center, scale) aggregation over surprisal column."""
    surprisal = pl.col("surprisal")

    if method == "mad": # default, robust to right-skewed tail
        center = surprisal.median()
        scale = 1.4826 * (surprisal - surprisal.median()).abs().median()
    elif method == "meanstd":   # strongly affected by outliers
        center = surprisal.mean()
        scale = surprisal.std()
    else:
        raise ValueError(f"unknown method {method!r}")

    return center.alias("center"), scale.alias("scale")


def _pop_axis_moments(pop_counts, n_events_pop, vocab_size, alpha):
    """Analytic population surprisal moments (single axis).

    p_pop(x) = (c(x) + alpha)/(N + alpha*V)
    s_pop(x) = -log p_pop(x), energy of x under the population model

    H        = sum_x p_pop(x)*s_pop(x)
    M2       = sum_x p_pop(x)*s_pop(x)^2
    """
    p_pop = _population_prob(pl.col("count"), n_events_pop, vocab_size, alpha)
    pop_dist = pop_counts.with_columns(p_pop=p_pop, surprisal_pop=-p_pop.log())

    p, s = pl.col("p_pop"), pl.col("surprisal_pop")

    entropy_pop, meansq_pop = pop_dist.select(
        entropy_pop=(p * s).sum(),
        meansq_pop=(p * s ** 2).sum(),
    ).row(0)

    return pop_dist, entropy_pop, meansq_pop


def _user_axis_moments(user_counts, pop_dist, axis_keys, user_totals, mu,
                       entropy_pop, meansq_pop):
    """Analytic per-user mean and mean-square surprisal (single axis).

    Unseen x (c_u(x)=0): p_u(x) = w_pop*p_pop(x), s_u(x) = s_pop(x) - log w_pop

    Start from all-unseen baseline, closed form from population moments:
        mean    = w_pop*(H-L)
        meansq  = w_pop*(M2 - 2*L*H + L^2),     L = log w_pop
    then for each seen x swap each unseen term for the actual observed term.

    Returns a frame src_user -> mean_surprisal, meansq_surprisal.
    """
    # 1. One row per (user, seen_x): c_u(x), n_u, p_pop(x), s_pop(x)
    seen = (user_counts.lazy()
            .join(user_totals.lazy(), on=USER, how="left")
            .join(pop_dist.select(*axis_keys, "p_pop", "surprisal_pop").lazy(),
                  on=list(axis_keys), how="left")
            )

    # 2. Per row: x's term under the user model, and as if x were unseen
    n_events_user = pl.col("n_events_user")
    p_user = _dirichlet_prob(pl.col("count"), n_events_user, pl.col("p_pop"), mu)

    w_pop = 1 - _user_weight(n_events_user, mu)
    log_w_pop = w_pop.log()

    p_pop, s_pop = pl.col("p_pop"), pl.col("surprisal_pop")

    seen = seen.with_columns(
            p_user=p_user,
            surprisal_user=-p_user.log(),
            p_unseen=w_pop * p_pop,
            surprisal_unseen=s_pop - log_w_pop)

    # 3. Per user: sum of (actual - unseen) over seen_x
    p_u, s_u = pl.col("p_user"), pl.col("surprisal_user")
    p_unseen, s_unseen = pl.col("p_unseen"), pl.col("surprisal_unseen")

    seen_deltas = seen.group_by(USER).agg(
            delta_mean=(p_u * s_u - p_unseen * s_unseen).sum(),
            delta_meansq=(p_u * s_u**2 - p_unseen * s_unseen**2).sum(),
            n_events_user=n_events_user.first()) # constant per user

    # 4. All-unseen baseline + deltas for seen
    delta_mean, delta_meansq = pl.col("delta_mean"), pl.col("delta_meansq")

    mean_s = w_pop * (entropy_pop - log_w_pop) + delta_mean
    meansq_s = (w_pop * (meansq_pop
                         - 2*log_w_pop * entropy_pop
                         + log_w_pop**2)
                + delta_meansq)

    return seen_deltas.select(USER,
                              mean_surprisal=mean_s,
                              meansq_surprisal=meansq_s)


def fit_moments_analytic(counts, hyperparams=Hyperparams()):
    """Fitted model per-user center/scale (no resampling).

    center = mean surprisal under the user's model (entropy, internal energy
    analog)

    scale = sqrt(variance of surprisal) (varentropy, heat capacity
    analog)
    """
    pop_dist_edge, entropy_pop_edge, meansq_pop_edge = _pop_axis_moments(
        pop_counts=counts.pop_edge,
        n_events_pop=counts.n_events_pop,
        vocab_size=counts.vocab_size_edge,
        alpha=hyperparams.alpha_edge)

    pop_dist_auth, entropy_pop_auth, meansq_pop_auth = _pop_axis_moments(
        pop_counts=counts.pop_auth,
        n_events_pop=counts.n_events_pop,
        vocab_size=counts.vocab_size_auth,
        alpha=hyperparams.alpha_auth)

    edge_moments = _user_axis_moments(
        user_counts=counts.user_edge,
        pop_dist=pop_dist_edge,
        axis_keys=EDGE_KEYS,
        user_totals=counts.user_totals,
        mu=hyperparams.mu_edge,
        entropy_pop=entropy_pop_edge,
        meansq_pop=meansq_pop_edge)

    auth_moments = _user_axis_moments(
        user_counts=counts.user_auth,
        pop_dist=pop_dist_auth,
        axis_keys=("auth_type",),
        user_totals=counts.user_totals,
        mu=hyperparams.mu_auth,
        entropy_pop=entropy_pop_auth,
        meansq_pop=meansq_pop_auth)

    # per-axis variance = meansq - mean^2
    # center and variance add across axes
    edge_moments = edge_moments.rename({"mean_surprisal": "mean_user_edge",
                                        "meansq_surprisal": "meansq_user_edge"})

    auth_moments = auth_moments.rename({"mean_surprisal": "mean_user_auth",
                                        "meansq_surprisal": "meansq_user_auth"})

    mean_user_edge = pl.col("mean_user_edge")
    mean_user_auth = pl.col("mean_user_auth")
    meansq_user_edge = pl.col("meansq_user_edge")
    meansq_user_auth = pl.col("meansq_user_auth")
    variance = pl.col("variance")

    per_user = (
        edge_moments.join(auth_moments, on=USER, how="full", coalesce=True)
        .with_columns(
            center=mean_user_edge + mean_user_auth,
            variance=(meansq_user_edge - mean_user_edge ** 2)
                     + (meansq_user_auth - mean_user_auth ** 2))
        .with_columns(scale=variance.clip(lower_bound=0.0) ** 0.5)
        .select(USER, "center", "scale")
        .collect())

    pooled_center = entropy_pop_edge + entropy_pop_auth

    pooled_variance = ((meansq_pop_edge - entropy_pop_edge ** 2)
                       + (meansq_pop_auth - entropy_pop_auth ** 2))

    return Moments(per_user, pooled_center, max(pooled_variance, 0.0) ** 0.5)


def fit_moments(train, counts, hyperparams=Hyperparams(), method="mad"):
    """Per-user surprisal center/scale from the train window."""
    if method == "analytic":
        # Compute surprisal from fitted model's distributions
        return fit_moments_analytic(counts, hyperparams)

    # Estimate surprisal empirically from train surprisals
    scored = event_surprisal(train, counts, hyperparams)
    center, scale = _center_scale(method)
    per_user = scored.group_by(USER).agg(center, scale).collect()
    pooled = scored.select(center, scale).collect()

    return Moments(per_user, pooled["center"][0], pooled["scale"][0])


def standardize(scored, moments, eps=1e-9):
    """Add z = (s - center)/(scale + eps), each user against their own normal."""
    pooled_center, pooled_scale = moments.pooled_center, moments.pooled_scale

    center, scale = pl.col("center"), pl.col("scale")
    surprisal = pl.col("surprisal")

    return (scored.join(moments.per_user.lazy(), on=USER, how="left")
            .with_columns(center=center.fill_null(pooled_center),
                          scale=scale.fill_null(pooled_scale))
            .with_columns(scale=scale.clip(lower_bound=pooled_scale))
            .with_columns(z=(surprisal - center) / (scale + eps)))


def window_observable(scored, window_seconds=WINDOW_SECONDS, temperature=None,
                      observable="mean"):
    """Attach z_win: an observable over the trailing per-user window (t - window_seconds, t]."""
    window_size = f"{int(window_seconds)}i"
    scored = scored.sort([USER, "time"])

    z = pl.col("z")

    if temperature is not None:
        T = float(temperature)

        if T <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")

        # Shift to prevent overflow
        z_max = z.max()
        mean_exp_z = (((z - z_max) / T).exp()
                      .rolling_mean_by("time", window_size=window_size))

        return scored.with_columns(
            z_win=(z_max + T * mean_exp_z.log()).over(USER))

    if observable == "mean": # default
        return scored.with_columns(
            z_win=z.rolling_mean_by("time", window_size=window_size).over(USER))

    if observable == "var": # heat capacity analog
        return scored.with_columns(
            z_win=z.rolling_var_by("time", window_size=window_size)
            .over(USER).fill_null(0.0))

    if observable == "distinct":
        distinct_triples = (
            scored.rolling(index_column="time", period=window_size, group_by=USER)
            .agg(pl.struct(*EDGE_KEYS, "auth_type").n_unique().alias("z_win"))
            .unique(subset=[USER, "time"], keep="first"))

        return scored.join(distinct_triples, on=[USER, "time"], how="left")

    raise ValueError(
        f"unknown observable {observable!r}, want 'mean', 'var', or 'distinct'")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from evaluate import recall_at_budget
    from timesplit import (FIRST_REDTEAM_TIME, split_time_from_fraction,
                           split_frame)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", help="labeled auth subset (.csv or .csv.gz)")
    parser.add_argument("--split-fraction", type=float, default=None,
                        help="train/test split at this fraction of the time range "
                             "(0-1); default is the first red team event")
    parser.add_argument("--method", choices=("mad", "meanstd", "analytic"),
                        default="mad",
                        help="per-user standardization estimator")
    args = parser.parse_args()

    events = pl.scan_csv(args.input).select(NEEDED)
    if args.split_fraction is None:
        split = FIRST_REDTEAM_TIME
    else:
        split = split_time_from_fraction(events, args.split_fraction)

    # train/test leak guard
    train, test = split_frame(events, split)

    counts = count_tables(train)
    moments = fit_moments(train, counts, method=args.method)
    scored = standardize(event_surprisal(test, counts), moments)
    # z -> recall@budget score column
    ranked = (scored.with_columns(score=pl.col("z"))
              .sort(["score", "time"], descending=[True, False])
              .collect())

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "surprisal_alerts.csv"
    ranked.write_csv(out_path)

    redteam = int((ranked["label"] == 1).sum())
    print(f"test {ranked.height} rows scored; {redteam} red team")
    print(f"ranked alerts written to {out_path}")

    print(f"\nper-day recall@budget (denominator: {redteam} red team)")
    with pl.Config(tbl_hide_dataframe_shape=True):
        print(recall_at_budget(ranked, redteam))

    print("\ntop alerts:")
    top = ranked.head(10).select("time", "src_user", "src_comp", "dst_comp",
                                 "auth_type", "surprisal", "score",
                                 "label")
    with pl.Config(tbl_rows=10, tbl_hide_dataframe_shape=True):
        print(top)
