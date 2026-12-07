# Baselines

Created: 2026-11-06

## Novelty Baseline

Was edge (src_comp, dst_comp, auth_type) seen in train dataset?
- Tier 0: (dst_comp, auth_type) not seen in train
- Tier 1: src_comp new, (dst_comp, auth_type) seen in train

Ranking/scoring:
- Tier 0 outranks Tier 1
- Rare destination outranks more popular dest
     * score = (1 - tier) + 1 / ( 1 + unique users for the dest in train )
- Earlier time outranks later time

## Isolation Forest Baseline

Anomalous events require fewer partitioning steps to isolate

Features: {auth_type, logon_type, auth_orientation, outcome,} <- one-hot
          hour of day, # of distinct destinations for the user

Hour of day is counted from LANL's t=0, an unspecified start time, so hour 0
is not necessarily midnight. The 24h cycle is still consistent.

One-hot encoding for anomaly detection -> lower cardinality features are better

auth.txt:    time, src_user, dst_user, src_comp, dst_comp, auth_type,
             logon_type, orient, outcome

1,ANONYMOUS LOGON@C586,ANONYMOUS LOGON@C586,C1250,C586,NTLM,Network,LogOn,Success

? Why not also track # of distinct sources for the user?

## Other Baselines?

? Characterizing the train set? Maybe other baselines would work better?
- TODO: method to stream & get stats on train data; not part of real-time
  anomaly detection, just for sandbox shenanigans
