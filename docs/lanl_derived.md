# Derived Datasets

Created: 2026-11-06

auth.txt is big (1,051,430,459 entries, ~70 GB), derived datasets useful for
sandboxing/debugging on systems with limited memory.

## smoke

First N auth rows (default 200,000 entries). Just a smaller dataset to test
things on.

## redteam_auth

Rows matching an event in redteam.txt (702 entries)

## compromised_users

Full auth history for users named in redteam.txt (19,745,561 entries)

## benign_sample

Deterministic 1/N sample of all other rows (default 1/1,000 -> 1,032,200 entries).

## failures

Rows with failed authentication outcomes (12,840,308 entries)
