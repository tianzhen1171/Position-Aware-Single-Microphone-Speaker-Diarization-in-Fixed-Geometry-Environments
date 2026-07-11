# Current confirmed label policy

Status: `confirmed_current_policy`.

| source | normalized | main single-label evaluation | behavior |
|---|---|---|---|
| A | A | included | legal role |
| B | B | included | legal role |
| D | D | included | independent legal role D |
| NON_ABD | NON_ABD | included | legal non-A/B/D class |
| OTH | NON_ABD | included | confirmed equivalent alias |
| MULTI | MULTI_OVERLAP | excluded | retained in overlap diagnostic and excluded-duration accounting |
| empty | INVALID_UNSCORED | excluded | counted in invalid excluded duration |
| C | INVALID_UNKNOWN_LABEL | prohibited | C does not exist in this project; formal materialization/evaluation fails closed |

`MULTI_OVERLAP` must remain on the recording timeline. It cannot be mapped to
`NON_ABD` or silently dropped. Primary evaluation reports total duration,
evaluated single-label duration, excluded MULTI duration, excluded invalid
duration, uncovered duration, and evaluation coverage.

This policy supersedes all earlier unresolved-label and human-decision-blocked
wording in current operational documents. Historical reports retain their
original wording but must be marked stale/diagnostic.
