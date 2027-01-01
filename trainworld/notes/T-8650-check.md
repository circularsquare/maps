# Check of T-8650 (T-5138-A4-plan.md as mended), 2027-01-01, by reading only, maps `1d10ac5fe`

- **Sharing a request under way: right.** With the pictures out of it, that list is at most one request old, the same gap as a window left open. My "ask again" isn't needed.
- **A late picture run, as the plan words it:** nothing of another account gets shown, but a run that waits its turn can start for the wrong one. `pictures` takes the account when it starts (`accountGames.ts:82`) and the list from its caller (`:81`).
  Today nothing waits between the two in `refreshAccountGames`. In a queue, a run for Alice that starts after Bob signs in asks for Alice's games as Bob: a 404 each, no picture, requests for nothing. Bob's pictures wait behind them.
  With an older list of the same account it stores today's picture under an old version's key, and the newer list fetches it again.
- **Simpler, and it covers both:** a run takes no list. It reads `accountList` and the account when it starts, and stops if the account changes, as now. The effect at `:157` starts the queue afresh, as it does `listing`. `settleNow` (`:153`) goes through the same queue, or a
  picture can still be fetched twice; add `#settleNow` to the files in `T-8650-plan.md`. Test: a run waits, the account changes, and no picture is asked for under the new one.
- **Out of date: nothing I found.** The readers' line numbers, the server's answers and the texts fit. One count in section 6: "as many `/games` as master" holds only if no second panel or delete question opens while pictures are coming. Master shares that request, the plan asks again.

VERDICT: simpler: a picture run reads the account and the list when it starts, and the start menu's pictures use the same queue
