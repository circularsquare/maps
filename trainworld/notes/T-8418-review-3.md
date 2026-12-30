No faults found. I read the mends in `tw/t8418` and ran nothing.
- **(1) Message: PASS.** `cycle.rs:1480` always gives a late refusal `turn: false` and the next stop, and `stop + 1` stays in range on both runs. `late_on_lap` now keeps the earliest late hop (`:1006`), as `late_hop` does. The search can still name a later hop if the first is late only on the chosen lap (`cut_off.rs:76`); that hop is late too.
- **Still possible, not from this diff:** `gap.rs:1008` can say "can't turn back" before the search is asked, but only where a stopped line's stored path is really broken.
- **(2) Shortcut: PASS.** Cached time minus the largest seed is a true lower bound on `direct_s`: same start, turn cost and top speed, over a superset of the track. So `aims.rs:62` can't pass a late hop. An infinite seed gives 0 and asks `direct_s`; an unreachable stop passes, as it did before.
- **Tables:** none is built when the cached time proves the hop is within an hour. Hops with a waypoint never get here, so `aims[k]` is always seeded at the stop itself.
- **(2) `fastest_hop` order: PASS, one limit.** Free crossovers skip running time (`cut_off.rs:139`), so the result can exceed the old free-crossover figure. It can't exceed the real least time, since distance over top speed never overstates real running, so it can't refuse a hop that is really on time. The comment at `:125` covers only reopening, not this.
- **Tests:** `cycle_tests.rs:489` checks the message for both runs and both search lengths, on a two-stop line only. No test has two late hops or an infinite seed.
VERDICT: PASS
