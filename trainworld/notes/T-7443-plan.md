# T-7443: calls made while it was built (it had no plan)

- R27 as written, no rewording: a train reverses E (its length plus 40 m) past a switch on any built track, or at the track's end where that comes sooner. The refusal of stretches that end at a track end goes.
- After the review (findings 1 and 2): `reversal` in shunt.rs, with a small enum, is the one place that says what a stored reversal is (a shunt that holds E, one too short, or neither). `shunts`, `shunt_spans`, `shunt_len_at`, `shunt_short`, `path_time`, `line_windows`, `turn_nodes` (route_search.rs) and `far_end_turns` (validate.rs) read it.
- `shunt_walk` goes back and tries the next leg, by a recursive helper, within `WALK_LEGS` and the cycle check: a short stub met first hid a longer branch.
- Four older tests change their setup, none its expected result: a crossover 220 m from the end instead of 250; the teardrop's single tail 100 m instead of 400 (`short_tail`), twice; two far branches planned instead of built, because trains now reverse on a built one and the line needs no new crossover (R27 with D1; accepted).
- R27's test cell is at its five: the new test takes `reach_double_line`'s place there; that test stays.
- The hop table still knows no shunts, on through track before and on dead ends now. Not changed here.
- Seoul day 26 line 2 gets 7 s quicker and isn't running; nothing to pin.
