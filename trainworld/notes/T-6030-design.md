Decision: A (the model is right; move the rule from `remove_at` into `share_ends` so every path gets it)

## Why A
- The canonical 1-stop exact line is `[[A Pinned], []]` (platforms.rs:904, a first click on a 0-stop line). A 1-station
  line with both sides is `[[A side 0], [A side 1]]`, two different platforms, two player facts (platforms.rs:909).
- A 2-stop line A-B under R22 is `[[A Auto (departing), B Pinned], [B Auto (departing), A Pinned]]`. Taking B off
  pops B's twin and leaves `[[A Auto], [A Pinned]]`: one platform stored twice. `departing` (both runs 2 stops or more)
  no longer calls run 0's copy a departing copy, so `end_pin` reads its own Auto and `line_visits` shows two rows for
  A, one of them "auto". On master the same removal left `[[A P], [A P]]`, also two copies, hidden only because both
  were pinned and `rows` dedups equal rows.
- Collapsing to `[[A Pinned], []]` is the stored-once rule at the length where `departing` stops applying: one copy,
  one pin, nothing derived, and the same shape as a line clicked up from nothing. Anything else keeps two copies
  (the builder's first try pinned both, which the close check rightly refused).
- t5416 is not brittle: it asserts what the panel reads (`line_visits` rows: one row for A, Pinned), the player's view.
  Keep it unchanged.
- The stop rule was for the shared-end model failing; here it met a shape the plan never listed (a 2-stop line
  shrinking to one) and extends to it cleanly. No back-out needed.

## The placement is the patch
- `remove_at` (runs.rs:296-300) is one of two ways in. `drop_station`, through `removal_runs` (lines.rs:1543, station
  delete or removal on an exact line) and onetrack.rs:273/:310, takes B off a 2-stop exact line the same way:
  `keep_dep` keeps A's departing copy with its arriving one, giving `[[A Auto], [A Pinned]]`, and `share_new_end`
  skips it (same node). Old saves holding master's `[[A P], [A P]]` also load as two copies.
- So the rule goes in the one writer of shared ends, `share_ends` (every `set_line` through `sync_stops`, and the new
  load calls), and the `remove_at` branch goes, leaving `remove_at`'s plain `runs[0].is_empty()` swap as on master.

## Paragraph for the top of T-6030-plan.md
> **Orchestrator call (12-10, after the close check):** a 2-stop exact line that loses a stop is left with one
> platform in both runs, run 0's copy Auto (it is no longer a departing copy: `departing` needs both runs 2 stops or
> more). That is one stop stored twice, so R22 covers it: in `share_ends`' open-line branch, when both runs are one
> stop on the same platform (`same_plat`), run 0 keeps the Pinned copy (Pinned beats Auto, else run 0's) and run 1
> empties, the shape a first click makes (platforms.rs:904). Two different platforms of one station (a 1-station line
> on both sides) are untouched. The builder's branch in `remove_at` goes; `drop_station` and loaded saves get the same
> rule through `share_ends`. t5416 `exact_clicks_from_zero_stops_as_the_app_reads_them` stays as it is (it checks the
> panel's rows). One pure test in runs_tests.rs: `share_ends` turns `[[A Auto], [A Pinned]]` and `[[A P], [A P]]` into
> `[[A Pinned], []]`, and leaves `[[A side 0], [A side 1]]` alone. track-rules.md R22 adds "a line of one stop stores it
> once, in run 0". Not a back-out under the stop rule: the shared-end model held; the plan missed this shape.

## What the player sees
On an exact stops line of two stops, taking one off (its circle, the panel, or deleting the station) leaves one
stop, still shown as set by the player, one row in the panel, as on master. A click on that station's other platform
next then adds the way back on that side, the same as on a line started from nothing (on master the hidden second copy
sent that click down another branch; not checked in a game). Nothing else changes; no new text, no changelog item.

## Cost
About 10 lines moved plus one small test, one `agent_cargo.py test --full` rerun: about 15-20 min for the same builder.
