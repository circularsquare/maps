# T-8389: Exact stops says at once why a stop can't go in

## Track lead's call, 2026-12-29: don't build this, close the task

**The game already does what was asked for.** Run on master plus four waiting trees (stack94), and the same on stack95: the plan's scene (single track, branch with track past North, Exact on) and 12 more single track branches, lines of 2, 3 and 5 stops.
Each time the zoomed out click added **one** stop at North and the line kept running. The order and round trip are the same as from a click on the platform's quicker circle. A waypoint clicked after it in the plan's scene went in.

**Why the reading was wrong:** `ring_places` (`stop_places.rs`) gives a stop each way only between two stops. It also offers one stop right beside each end of the line, and where the first is refused for using a platform twice, that one has a route.

**The rule, for the record:** in Exact, a click on the whole station adds a stop each way where trains can do that, else the one stop that works. It is refused only when none does. No text changes, so nothing to ask Anita.

**What does stop a line:** a branch with no way out at all, because the line's end station sits at the very end of its track and trains have nowhere to turn. The circles do the same there, and so does a line without Exact stops. That is the rule for a stop without a route, and no platform is used twice.

**Not tried:** loops, lines with waypoints, planned track. The waypoint message (step 3) needs a line stored without a route although one exists. Only a test's `set_stops` is known to make that. If a player reports the message, step 3 alone is the fix.

Script: `artifacts/trainworld/scratch/track-lead/term1229/x7.mjs` (x4 for the plan's scene, x6 for no way out). The plan below stays as written.

Written by reading master at 6ee14cec5. No build, test or game run.
**Hers:** "it goes where you click" (12-28, on waypoints). Same platform twice is refused in Exact, except with Add a stop after (DECISIONS, 12-02). Refusals are never overridden.

Worth doing: yes, small. Today a click quietly stops a running line.
**Can a player reach it on master: yes, by reading, on plain single track.**
1. Single track West to East, both stations with some track past them. A branch off the middle to North, also with track past it. A line West to East, Use exact stops on.
2. Edit stops, zoomed out below 12.5 (one circle per station), click North. Between two stops this adds a stop each way, and trains reach North from the south both times. As a new end, North makes West or East the platform used twice. So no place is allowed, North goes in and the line stops running, with no message.
3. Click track for a waypoint: refused with "This line already stops at this platform." A station at the very end of its track may be used twice, so many branches are fine.
**The rule afterwards:** a stop edit in Exact that has a route only by using a platform twice is refused with that reason. A waypoint adds no stop, so that rule never judges it.

## Claims checked
- `platforms.rs` `commit_order_body` finds the route, sees the repeat (`on_track_ok`) and answers "no route". `finish_line_edit` then looks for a repeat in the stops before they have platforms, finds none, and stores the line without a route.
- Hover and click share this code (`dry_click`), so the hover gives the reason too (R36).
- The waypoint: `run_line_turnbacks_core` compares the platforms it just filled in with a stored line that has none, so all count as new.
- A later track edit (`world/reroute.rs`) never asks this rule, so such a line would start running anyway.

## Steps
1. First the test, which must fail on master: extend `t7198_duplicate_platform_names_its_reason` with the `fork(600.0)` scene from `t7864_ends_are_where_trains_turn` (made a function both use). Exact West to East, `toggle_stop` North: refused `PlatformTwice`, the hover too, line unchanged and running. If North goes in and runs, stop and report.
2. `finish_line_edit`, last arm: for an exact rail line and any edit but a removal, route the settled line on existing track (`route_on_track`) and ask `new_dup_refused` of the routed line; with no route, of the stops as today. If the search was called off, return `HOVER_PAUSED`. Every stop edit ends here, so it is the one place.
3. `vias.rs`: `try_via` and the last line of the waypoint click pass `allow_dup` true. In the test, store the refused line with `commit_unrouted` (an old save's line) and click a waypoint: it goes in and the line runs.

Deleted: nothing. Production about +10 lines. One more route search, only in Exact and only where no place worked: compare the edit counts before and after, and report over 5%.
**Must stay the same:** a stop with no route at all still goes in and the line stops (`exact_tests.rs`, the unroutable clicks before t7198); removals always succeed (R35, t5249); Add a stop after; normal lines; stops at a track's very end.
**Docs:** `docs/ui-building.md` Exact stops, one sentence. **Not done:** adding only one of the two stops, as a click on North's own platform circle does when zoomed in. It would run, but half the service would be missing without a word.
**String:** the present one is wrong here, since the line doesn't stop at North yet. One text for both cases, key kept, other languages with the next translation round:
"This line already stops at this platform." -> "This line would stop at the same platform twice."
Ask Anita: is "This line would stop at the same platform twice." fine for a refused stop in Exact? Until she answers, build with the present text.
**Player notices:** yes. Changelog (track), draft: "With exact stops, a stop that would use a platform twice is refused with the reason. It used to stop the line"
**Time:** 50 minutes, Astra. **Waits for:** T-7911 landing 6 and T-8370, which change `platforms.rs` (other functions, not `finish_line_edit`). T-8250 shares `en.json` and `context.json`, T-8217 `vias.rs`. T-7193 and T-8362: nothing.
**Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7198`, then `... test --full`; `node trainworld/checks/edit-work.mjs <tree> --saves typical`; `npm run check --prefix trainworld/app`. One game run: the three clicks above.

## Production files
- `trainworld/sim/src/track/wasm/platforms.rs#finish_line_edit`
- `trainworld/sim/src/track/wasm/vias.rs#try_via` and the waypoint click above it
- `trainworld/sim/src/track/wasm/exact_tests.rs#t7198_duplicate_platform_names_its_reason#t7864_ends_are_where_trains_turn`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md`
- `trainworld/changelog/next.json`
