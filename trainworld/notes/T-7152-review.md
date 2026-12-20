I found two problems with the change and four smaller points. The first problem needs a narrower rule than the plan wrote down, so the overall verdict is PLAN CHANGE.

I only read code and ran nothing. The review is in this message only; I wrote no review file.

## Simplicity check

Filling blank exact stops when a line is stored (`set_line_with_service`) is the simplest model that works. The blanks some routines write on purpose (`reclose_exact_loop`, `share_new_end`, `apply_runs`) need to reach the routing step. One fill at the store is a single copy, where filling at each writer would be six or more. This is not derived state being patched up after edits, so I am not asking for a simpler redo.

The by-axis branch of `facing_stand` (`platgoal.rs:133-138`) is on the edge. `home_saved` (`remap.rs:433`) on load and `homed` (`remap.rs:544`) at edit time both put such stations onto their track, and the worker could only build one by going around the normal edit path. The branch is now untested and may never run. It is only 5 lines, so keeping it is fine.

## Findings

**1. PLAN CHANGE: the fill overwrites a side the player chose, and makes their stop automatic** (`runs.rs:188`, `runs.rs:206-209`)
- **What happens:** `exact_stop_blank` treats "side set, no place, at a `by_track` station" as blank. `fill_exact_blanks` then replaces that side with `facing_stand`'s guess and sets `Pin::Auto`, even when the stop was Pinned.
- **Why it's wrong:** `settle_auto` follows the opposite rule: it fills only the missing fields of a Pinned stop and never changes a field already set (`runs.rs:810-811`, `:862-866`).
- **How a player reaches it:** putting a station onto its track keeps the place empty (`TrackRemap::stop_place`, `remap.rs:325-326`).
  - On load, `home_saved` writes runs directly (`remap.rs:497-499`, called at `load.rs:49`) before `settle_lines`. The new load block (`load.rs:310-324`) then turns a pinned westbound stop into an automatic eastbound guess when it faces the bearing from the previous stop. On a broken or unrouted line nothing restores it, and when the line next routes the player's side is gone.
  - At edit time, `homed` adds an Op::Station and `lines_renamed` (`ops.rs:71-86`) adds an Op::Line. The store then rewrites the side of a line that still has its route. The stored stop can disagree with its path until the next edit.
- **Why the case isn't needed for her goal:** a stop with a side but no place already lights exactly one platform, the first one on its side, and gets its number. See `matches_plat` (`runs.rs:401-402`) through `lights`/`plat_pin` (`platforms.rs:151`, `:1628-1631`). Only side-2 stops light both sides or fold into stop 1.
- **Fix:** a stop counts as blank only when its side is unset (`s.side == EXACT_ONLY`). Leave side-set stops to `settle_auto`'s existing place fill. This narrows the plan's rule ("and a place at a `by_track` station"), hence PLAN CHANGE.

**2. The load fill also runs on lines that already have a route, before `settle_auto`** (`load.rs:310-324`; PLAUSIBLE)
- **What happens:** the plan aimed this block at the lines the `invariant_line` check skips (broken or pathless), but the code runs it on every exact line. On a routed line it swaps a Pinned blank for an automatic guess before `settle_auto` sees it.
- **Example:** with that guess on run 0's first stop, `in_unknown` (`runs.rs:826`, other run unrouted and `run[0].side < 2`) becomes true. `settle_auto` then keeps the bearing guess instead of the route's start platform. `stops_off_path` then sends a line that already had a route through `CycleInput::on_track` (`load.rs:340-351`). That breaks check 4 (no reroute on load).
- **Fix:** add `&& !self.net.invariant_line(l)` to the block. Routed lines then load exactly as before: `settle_auto` fills their blanks and the later `set_line` (`load.rs:335`) fills anything left. This is not a plan change, since it is what the plan describes.

**3. Minor: picks made at a neighbouring station lose their node** (`runs.rs:209`, `lines.rs:1575`)
- **What happens:** demoting a Pinned side-2 stop whose stop node differs from the station it serves (a pick at a neighbouring station, written by `set_stop_pick`, `stopchip.rs:49-52` and `:62-69`) widens where it may stand (`Stand.serves`, `runs.rs:130`). The first route may then stand at the station it serves instead of the picked node.
- **How likely:** `served_both_ways` on exact lines also changed from Pinned to Auto here. It is probably harmless there, because the station it serves can't serve that direction. I did not confirm that the app's stop chip can reach exact lines.

**4. Nit: the bearing ignores the map's wrap** (`platgoal.rs:147`, `:152`)
- `facing_stand` doesn't wrap the east-west difference, unlike `frame::wrap_dx` in `derive.rs:460`.
- An unrouted stop next to the map's east-west wrap gets the opposite platform. The first route replaces it, so the effect is cosmetic.

**5. Nit: an Any end's departing copy counts as blank** (`runs.rs:186-188`)
- `exact_stop_blank` reads the copy's own stored pin, which `share_ends` sets to Auto (`runs.rs:1155`), instead of `end_pin` (`runs.rs:274`).
- On an unrouted line the copy is filled, `share_ends` puts it back, `fill` still reports a change, and every load stores the line again. Nobody sees it.

## Check 1: one owner, every writer

Every writer I traced reaches `set_line_with_service` (`edit.rs:465-467`):
- platform click (`platform_stop` → `commit_runs`)
- station click (`toggle_stop`)
- panel add (`add_exact_stop_after`, `platforms.rs:480-485`, now Auto when no side is given)
- toggle (`set_line_exact`, `lines.rs:147-156`)
- end removal (`remove_exact_stop`, `end_line_at`, `drop_stop` → commit)
- load (`load.rs:310-324` → `set_line`)

The only route around it is `put_line_with_service` (`edit.rs:474`, undo at `ops.rs:742-743`). It replays states that already went through the store or the load, so that is fine.

Writers of an exact stop's side or place:
- **runs.rs:**
  - `RunStop::auto` :122
  - `reclose_exact_loop` :236
  - `settle_auto` :832-845 and :856-866
  - `share_ends` promote :1126, mirrors :1155 and :1160
  - `fill_exact_blanks` :206-210 (new)
  - from the plan's list, not re-checked: `opened`, `share_new_end`, `seed_empty_lap1`, `autofill_in` keep_role
- **cycle.rs:** `apply_runs` (ring leave copy)
- **lines.rs:**
  - `set_line_exact` :149-153
  - `stop_passed` :231 (now Auto)
  - `served_both_ways` :1575 (now Auto)
- **platforms.rs:**
  - `add_exact_stop_after` :480-485
  - Any end :1362-1364
  - from the plan's list, not re-checked: `pin_with_twin`, balloon stem
- **stopchip.rs:** :49-52 and :62-69
- **onetrack.rs:** :261-264
- **remap.rs:** `TrackRemap::stop` :333-339, through `home_saved` :497 and `lines_renamed`
- **save code:** `late.rs:466`, `migrate_runs.rs:210`

## Verdicts by area

- VERDICT: PASS (one owner) — all goal paths reach the store.
- VERDICT: FAIL (2, player's choice kept) — ring leave copies and Pin::Any are skipped correctly, but finding 1 rewrites Pinned side-set stops.
- VERDICT: PASS (3, edit time) — the fill walks only the edited line's stops, with a `by_track` check per stop and `facing_stand` only on blanks. No scan of the whole world.
- VERDICT: FAIL (4, load) — finding 2: routed lines are filled before `settle_auto` and can be rerouted on load.
- VERDICT: PASS (5, app) — `platOn` returns `p.on` on exact lines, so no unnumbered optimistic fill; nothing changes for non-exact lines. `guessPlat` still records guesses on exact lines, which are now ignored (harmless).
- VERDICT: PASS (tests) — both new tests check what they claim. Neither covers the by-axis branch or the load block.

VERDICT: PLAN CHANGE — only an unset side (`side == EXACT_ONLY`) counts as blank, so a stop with a player-set side keeps its side and pin; also limit the load fill to lines without a working route (`!invariant_line`).
