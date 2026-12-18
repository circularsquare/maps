# T-6959 plan: the Rebuild quote tries the rest on top of what was accepted

**Call made mid-build, 12-18 02:44 (orchestrator, to t6959):** Review findings: artifacts/trainworld/claude-reviews/t6959.md (FIX, 1 finding). Call on its PLAN CHANGE: accepted. Pass 2 retries a piece only if something was accepted since its last try, and a skipped piece keeps its pass-1 issues, so the issues list matches master's. Fix it, rerun the Asia timing once more (temporary test, then delete it again) to confirm issues now match master, then run the full Rust suite (agent_cargo.py test --full) and the gates, and report. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

Written 12-18 against master 04856a18f (T-6954 landed as fa40d50c8); revised the same day with the two `plan_edges`
fixes from the Neon check (notes/T-6959-check.md section 5: step 4's fallback, and solo ops for failed groups). Paths
are under `trainworld/sim/src/track/` unless they start with `app/`. Read-only: nothing here was run or measured.

## What costs the minute (from the code; the timing test confirms it first)
`plan_edges` (wasm/rebuild.rs) already has T-6954's shape: whole pick first, blame through `culprits`, the blamed tried
alone. What makes it slow on 500 pieces is how the later tries are made:
- **Every group and solo try re-applies everything already accepted.** `more = take.clone()` plus one piece, trialled
  as one batch. After a whole-pick round is accepted, each blamed piece is tried twice (the two solo passes), each try
  applying the whole accepted pick again: blamed pieces x whole-pick applies. On T-6880's pick (501 pieces, 186
  stations) that fits the 102 s: about 100 ms of whole-save work per trial (T-6954's 105 trials in 11.9 s) plus the
  pick itself.
- **Every try is priced and the price is thrown away.** `try_ops` calls `trial_light`, which runs `total_and_built_cost`
  twice (a level change touches stations, so the partial path is off) or `partial_cost`'s loop over every flat
  crossing twice. `try_ops` reads only the issues and the flat crossings. `passing_cuts` and `rebuild_parts_quote`'s
  final trial also throw the `EditResult` away.
- **The second solo pass retries pieces in a world that has not changed** since they were refused: same answer.

## Simplest model and invariant
- **Invariant:** what the plan has accepted stays applied while the rest are tried (kept, then rolled back once at the
  end), so every try applies only its own ops; the plan's `take` is still one batch a single trial accepted whole.
- **The plan:**
  1. Whole-pick rounds as today (prune, `beyond`, `groups`, blame with `culprits`, up to 200). Every solo entry
     (`edge_ops`, the corner and family filter) is built on the untouched world, as master builds it: a blamed piece's
     when it is blamed (nothing is kept during a refused round), and, before the group fallback's loop starts, one for
     every edge of `gs`, so a failed group's edges never read a network that earlier groups changed. When a round is
     accepted, its apply is kept: no second apply of it. That round's accepted batch is remembered as `round_take`.
  2. The group fallback and the solo passes try each group or piece alone on top of what is kept; an accepted one is
     kept too, with its ops as they were before `keep_rebuild_conns` remembered beside it. The second solo pass
     retries only pieces refused before the last acceptance of the first pass.
  3. Everything kept is rolled back, in reverse, before the plan's tail reads the network.
  4. If step 2 accepted anything, one check of the whole `take` as one batch. If refused (sequential and batch should
     agree, so this should not happen), step 2's accepted items are replayed from `round_take` exactly as master tries
     them: in acceptance order, each as one batch of `take` plus its remembered ops, `keep_rebuild_conns` on that batch,
     kept into `take` when accepted, refused otherwise. No `Op::Conns` can then name end ids of a piece dropped from
     `take`, and nothing is refused that master would accept. It costs nothing when the check passes.
- **No try in rebuild.rs is priced:** tries go through `dry_apply` (the apply `trial_light` makes, without its cost
  scans, held spreads or move-plan refund); `passing_cuts` and `rebuild_parts_quote`'s final trial use `trial_check`.
  Same checks, same issues, same inspect values.
- **Typical cost:** the rounds as today, then one apply per blamed piece of that piece only, one pass-2 retry only
  where something changed, and one extra whole-pick apply (step 4) when step 2 accepted anything. Master: two whole-pick
  applies per blamed piece, which is also the worst case here (step 4 refused), plus that one check.
- **Why nothing simpler works:**
  - Pricing removed alone keeps blamed x whole-pick applies: most of the 102 s.
  - One blamed retry and then refusing the rest (T-6954's step 2 alone) breaks "a ramp may fit only once its
    neighbour has changed", which the solo passes exist for (`ramps_beyond_a_rebuilt_part`).
  - Trying blamed pieces on the untouched world and adding them back after is the bug T-6962 files for Add a track.
  - The precedent is in the code already: dry mode (wasm/edits.rs `dry_commit`) keeps `dry_apply` inverses on a stack
    and rolls them back once.
- **trial_light's whole-save scans: left in trial_light.** This plan stops the Rebuild quote calling it (none of its
  three calls reads the price), so two of the three scans leave this quote without touching every edit's pricing.
  The third, `Frozen::capture` (world/impact.rs, every line's stops and return copied per checked apply), and
  `flat`'s sort of every flat crossing per try stay: they are every edit's or small next to an apply. P1 gets truer,
  not true.
- **Track rules:** adds 0 rows, removes 0. No row describes the rebuild planner's tries.

## What the player will see
A Rebuild quote on a big built selection (a level, track type or track count picked on the bar) shows up in seconds
instead of over a minute on her Asia save, and clicking Rebuild is quicker too (it runs the same plan). The blueprint
level, type and track count edits (`set_edges_*`) use the same planner and get quicker as well. What changes, what is
refused and the price stay the same. One rare difference, only for track count changes: a piece added after the rest,
next to a piece whose count already changed, now has its tracks paired by position at that node, as T-4914 meant;
master paired every track with every track there. No new player text. One changelog item: "The Rebuild quote on a big
selection shows up faster" (area: track; the worker adds it with `tools/changelog.py add`).

## Not asked for
Nothing.

## Goals
- Adds no refusal, rollback or undone edit: step 4's fallback replays master's own tries, so nothing is refused that
  master accepts. Track 4 and 9 cover drawing and stations, which `plan_edges` never serves. The worker reports if
  step 4's check ever refuses.
- **Performance 1:** truer. The accepted pick is no longer applied again for each blamed piece, and tries are not priced.

## Changes
- **wasm/rebuild.rs**
  - `plan_edges`: `try_ops` becomes "apply and keep": save `line_broken`, `dry_apply(Batch(ops), false)`, compare
    `flat` with `before` as today; new flat crossings roll that one apply back and are its issues. One stack of kept
    inverses plus the `line_broken` saved before the first keep. Accepted rounds are kept and remembered as
    `round_take`; blamed pieces' solo entries are built at blame time, and `gs`'s edges' before the group loop; the
    group and solo loops try `ops` alone (no `take.clone()`), `keep_rebuild_conns` on those ops alone, each accepted
    item's pre-`keep_rebuild_conns` ops remembered; the pass-2 skip; one rollback before `refused.sort_unstable()`;
    then step 4 and its replay, which is master's `take + ops` batch loop, used only there. `take` is still assembled
    in acceptance order. Its doc comment says the rest are tried on top of what was accepted.
  - `passing_cuts`: `trial_light` -> `trial_check` (it reads only the inspect value).
  - `rebuild_parts_quote`: its price trial -> `trial_check` (it reads only the inspect value).
- **world/history.rs** `dry_apply`: one test-only `scans::scope("tw.dry")` line, so tests can count checked applies.
  `trial_light`'s `tw.trial` scope stays for T-6954's count.
- **wasm/rebuild_tests.rs:** one assertion folded into an existing test, and a temporary timing test (below).

## Readers, from a search (each with its one owner)
- **`plan_edges`** (owner: rebuild.rs; signature and `Plan` unchanged): rebuild.rs:1534 (`plan_pick`), :1673 (`rebuild_changes`).
- **`plan_pick`:** links.rs:486, :507, :529 (`set_edges_kind`, `set_edges_tracks`, `set_edges_level`).
- **`rebuild_plan`:** rebuild.rs:1884 (`rebuild_parts_quote`), :1923 (`rebuild_parts`).
- **App:** app/src/workers/clockEdits.ts:768 (`rebuild_quote`), :225 (`rebuild_pieces`), :219, :221, :223 (`set_edges_*`).
  Answer shapes unchanged.
- **Sim tests calling the quote or rebuild:** rebuild_tests.rs (54), double_tests.rs (3), addtrack_tests.rs (1),
  bridge_tests.rs (1), offset_tests.rs (1), bin/edit_fuzz.rs (1); `set_edges_*` also in spread_tests.rs,
  trackpaths_tests.rs, tests/platform_tests.rs, tests/reach_tests.rs, limits.rs, oneway.rs.
- **`trial_light`** (owner: history.rs; unchanged): draw.rs:543, stations.rs:376, history.rs:292; leaving: rebuild.rs:1197, :1609, :1890.
- **`trial_check`** (owner: history.rs): crossovers.rs:1424, stations.rs:366; new: rebuild.rs `passing_cuts`, `rebuild_parts_quote`.
- **`dry_apply`** (owner: history.rs): edits.rs:1271, history.rs:369 (`trial_check`); new: rebuild.rs `plan_edges`.
- **`roll_back`** (owner: history.rs): edits.rs:1254, history.rs:324, :371; new: rebuild.rs `plan_edges`.
- **`blamed_pieces`** (owner: rebuild.rs; unchanged): crossings.rs:135, rebuild.rs:1254. No new reader.
- **`keep_rebuild_conns`** (owner: rebuild.rs; unchanged): rebuild.rs:1241, :1284, :1319; after this plan, the
  round batch, each group or solo try alone, and step 4's replay batch.
- **T-6962 (neighbour):** it edits crossings.rs `add_track_plan`; this plan edits no crossings.rs line. They meet only
  at `blamed_pieces`, which neither changes. T-6962's plan could take the same model (try blamed segments on top of
  the kept accepted set with `dry_apply`), which makes its final trial accept by construction.
- **Open trees:** none of the 7 open trees changes rebuild.rs, history.rs, rebuild_tests.rs, links.rs or crossings.rs
  (`git diff master...tw/<tree>`, committed only, 12-18).

## Deletes
- `try_ops`' `trial_light` and the price it computes and drops.
- `take.clone()` per group and per solo try, and the re-application of `take` in each (that loop survives only as
  step 4's replay, when the batch check refuses).
- The pass-2 retry of pieces refused after the last acceptance.
- The after-the-loop `solo` build from `todo` (solo ops are built at blame time).
- `trial_light` in `passing_cuts` and `rebuild_parts_quote`.

## Edit time and derived state
- **Edit time:** removes work only. No new whole-world scan in a loop over pieces, stops, pairs or lines; no cache
  skipped. Per try: one `line_broken` copy (as `trial_light` made), `flat`'s sort and `Frozen::capture` as today.
  Added: one whole-pick check in step 4, only when step 2 accepted something; master's per-try cost again only if
  that check refuses.
- **Derived state:** the kept stack, `round_take` and the remembered raw ops live inside one `plan_edges` call and is rolled back before anything reads the
  network after it; the plan's ids are handed out before any try, as `passing_cuts` already requires.

## Tests (what each must show)
- **`one_refused_piece_does_not_leave_the_rest_ramping_at_every_node`** (rebuild_tests.rs, folded in, existing
  assertions unchanged): the quote's `tw.dry` count is the whole-pick rounds (2: refused with the tunnel's flat
  crossing, then the rest accepted) plus one solo try if the tunnel piece has corners, plus 1 for the price, with no
  pass-2 retry (nothing was accepted after the tunnel piece was refused). The worker states which case it met.
- **`t6959_asia_rebuild_quote_time`** (`#[ignore]`, temporary): T-6954's method (notes/T-6954.md): `load_real` on
  `artifacts/trainworld/perfbench/saves/asianita-day633.save` inside `collect_breaks`, `allow_invariant_breaks`; the
  500 built pieces nearest `from_lonlat(139.75, 35.65)` and the built stations on them; `rebuild_quote(.., 1.0, 0, 0)`.
  Prints seconds, rounds, tries per phase (rounds, groups, solo pass 1, pass 2, step 4) and their ms, and the answer:
  price, changed, charged, refused, root, issue kinds. Run first on master, then at the end, same session; record both
  in notes/T-6959.md, then delete the test.
- **Must still pass:** all of rebuild_tests.rs (`ramps_beyond_a_rebuilt_part` covers a ramp that fits only after its
  neighbour; `t5009_wider_track_to_double_and_single` and `t5220_track_count_edits_beyond_two` cover `keep_rebuild_conns`
  and `passing_cuts`), double_tests.rs, and the `set_edges_*` tests.
- **Stop rules:**
  - If master's breakdown shows the group and solo phases under half of master's seconds, stop before any production
    edit and report the breakdown: the rounds are the cost and need another plan.
  - If price, changed, charged, refused, root or issue kinds differ from master's, report which pieces and why.
  - If the new seconds are not below master's, report the breakdown. If step 4's check ever refuses, report the pieces.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the planner of every rebuild and blueprint
  level, type and count edit changes how it tries)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6959_asia_rebuild_quote_time -- --ignored --nocapture`
  (before and after, as in the stop rules)
- `node trainworld/checks/gates.mjs --change refactor`
- Budget row "Trip figures, sim". No WASM build or game check: no app code changes and the answer shapes are the
  same. The NYC figure diff can be skipped: services are untouched.

## Production files
- trainworld/sim/src/track/wasm/rebuild.rs#plan_edges#passing_cuts#rebuild_parts_quote
- trainworld/sim/src/track/world/history.rs#dry_apply
- trainworld/sim/src/track/wasm/rebuild_tests.rs#one_refused_piece_does_not_leave_the_rest_ramping_at_every_node#t6959_asia_rebuild_quote_time
- trainworld/notes/T-6959.md (figures)
- Docs: none (no rule changes). Read only: world/impact.rs, net/costs.rs, wasm/edits.rs (`dry_commit`), wasm/crossings.rs.

## Estimate and builder
- Similar: t6954 (the same shape in `add_track_plan`, +127/-37, Neon, two Asia loads) about 40 min launch to landing;
  t6491 (+161/-55, Neon) about 110 min with a review in between.
- This one: about +80/-50 in `plan_edges`, a few lines elsewhere, one folded assertion, a temporary timing test, the
  full suite and two native loads of her Asia save: **about 60 min**.
- **Builder: Gemini Neon** (sim/ only).

VERDICT: simplest
