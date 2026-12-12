# T-6315 design: an end station lengthened into its own line's automatic turnback (read-only, 2026-12-12)

**What the rules and code already say.** Precedence puts "an explicit player act" (1) above "existing things staying put: placed rails, crossovers" (2) above "the quickest automatic choice, with new crossovers priced in" (3). No row covers a platform edit meeting an automatic crossover; R42 refuses at any joint the platform can't cross, and E31 excepts only the loose end. The code already treats an unbuilt automatic crossover as tier 3, not tier 2:
- `is_blueprint_turnback` (wasm/crossovers.rs:1481): unbuilt, one track, recorded in `placed_turnbacks`. Every line edit takes up the unused ones (`sketch_cleanup_turnbacks`, turns.rs:683), and saves keep only these as automatic (saves.rs:377).
- R63/R64 and `drop_auto_crossover` (turns.rs:710): the player may remove one. `drop_turnback_ops` takes it up and rejoins the host piece, then `commit_line` lays the line's crossovers again, all as one undoable edit. The only refusal is when a running line would stop.
- A built one (`finalize_line_crossovers` builds it on leaving Edit stops when its host is built) is ordinary placed track after that and after a save.
- Track edits never lay crossovers: they reroute or mark the line broken (R33). Only line edits (`run_line_turnbacks_core`, `apply_offer_inner`) and the old-save mend (mend.rs) lay them. A dragged station (`slid_inner`) stays on its piece and never reaches one.

**Simplest consistent behaviour.** If a platform edit reaches an automatic crossover that is still planned, that crossover goes with the edit, and the lines using it get their crossovers laid again past the new platform end, all in the same batch (one undo step). The turnback is placed from the station's arrival side (`arrival_start`), so the new one lands past the new tip. Nothing goes into `xo_drops`: R63 is for removals the player chose. If the new layout leaves a line no room to turn back, R33 applies as it does for any edit: the line shows as broken and the impact list (R34) names it. A built crossover, a crossover the player drew, or one at a Terminal's scissors still refuses with `PlatformRoom:Junction` (rule 2). This adds a row. Wording for Anita (exception to R42, in "Turnbacks and auto-laid crossovers"):
> E32 | A platform edit that reaches a planned crossover the game laid takes it up and lays it again past the new platform end, in the same edit. | exception to R42
The same helper covers the related cases at no extra cost: a through station lengthened into its own turnback, or a passing station (R74).

**Open: built turnbacks.** On a built network, the turnback gets built when the player leaves Edit stops, so E31 still refuses for most built end stations. Making built ones move too needs a saved "automatic" flag on built crossovers (today it is lost at save), and it charges the player again for track they already paid for. Ask Anita whether she wants that.

**Builder change** (wasm/stations.rs; template `apply_offer_inner`, crossovers.rs:2308-2357):
- `lengthen_op`: before `end_kept_op` (and before the anchor and `on_loop` branches), find the blueprint turnbacks whose nodes the longer platform's walk reaches on the side that grows. For each, sketch `drop_turnback_ops`, then build the resize op on that sketched state.
- Then lay each line in `line_crossovers` that used one, in id order, with `lay_line(l, false, MidRun::UntilClosed, false, &mut laid)`. Unsketch, run the whole batch once with `run_charged`, and on success add `laid.placed` to `placed_turnbacks`. `lengthen_op` returns the extra placed records and fresh ids for that.
- `platform_cost` (the trial at stations.rs ~1737) goes through the same path, so the preview and the edit agree (R36).

**Test** (`t6315_end_station_keeps_its_end_when_lengthened_or_shortened`; keep `api_rich`, automatic crossovers on, as in real play):
- `set_station_props(n, 300)` returns 0: the tip stays 3 m from the end, the line stops at `[other, n]` and is not broken, and every crossover in `line_crossovers(l)` sits past x = 304. Assert by position (`edge_under`, `crossover_spot`), not by edge id: the drop rejoins the piece and the new lay splits it again.
- One `undo` brings back the 100 m platform and the old `crossover_spot`.
- Back to 100 m: the crossover stays where it is (shortening reaches nothing).
- Built case: `construct_all` + `finalize_line_crossovers(l)`, then 500 m is refused with `PlatformRoom:Junction`, until Anita answers.

VERDICT: keep automatic crossovers on in the fixture; a resize takes up a planned automatic turnback in its way and lays it again past the new end in the same edit (new row E32); built ones still refuse, pending Anita.
Next: the orchestrator files E32 as an ack and resumes the builder on the planned case, with the built case as an Ask Anita.
