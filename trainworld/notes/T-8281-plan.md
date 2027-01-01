# T-8280: Construct leaves a running line a way to turn wherever a crossover fits

Rewritten January 1 after the check in notes/T-8281-check.md. **Recommendation: close it, and keep this plan for the first report.** About 30 lines of code and 45 of test, and it
now changes `relay_broken`, which lengthening platforms and placing stations use too. No player has reported it. If built: small to medium, **after 0.6**. T-8281 is left out (end).

**What a player sees (run, 1-1, df6d69d3f).** Auto-build crossovers is on and a line runs between First and Second. The player places a station near each end and constructs the near one.
A crossover fits at the near end and none at the far end. The station costs $48.0M and the line stops. Without the far station the same click costs $68.1M, brings
the near crossover, and the line runs.

**How rare.** In the count of 12-28 (notes/T-7751-count-l3-result.md, part 4) no running line turned past anything unbuilt, on the 8 saves with something planned. So nobody there was
in this position. It also means those saves hardly test it: they don't show that Construct is right, only that the setup is uncommon.

**The cause.**
- `needed_crossovers` (`wasm/turns.rs:1574`) looks for one whole round trip that passes nothing planned. With no room at the far end it finds none, and gives up on both ends.
- So the near crossover is swept on Done (`finalize_line_crossovers`) or, with the far station placed first, never laid. Construct has nothing to bring and doesn't check the line.

**The rule.** Construct looks at the network it leaves. A running line it leaves with no way round gets the crossover it needs, in the same edit and price, where one fits. A crossover
laid as built is kept, and charged, only if the line then has a way round on built track alone. Where none fits the line stops, as today.

**The change.**
1. `built_way(l)` in `wasm/turns.rs`, beside `planned_cycle_ok`: the same search with `View::AsBuilt`, and not `past`. In that view `past` means the trip uses track or a stop that isn't
   built (`cycle_past`, `net/cycle.rs:1846`). It is the one question asked in both places below.
2. `relay_broken` (`wasm/turns.rs:1371`): for `built && running`, both branches end on `built_way(line)`, in place of `planned_cycle_ok` (`:1385`) and `runs_join` (`:1394`). Other lines keep
   today's questions: their crossovers are blueprints and cost nothing yet. This also mends the same fault where a longer platform replaces a built crossover.
3. `construct_batch` (`wasm/links.rs:298`), after `rep_total` is worked out and before `unsketch_laid`: with Auto-build on, each line of `turned_past` that is running and has no
   `built_way` goes through `relay_broken` as built and running. Last, so it sees the network after replaced crossovers are cleared, and its cost stays out of `rep_total`.
4. `crossovers_brought` (`:274`) also returns the lines it skips because a switched-off move would come along (`g.off`). Step 3 leaves those out.
5. `build_ground` (`wasm/world_data.rs:275`): call `construct_batch` in place of `sketch_act`, take its ops, release its ids (as `money.rs:466` does).

**The check's points, against the code**

| Point | Verdict |
|---|---|
| `relay_broken` keeps a crossover by `runs_join` | Right. A trip over unbuilt track joins too, so the line would be charged and still stop. Step 2 |
| `planned_cycle_ok` takes back one that helps | Right. It counts the far station as built, which is this very fault. Step 2 |
| `build_ground` misses the laid crossover | Right, and it misses replaced ones today. The crossover's cut names its host piece, whose ground covers it. Step 5 |
| Its cost goes to the wrong station | Right, when the same Construct also replaces a built crossover. Step 3's order settles it with no extra code |
| The Build tab's rows leave it out | Right, and **not fixed**. With the far station switched off there, the near station's row says $48M and the total $68M. The total and the charge are right. Fixing it costs about 10 lines and a trial Construct each time the rows are priced |

**Not run:** steps 2, 4 and 5, and step 3 in its new place. The trial (`artifacts/trainworld/tree-patches/2027-01-01/t8281p-0030`) had step 3 before the clearing, with `runs_join`. It gave $68.1M
quoted and paid and a running line in both placing orders, and no second crossover where one was already waiting.

**Test:** one in `wasm/tram_tests.rs` beside `t7319_no_room_past_blueprint_station`, on the trial's scene: near then far, far then near; both constructed at once (the line stops, no crossover is
charged); unbuilt track that would close the trip (not kept on its account); Auto-build off; the near crossover removed by the player (R63: none laid); quote equals charge; one undo takes all back.

**Checks:** `agent_cargo.py test --full` in the tree, since step 2 reaches platform edits: any changed result there stops the build and is reported, none is approved. `check`, WASM, gates,
`edit-work.mjs <tree>` typical then big (one more search per line whose turn is passed). Opus reviews it.

**Rules and old saves.** No rule row's text changes (D1 and R33 stay true); the test joins R33's column. `docs/track-and-service.md:2162` gets half a sentence. No line moves when a save opens.

**T-8281 (Construct charges for a crossover that stops the line): close as never seen.** Read in code only. My scene didn't show it, its line never ran, and I have no scene I'd trust to. The
line stops with or without that crossover, so the player loses only its price.

## Production files
None if closed. If built:
- `trainworld/sim/src/track/wasm/turns.rs`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/wasm/world_data.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/changelog/next.json`
