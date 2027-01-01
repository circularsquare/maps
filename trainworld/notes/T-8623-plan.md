# T-8623: Done builds every crossover of an offer that was taken

Filed from T-8591 (notes/T-8591.md, lines 57-64). For 0.6: a small sim change, landed in a round with the full Rust run.

**What a player sees.** With Auto-build crossovers off, an edit shows an offer ("2 crossovers, $84.8M"). The player takes it and presses Done.
Only the crossover for turning back is built. The other one stays a blueprint and the line doesn't run, though the player agreed to both and saw one price.

**The rule.** Taking an offer is the player's yes to all of its crossovers at its price. Each of them is treated on Done as one the game placed for that line:
built and charged where its track is built, left as a blueprint where the track is a blueprint or money is short. It makes no difference whether trains turn on
it or change tracks on it.

**Where.** `sim/src/track/wasm/crossovers.rs`, `apply_offer_inner`: with `auto_crossovers` off, `laid.placed.retain(...)` keeps only specs with `turn`, so
`note_placed_turnbacks` never hears of the others and `finalize_line_crossovers` doesn't build them. That filter came with eaa177649 ("A stop edit no longer
leaves a crossover its line doesn't use").

**First read, before coding:** why eaa177649 kept the others out. Two things must stay true: a crossover of a taken offer isn't swept away as unneeded while
its line still uses it, and a later edit never removes one the player has built (`unneeded_turnbacks`, `sketch_cleanup_turnbacks`). If being in `placed_turnbacks`
brings a second meaning that is wrong for these ("the game may take it back"), say which, and settle it with one list and one meaning if that is small. If it isn't
small, stop and report.

**Cases:** one turn and one change (T-8591's waypoint, the reported one); two changes; the offer's track partly blueprint; too little money (stays a blueprint, Done says so as today);
a declined offer (nothing built, as today); undo after Done (takes the crossovers and the money back together); Auto-build crossovers on (nothing changes).

**Tests:** one in `wasm/crossover_tests.rs` beside the offer tests: T-8591's network, take the offer, Done, both built, the charge equals the offer's price, the line
runs, one undo takes it all back. Assertions for the later edit in the same test. No changed expected results are approved.

**Checks:** module tests, `check`, WASM, gates. `edit-work.mjs <tree> --saves typical` once. One game look with Auto-build off: take a two-crossover offer, Done, screenshot.
The full Rust run is the landing's. Docs: the offer paragraph in `docs/track-and-service.md` ("Crossover offers"). Changelog: none; T-8591's item covers it.
Opus reviews it before it lands.
