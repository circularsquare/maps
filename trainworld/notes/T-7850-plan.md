# T-7850: lines find a shorter way by themselves

**Recommendation: close without code.** The automatic part is already in for every case where it costs nothing. What is left is 3 lines in 2 old networks. Each needs a crossover of $40M to $64M, and the game can't spend that without asking, so the rest of this task would be the button Anita called clunky.

**For Anita, if closed:** no new or changed rule, no new text. If she wants the notice instead (section 5), its three texts are already in the game, word for word.

Planned 2027-01-01 on master (WASM of 00:34, after T-8623). Code read, one count run, nothing built.

## 1. What happens today

**When a shorter way is looked for**
- **You edit the line** (stop, platform, waypoint): with Auto-build crossovers on, as it is by default, the game lays every crossover that saves over 20 s (D1). Done builds and charges them. With it off, it offers them with a price (`check_detour_offer`), and a taken offer is built whole (R124).
- **You edit track**: a line with a detour is routed again if the edit opened something on its shorter way (R32, T-7960: `world/impact.rs` `lines_shortened`). A running line counts constructed track only. Nothing is laid: if the shorter way still lacks a crossover, the line stays put (`impact_tests.rs` `a_shorter_way_moves_only_the_detour_it_shortens`).
- **You open a save from 0.4 or 0.5**: lines with a detour are tried once (`wasm/mend.rs` `relay_detours`). Only lines the load had to repair may get crossovers, free. Saves from the current version don't move.
- **Otherwise never.** A line nobody touches is not looked at.

**What the player sees:** opening the line shows a gray row, "Trains go 36.6 km from A to B, which are 1.7 km apart by track.", with a button that shows the shorter way. Where one junction blocks it, the row names a station near it. So the task's "nothing says so" is half right: the row is there, but for the 3 lines below it names no junction and no cure. The Issues list doesn't have it.

## 2. The count

43 saves (the two player saves and the held ones), 2,240 running lines. A detour is Anita's: over 1.5 times as far and over 2 km extra between two stops. Each line was then given its stops again, without and with new crossovers. 36 detours, on **9 different lines** (10 on 12-26); the big player save has none.

| Line | Km run / shortest | Why it stays | A crossover the game lays itself |
|---|---|---|---|
| New York TX (5 saves) | 36.6 / 1.7 | needs one crossover | **cures it**: round trip 13,041 > 7,301 s, $64M |
| New York AX | 4.3 / 2.0 | needs one crossover | **cures it**: 6,644 > 6,008 s, $64M |
| Sao Paulo Yellow | 4.0 / 1.3 | needs one crossover | **cures it**: 2,761 > 2,567 s, $40M |
| typical save, line 31 | 31.6 / 1.5 | trains must turn away from a stop | none tried: that is T-7961 |
| world-sandbox 4 | 28.0 / 16.3 | | **worse**: 14,236 > 14,874 s, new detours of 37 km |
| world-sandbox 2 | 4.9 / 2.8 | not traced | no change |
| Helsinki 4, 12, 47 | 4.5 / 0.6, 2.5 / 0.2, 5.0 / 0.6 | the player set exact stops | not ours to change |

Two left the list since 12-26: world-sandbox 9 now runs without a detour, and Tarnow - Kielce stops (R123, the one hour limit, Anita's yes 12-30). Existing track alone cures none of the lines the game routes. No player report of a rail line on a detour turned up in `board-reports.jsonl` (searched by words; Discord not searched).

## 3. The rule that should hold

**A line takes a shorter way by itself when an edit opens one and it costs nothing. One that needs a new crossover waits until the player edits that line or takes an offer.** This is R32, D1 and R124 as they stand.

Without the player, a line never costs money, leaves a platform, exact stop or waypoint they chose, gets back a crossover they removed (R63), or moves on opening a current save (R103). It also never takes a route that isn't both quicker and shorter: world-sandbox 4 shows why.

## 4. Alone, or a notice?

- **Alone: no.** Nothing happens to these 3 lines that could set it off, so it would have to run on opening a save or on a timer, and charge $40M to $64M. That breaks two of the limits above. Her 12-25 yes for saved lines was "without building anything".
- **A notice with one click** is the right form if anything is built: it has the answer and the price before you click, where the dropped button only searched.
- **Worth it now: no.** It helps 3 different lines (7 of the 2,240, as New York is saved five times), all in saves from before this version, and setting their stops again cures them already. Anita's 12-25 decision ends this work here: after it, "a detour is looked into only when a player reports one".
- **What closing leaves untrue:** her point 3 that day, that a detour says what to try where one crossover would fix it. These 3 lines don't.
- **Not counted:** how often someone constructs a shortcut that lacks its crossover. The line then stays on the long way, with the row. **Reopen** on a player's report of that, or on a current save with such a line.

T-7769 (trains running past a line's last station) was suggested for this task on 12-29. Nothing here touches it, and no open task names it.

## 5. If she wants the notice: small, about 60 lines

1. When a line with a detour is opened, and again after an edit, ask `check_detour_offer(line, no earlier hops)`. Nothing new searches or lays. Skip lines with exact stops, waypoints, picked platforms, one-way stops or removed crossovers (`routed_by_game`).
2. `price_laid` gives 0 while Auto-build is on; this offer needs the real price.
3. With an offer, the row adds the game's own text and button. Taking it is `acceptCrossoverOffer`, then `finalizeLineCrossovers`, as today.

**Texts, all reused:** "A crossover would save {line} {time} here ({price})." / "Build crossover" / "Keep this way".
**First step, before the rest:** the three lines must get an offer. Their savings pass its test (2 minutes), but the offer itself wasn't run.
**What else moves:** nothing until the click; then the line, and the track the crossover cuts, as with any offer.
**Old saves:** nothing stored or converted. **Work:** one search per opened line that has a detour: 0 of the big save's lines, 1 of the typical save's 50. None on edits elsewhere, hovers or loads. It must not repeat on every clock update.
**Tests:** extend `wasm/detour_tests.rs`: asking changes no track, cash or undo; the price asked is the price paid; a line with an exact stop or a removed crossover gets no offer. One screenshot of Sao Paulo's Yellow Line.

Probe: `artifacts/trainworld/scratch/t7850p/` (`one.mjs`, `all.mjs`, `sum.mjs`, `gone.mjs`, `results.jsonl`).

## Production files

Closed: none. Only for section 5:
- `trainworld/sim/src/track/wasm/detour.rs`, `trainworld/sim/src/track/wasm/crossovers.rs`, `trainworld/sim/src/track/wasm/mend.rs`, `trainworld/sim/src/track/wasm/detour_tests.rs`
- `trainworld/app/src/workers/clockQueries.ts`, `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/game/routeFaults.ts`, `trainworld/app/src/game/crossoverOffer.ts`, `trainworld/app/src/ui/inspector/LineInspector.tsx`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/ui-inspectors.md`, `trainworld/changelog/next.json`
