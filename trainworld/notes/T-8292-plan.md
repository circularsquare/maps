# T-8292: opening an old save takes less memory

Filed from notes/T-7925.md. It got worse since: one of the two saves now takes 1,442 MB where 0.5.2 took 608. Part 1 for 0.6, part 2 after. Suggest P3.

**What a player sees.** Nothing on most saves. On some 0.4 saves the clock worker grows while the save is converted and keeps the memory until the tab closes, since WASM memory never shrinks.
A small computer or a phone can run out on that opening.

**Measured** (Node, `TrackApi.load` only, WASM MB after the load; `artifacts/trainworld/scratch/t8292p/mem.mjs` and its JSON files):

| save | master | master, search limit put back to 200,000 | its converted copy opened again | the copy, limit 200,000 |
|---|---|---|---|---|
| typical (0.4) | 33 | 33 | 33 | not run |
| big (0.5) | 161 | 161 | 129 | not run |
| polska (0.4) | 246 | 101 | 205 | 101 |
| game-day-324 (0.4) | 1,442 | 165 | 97 | 97 |

- So it is no longer "once per save": polska pays about 100 MB at every opening. T-7925 measured 33 for that copy.
- game-day-324 grows from 165 to 670 in "mending old lines" and from 670 to 1,442 in "line repairs", line 17 of 19 or just after.
- It doesn't explain the phones. Their reports (222 on 12-31) name no worker and no save, the two player saves, typical and big, show no extra, and a save like game-day-324 needs about 3 GB on a phone anyway.
  It matters because 0.6 converts nearly every save, and this growth would be new to players with it.

**The rule.** A search the load can do without never costs more memory than the save itself. A search that decides whether a line runs keeps its full limit: a lower one brings back lines falsely stopped.

**Cause.** `sim/src/track/net/cycle.rs`, `Pass::search` (1182): every state goes in one list (`labels`), a map (`best_at`) and a queue. The list doubles by copying, so old and new stand side by side.
At the limit (`CYCLE_SETTLE_MAX`, 3.6 million) the last doubling holds 906 MB of list and 205 MB of map at once.

**Part 1, for 0.6: smaller states, plain list kept** (the idea is from notes/T-8292-check.md; better than my blocks: more memory off, smaller saves gain too, no second step in the hot loop).
Sizes measured for wasm32 on copies of the structs (`artifacts/trainworld/scratch/t8292p/size/s2.rs`):

| | now | after | at the last doubling |
|---|---|---|---|
| `Label` | 144 bytes | 80 | 906 > 503 MB |
| map entry (`State` 40 > 24) | 49 | 33 | 205 > 138 MB |

About 470 MB less at the peak, minus the side list below. Four changes, all private to `cycle.rs`:
1. `cand` (48 bytes) goes to a side list of `(Candidate, f64)`, and the label keeps a 4-byte index or none. Push to it inside `push`, only once the label is accepted, or rejected ones pile up. Read in two places: the `uses`
   chain (1433) and `propose::turns_on` (propose.rs:176), which gets the side list as an argument. It is not always none: the load's searches do offer crossovers. At worst, every label with one, it takes 250 MB back. Count the share.
2. `prev` as a 4-byte index or none, read through one method.
3. `Leg`'s `turned` beside the label's other flags (`Leg` itself stays, built from the parts).
4. `State`: `start` as u16, and `bare` as the entry's raw value with 0 for none. Every entry made by `entry_field` has the top bit set, so 0 is free. Do this inside `State`, not by changing `PathEntry` in `net.rs`:
   same size, and no core type touched. `start` counts the entries at one station, far under 65,536; check it once per search with `u16::try_from`.

**Same answers and order**, by reading: the queue orders by `past`, cost, `app_order`, layer and label number, none of which change. `best` compares `start` only for size, the same in u16. The map is only looked up, never walked, so a
different hash moves nothing. No f64 is narrowed. Left out: splitting `home`, which gives the last 8 bytes (72) but no more than 50 MB.

**Part 2, after 0.6: repairs that are optional look no further than they can use.** `relay_load_lines` (`wasm/mend.rs`) lays a line that already runs again and keeps the result only if it is quicker and shorter than the
stored trip (`keeps_mend`). Its searches know that bound and don't use it. First count the states of each search in both steps (`SEARCH_COUNTS`, test builds), since I didn't trace which search is the large one. Then:
- in `lay_input` (`wasm/turns.rs` about 861), the `LastTry` search is thrown away unless it beats `b` by `must_save`: give it that limit (`propose_cycle_under`, whose search over built track is unbounded
  today and would need the bound too). By reading, same answers; prove it on the player saves;
- the search after it (`more.or_else`) can lead to another round, so a bound there could change a route. Only with a count of lines that change.
- polska: the load asks for a way for a line that has none, at every opening (`world/load.rs` about 250-300, "deriving the network"). Not traced to a line. Find it before choosing a fix.

**First read, before coding part 1:** the hover's call-off (1222), which empties `labels`: empty the side list with it.
**Cases (part 1):** no crossovers offered; a route over two; a label turned down by `push`; a hover called off partway; a search at the limit.
**Tests:** a size check on wasm32 builds (`Label` at most 80, `State` 24), so nobody grows them by accident; the search tests in `net/cycle_tests.rs` unchanged. No changed expected results are approved.
**Checks:** module tests, `check`, WASM, gates. `edit-work.mjs <tree> --saves typical` once: no row more than 1% up, since this is the innermost loop (I expect it down). `mem.mjs` on game-day-324 and polska, before and after, and the two
converted saves byte for byte equal to master's. The full Rust run is the landing's. Docs: none. Changelog: none. Opus reviews it before it lands.

## Production files
Part 1:
- trainworld/sim/src/track/net/cycle.rs: medium (about 40 lines)
- trainworld/sim/src/track/net/propose.rs: small (one signature)

Part 2:
- trainworld/sim/src/track/wasm/turns.rs: small
- trainworld/sim/src/track/net/propose.rs, trainworld/sim/src/track/wasm/mend.rs: small each
- trainworld/sim/src/track/world/load.rs: unknown until polska's line is traced

Safe for 0.6 by about 15:00 on January 1: part 1 yes, if the converted saves come out byte for byte equal and `edit-work` stays flat. It is the route search, so if either is off, or it isn't in review by noon, it waits.
Part 2 no: it can change routes in old saves.

## After the second check (Neon, January 1; notes/T-8292-check.md)

- Part 1 stands. Every index that becomes `u32` (`prev`, the candidate side list) and `start` as `u16` goes through `try_from` with an `expect`, or a sentinel that can't be a real index; no `as`. The cap is tested when an entry is taken out, not when it is put in.
- The side list is cleared with `(best, labels, dropped)` when a hover is called off, and filled only after `push`'s two early returns.
