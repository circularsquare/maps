# T-6805 step 1 probe

Native test, `agent` profile (opt-level 1, no LTO), `T-007-real-nyc.save`, line 1 (49 stops), gap pass on, auto crossovers on.
Four consecutive middle stations (60, 61, 62, 63): remove each, then add each back, through `toggle_stop`; 3 fresh loads per
mode, so 12 clicks per row. Modes: quiet (`settle_owed` after each click), burst (nothing between), mid (`settle_owed_step`
until `owed_piece` reaches 4, the timing piece). Scopes are nested (inclusive), ms are medians per click. Probe and scopes
removed afterwards (the probe file stays in `artifacts/trainworld/scratch/b6805/probe6805.rs`).
Two runs: run A (machine busy: waited for cores, noisy, burst looked 40% slower than quiet) and run B (quieter, the table
below). Run B added scopes around `add_stop`, `best_runs` and the solve inside `quickest_runs`.

| median ms per click (run B) | quiet remove | quiet add | burst remove | burst add | mid remove | mid add |
|---|---|---|---|---|---|---|
| whole click (`toggle_stop`) | 43.2 | 67.5 | 43.1 | 68.5 | 41.6 | 64.2 |
| `best_runs` (stop pick, before the commit) | - | 19.7 | - | 19.9 | - | 19.8 |
| `quickest_runs` (reorder) | 19.3 | 15.7 | 18.9 | 15.8 | 18.7 | 15.8 |
|  of which solve after the table | 19.2 | 15.5 | 18.7 | 15.6 | 18.6 | 15.6 |
|  of which `HopTable::prepare_with` | ~0 | 0.10 | ~0 | 0.11 | ~0 | 0.10 |
| `commit_order` (after the reorder) | 22.5 | 27.2 | 22.6 | 29.7 | 23.2 | 27.5 |
|  of which `run_line_turnbacks` | 21.5 | 22.3 | 21.7 | 25.0 | 22.4 | 22.8 |
|  of which final commit (`commit_local`) | 6.9 | 6.9 | 7.5 | 8.1 | 7.2 | 7.2 |
| route cycles (count) | 4 | 57 | 4 | 57 | 4 | 57 |
| `route_cycle` total (all callers) | 4.7 | 25.8 | 4.8 | 25.8 | 4.7 | 25.7 |
| `pay_owed` (either site), `Local::Whole`, owed_rejoins false | 0 | 0 | 0 | 0 | 0 | 0 |

Run A (same layout, fewer scopes): add 53 / 74 / 65 ms (quiet / burst / mid); `route_on_track` in `commit_order` 0.6-1.0 ms;
`lay_line` 3.9-4.4 ms; `unsketch_laid` 3.7-7.1 ms; base sketch 4.0-5.4 ms. Burst was 1.3x quiet there for removes too
(54 vs 32), so that growth is machine load, not the add.

## Reading

- The hop table stays warm for every click after the first remove (344 searches once, then 4-9 per click; prepare 0.1 ms).
  `note_model_change` does not drop it on these stop edits here. H is about 0.2% of an add.
- `pay_owed` never ran inside a click, in any mode: `owed_rejoins` stayed true, no click went `Local::Whole`. P is 0.
- `commit_order`'s own `route_on_track` is 0.6-1.0 ms (about 1.5% of an add). `lay_line` is 3.9-4.4 ms in total, its routes
  included. R is at most about 6% of an add.
- An add is 57 route cycles to a remove's 4. 53 extra, 21 ms (about 38% of an add), are in `best_runs` (19.7 ms, about 29%,
  the stop pick before `commit_runs`) and the reorder's solve (15.7 ms, 23%); the commit part of an add is the same
  size as a remove's plus 5 ms.
- Add minus remove natively: +24 ms (67.5 vs 43.2). The browser's gap is +40 ms apply on the long line (64-75 vs 24-29
  at 1.5 s), so native bursts do not show the doubling that the page sees.

## Rule outcome

None of H, R or P is over a third of the add. Build nothing. The biggest part is the stop pick (`best_runs`, 29%) plus the
reorder solve (23%), neither in the plan's three; a fix there is a separate plan (pricing 57 cycles per add).
