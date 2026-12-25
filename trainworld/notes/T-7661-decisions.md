# T-7661: what is settled for its second design (orchestrator 23, 12-24)

The design is "Design 2" in tree t7661's notes/T-7661.md; the check is notes/T-7661-check.md (passed with fixes).

- **Split.** T-7661 lands parts a, c, e and f: turning into a loop, the other lap, One way off, and nothing changed on load. Parts b and d (stop edits and
  automatic stops, `edited_stops_in` and `autofill_in`, and deleting `every_pass`) become T-7669, with the check's three open points designed first.
- `lap_stops` only for a closed loop with a path; open exact lines and lines without a path keep `return_stops`. An empty path is guarded.
- Lap 1 keeps the old way back's platform picks. One way off reads lap 0 only. On a normal loop, a station only lap 1 serves
  leaves the line's stops when One way goes on, since a one-way loop can't serve it; undo brings it back and no copy is stored.
- Test `t7429_load_clears_the_return_of_an_end_loop` expects 4 instead of 5: a saved stop list doesn't change on load.
- New tests go to rows with room (R24, D3, R62); R48 is full.
- Built after T-7554 and T-7618 have landed. Builder: agent aa7623d032ea58eeb, tree t7661.

## Also for T-7669 (from T-7554's review, 12-24)

- A station that only the second lap or the way back serves, twice, gets one row (`sync_stops` in runs.rs): the train runs straight through on the earlier visit. Open lines too.
- A loop drawn against a platform that only serves the other way comes out four laps long: `edited_stops_in` (wasm/lines.rs) routes the list as one lap. On master before T-7554 too.

## Settled after the first review (orchestrator, 2026-12-24)

- A second lap that would miss every stop on the loop itself is no lap (`return_lap`, `on_loop`): the line is One way, and One way off is refused with `NoLapBack`. No new refusal: master's router already ends there with the same text, by a longer way.
- One way off reads lap 0 only; undo brings back a station only lap 1 served.
- `lap_stops` counts a pass when any track running the lap's way has a platform (`side_places`), as `platform_misses` does.
- `rederive_ops` (impact.rs) seeds a closed loop's missing lap before it routes.
