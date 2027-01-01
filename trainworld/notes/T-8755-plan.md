# T-8755 plan: the plan row follows a town the border step gives to a neighbor

Planned 2027-01-01 on top of T-8745's `zone_borders.py` (tree gaps50). Model of both functions, tried on batch 5's files: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\follow\try.py`.
Track rules, edit time, controls and saves: don't apply.

## Finding
- The detached-piece rule (T-6033) moves land after the rows are fixed. The gate reads the row, so a town moved whole counts as missing from its old zone: `dha`, `cha` and `kis` parked on 01-01.
- **It is all or nothing.** In batch 5 the border step passed 157 pieces between rows of the same country. Eight units went over, each 100%; no other unit lost even half to such a piece.
- **Comilla is another fault.** India's `ktx`, not in the run, holds 51 to 93% of 12 of `com`'s units. So does `maz` with Banglabandha of `pch` (77%; `maz` is in the run, but it is another country's zone).

## Model and invariant
**Before any pack is built, each row of the run names the units whose land the border step gave it.** A unit follows when pieces passed from its row to one neighbor cover **at least 90%** of the unit's land that lies in any zone.
- **Why 90%:** the real cases are at 100%, and a unit split in halves stays. Sea and gaps are in no zone, so a coastal unit isn't held back by its water. Between 50 and 90% nothing moves, and the log says so.
- **Only land passed by the detached-piece rule counts.** Land a neighbor holds for another reason (an overlap, an old pack, a wrong district match) is what the gate's check is there to catch, and it still fails.
  Those pieces never cross a national border, so a unit can't either.
- A unit holding its row's own center stays and is printed.
- **No gate exception, no new field, nothing stored.**

**Where:** `zone_borders.prepare` has the outlines and the pieces, so it finds the units. `world_run.prepare` writes them in the same locked write as `run.moves`, before the first region starts.

## Steps
1. `zone_borders.py`: `follow(rows, sources, zones, changes)`, as in `try.py`, returns the units to hand over (with name, people by `world_plan.Pop()`, box) and the units otherwise lost. `prepare` returns `{"moves", "follow", "lost"}` instead of the list.
   Units are read with `plan_sources.drawn_units`, as the gate does.
2. `zone_borders.py`: `hand_over(rows, follow)`, as in `try.py`: `units`, `source.unit_names`, `people`, and the new row's `bbox`. Doing it twice changes nothing.
3. `world_run.py`: `record_moves(moves, clear=False, follow=())` calls `hand_over` before its write. `prepare` prints one line per unit: `plan: Gaffargaon Paurashava (103,657 people) goes from kis to gff, with its land`.
4. **The rows in memory too.** `build_row` stamps `built_on` from the row the run read at its start. After the write, `prepare` updates those same dicts from the file (`r.update(...)`). Without this every moved row's stamp is wrong, and a parked one
   would be built again for nothing.
5. **Comilla's case in the run's log:** one line per pair from `lost`, printed by `prepare` and added with `self.problem(..., note=True)`, so it is in report.txt too:
   `NOT COVERED: 12 plan units of com lie mostly in ktx, which is not in this run (Chauddagram Paurashava 93%, Batisha 85%, Gholpasha 79%): its gate may fail`. For a zone in the run: "which is in this run". The run goes on.
6. Docs, one sentence each. `docs/zones.md` section 2, after "A transfer waits until both zones build together.": "A plan unit that goes over by 90% or more goes to the new zone's plan row too."
   `docs/world-run.md` "Settlement", after the sentence on `run.moves`: "A plan unit at least 90% passed on this way changes rows before the first build; units another zone mostly holds for any other reason are printed as NOT COVERED."

7. From the check (notes/T-8755-check.md): `follow` calls `shapely.prepare` on the zones itself (in `try.py` the caller does, and the 27 s depend on it); `hand_over` and `follow` read `r.get("units") or {}` and allow a row without `bbox`, as the test rows have none;
   the new test in `test_parked_keeps_pack.py` names `docs/world-run.md "Settlement"` in its docstring.

## What it does to
- **A row already built on that land:** never touched. Only rows drawn in this run can pass or take a piece, and they are all built after the write. Step 4 keeps their stamps right, so a later gate-only run doesn't rebuild them.
- **A restart:** the new row already names the town and draws it, so there is no piece to move. Rows with `run.moves` are still rebuilt in pairs, as now.
- **A later replan:** `zones --replan` may give the town back to its old row, since it groups by district and not by land. That is harmless: the next run moves the land and the row again before it builds. So these rows get **no `hand_edit`**, which would
  shut them out of every later replan. A zones run without `--replan` leaves built rows alone. The eight moved by hand on 01-01 do carry `hand_edit`; leave it.
- **Time:** 27 s for batch 5's 533 rows, once per run.

**Would a printed list and a hand edit do as well? No.** The pieces are known only after all outlines are drawn, an hour or more into the run, and builds start straight after. Someone would have to stop the run there, or fix stamps and gate again, as on 01-01.

## What the player will see
Nothing. Zones come out as they do now, but none is held back because a town changed zones. Changelog: none.

## Proof
- `try.py BGD ktx,maz <the tree's zone_borders.py>` (copy it to your scratch folder; 20 s, reads only). Expected: the eight units of `scratch/bgdparked/edit.py`, no others, 8 rows "as the hand edit True" (same units, names, people and box as the hand edit), 13 LOST.
  The model gives this today. It reads batch 5's outlines in `data/work` and `scratch/bgdparked/world_plan.before.json`: if either is gone, say so and rely on the tests.
- The same for `IND,NPL,PAK,BTN,AFG`: 499 rows, nothing follows, nothing lost (today: so, 23 s).

## Tests
- `pipeline/test_zone_borders.py`, `Settlement`, one test: a whole unit passed on follows, with people, name and box; a unit half passed on stays and is in `lost`; a unit held by a zone outside the run is in `lost`.
- `pipeline/test_parked_keeps_pack.py`, one test, set up like `test_restart_keeps_parked_neighbour_and_rebuilds_move_pair`: the `@borders` step returns one `follow`; after `prepare` both rows on disk have changed, and a row stamped from the run's own dicts
  (`gate_record.built_record`) and then parked doesn't need a build.
- The step mocks in that file return `[]`: read the result as `(got or {}).get(...)`, so they stay as they are.

## Production files
- `trainworld/pipeline/zone_borders.py` (`prepare`, new `follow` and `hand_over`)
- `trainworld/pipeline/world_run.py` (`prepare`, `record_moves`)
- `trainworld/pipeline/test_zone_borders.py` (one test)
- `trainworld/pipeline/test_parked_keeps_pack.py` (one test)
- `trainworld/docs/zones.md` (section 2, one sentence)
- `trainworld/docs/world-run.md` ("Settlement", one sentence)

## Readers
`zone_borders.prepare`: only the `@borders` step (`world_run.py:167`), whose result only `Run.prepare` reads. `record_moves`: `prepare` and `freeze` (`clear=True`, unchanged). `gate_record.py` and `pack_gate.py` don't change. Derived state: none. Deletes: none.

## Order
Starts from master once T-8745 has landed; on master before batch 6's job starts. Land it when no run is between its start and its first build: that run's parent would have the old code and its border step the new.

## Done
`venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_zone_borders.py"` and the same with `-p "test_parked_keeps_pack.py"` pass, and the proof gives its figures.
Estimate: 40 minutes to build and land (Sonnet or Neon).

VERDICT: simplest
