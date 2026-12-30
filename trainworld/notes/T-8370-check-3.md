The table is right for ordinary turns, but it has four faults: shunts, a train that never pays what it owes, both-ways track in two pieces, and planned crossovers. I read the code and ran nothing. Paths are under `sim/src/track/`.

**1. Shunts**

| Step | Table | Right? |
|---|---|---|
| In over a crossover onto W (`shunt_in`), turn, back its own way | Crossed, then Own | yes |
| In along its own way, turn, back against, out over the switch (`shunt_out`) | Own, Owes, Own | yes |
| Way back leaves by a planned branch (`bp_through_from`) | row 3, then a crossover | yes, if "the same" is read as Owes, not Shunted |
| Shunted, turning again: against / own way | refused / allowed | yes |
| Shunted onto more track against its way | barred at `net/steps.rs:83-87` | yes, keep that bar beside the table |
| Shunt begun as Owes on both-ways track | refused | yes, unless the first leg is a single (fault 1) |
| Shunt with legs of different kinds | search and line check disagree | **no, fault 1** |

- `broken_hop` goes backwards over stops but forwards within a hop, so the table fits. Starting as Crossed or Own is loose enough. `cut_off.rs:165` must keep the train's own way, as it does with `from_shunt`.
- **Fault 1: the search takes a shunt as one step, but a finished path has every leg** (`net/steps.rs:93-104`, `net/cycle.rs:898-919`).
  - Example: Own on `a`, in over both-ways B, on to one-way W against its way, turn, back. The search sees only `a` to B's way back, so Own. The line check gets Owes at W (row 6, no `stub_w`) and refuses the turn (row 1).
  - Crossed into a single-track leg differs the same way (row 7 against row 2).
  - Today the check at the close drops such a way (`cycle.rs:1360`). Change 4 removes it, so the router can store a line that `check_line` refuses.
  - **Fix:** step the function over all legs of `shunt_path`, and refuse the shunt unless the result is what Shunted stands for on that entry.

**2. Junctions**
- Branch joining or leaving between two crossovers, passed straight: right (row 3, then 7). Leaving by a single-track branch counts as a crossover: right.
- Two crossovers on one piece: right. Built ones cut the piece, and drawn ones only mark the walk.
- **Fault 2: a wrong-way piece that ends at a plain junction (row 12).**
  - The train turns at R, runs W against its way onto both-ways B, then takes a two-track branch by an ordinary move. It stays Owes for any distance, and the first single track clears it (row 8).
  - So the same run passes or fails by whether single track lies somewhere down the line. Today refuses it.
  - It is among the 6,086: chain `W-B O C`. "All have a crossover at one end" isn't true, and `e263.py` never tests it.
  - **Fix:** Owes with an ordinary step onto anything but a single is refused. Row 12 goes, and its extra labels with it.
- **Fault 3: a crossover whose other side is both-ways track in two pieces (rows 10, 11, 13).**
  - The table stores no moves for a walk's leading both-ways legs, only the last one onto W (`stubturn.rs:370-372`, `:424`). For V, B1, B2, W, row 10 finds no stub move from B1 and says Own.
  - *Wrongly accepted:* V, B1, B2, W, X. Own, then Own or Owes on W, then X is open. The other way round, Crossed turns to Own on B2 to B1 where only V's walk exists (row 13), and V is open.
  - The script hides this: `two_over` stops at the first ordinary step (line 66), so it doesn't count these chains.
  - *Wrongly refused:* V, B1, B2, W1, B3, W2, turn at R. This is one walk from V and an ordinary turn. Row 6 gives Own on W1, then Owes on W2, and row 1 refuses.
  - **Fix:** a train off a single onto both-ways track is Over, and Over and Crossed last over both-ways track until a turn or a built station, whatever kind of step it is. They must end at the station, or a line from single track through a both-ways platform and out over a crossover is refused.

**3. The rule and ordinary movements**
- Allowed, as they should be:
  - a turn at a plain station on one platform;
  - Anita's terminal with both-ways platform tracks and the station at 141 m;
  - a turn at a bare track end;
  - a run that starts or ends against its way;
  - trams, which use the same steps;
  - crossing to the far platform and going on to single track (the built station's step is ordinary, so row 13 frees it).
- Forbidden: over X, along W, into a single-track tail to turn there. The rule means this, and the branch's guard already kept such runs out, so I'd leave it.
- **The 758:** not all "rightly refused". `C B B~W-B-W|` is the wrongly refused turn of fault 3. A player gets it where a throat has one-way, both-ways and one-way pieces in a row. It is rare, but its line would stop, and rerouting meets the same refusal.

**Fault 4: planned crossovers that include a turn.** "Counts as coming off a single" fits only a plain crossing. Three kinds also reverse:
- Turn, then cross (`Leaves::Back`, `cycle.rs:997`): rows 1-2 first, then 8 and 10. Otherwise an Owes train may turn, or a Crossed one is refused an ordinary turn.
- Run past, turn, come back over it (`Leaves::Beyond`, `cycle.rs:995`): the same order.
- Cross in behind the platform, stop, turn (`into_cands`, `net/propose.rs:443-451`): row 7 first, and the turn comes last, so it ends as Own. The plan gives Over, which becomes Crossed on W and closes X.
- **Fix:** write these three orders into change 2.

**4. Rerouting on opening**
- The function is `route_broken_lines` (`wasm/mend.rs:273`), through `mend_on_track` and `try_turns` (`wasm/turns.rs:1080`). It lays no track, so other lines keep theirs.
- **Another platform:** yes for a stop on Auto, no for a pinned one.
- **Left broken:** yes, where no way exists the line stays as stored. The player is told: `load_changes` lists it as stopped (`wasm/saves.rs:492-499`).
- **R1:** holds as goal Saves 1 words it ("or the game tells the player what to change"), once fault 3 is fixed.
- It reroutes every rail line that fails its check, also one broken before. The join step at `saves.rs:397` does the same, so I accept it. Put the new step there: `relay_detours` and `move_lines_once` after it expect running lines.

**5. Check 2's faults**
- **A:** gone. A turn gives Own, and building V changes nothing.
- **B:** gone only where the both-ways stretch is one piece (fault 3).
- **C:** gone. Standing trains start as Crossed or Own, and both may turn.

Add to `e263.py`: shunt legs, the chains in faults 2 and 3, and a `two_over` that goes on over ordinary both-ways steps up to a station.

VERDICT: FIX 4
