Read from the code only, nothing run. There are four things to fix: two real faults in play, one test gap and one stale doc line. The core rule, the pricing and old saves look right.

## Faults

**1. Drawing on from an end the game left raised mid-river now goes wrong when 100 m or less of water remains.**

*Cause:* `bridge::water` (`sim/src/track/bridge.rs:41`) keeps a short span only at a new end. A raised (+1) end from the last click is existing track, so the remaining water is dropped and `over` returns None at `bridge.rs:53`. `shaped` (`wasm/bridges.rs:142`) then puts one ramp in the middle of the leg (`geom::vertical`, `geom.rs:771`). `docs/track-and-service.md:824-826` still promises that such an end stays up only as far as the water.

*What the player sees:* a 180 m river, first click on land, second click 90 m into the water (raised, as today). Then:
- **Next click 50 m past the far bank (a 140 m leg):** the ramp covers the whole leg and is low from 70 m. The check adds the 90 m behind the joint, gets 180 m and refuses with "cannot cross more than 100 m of water". Master builds this with the far end left up.
- **Next click under about 120 m away (for example a 60 m lake clicked in the middle):** refused with "Not enough room to change level". Master builds it.
- **Next click 3 km away:** accepted, but the track stays on a viaduct for about 1.4 km. Master comes down about 105 m on, so the player pays for over 1 km of extra viaduct.

*Same cause when drawing back:* it also happens drawing from the far bank into the raised end.

*Fix:* keep a span that touches an end that is new **or already up**. Apply the same rule in `water_on` (`wasm/bridges.rs:319`), or a ramp being moved clear of other track can be put into that water.

**2. Water at a junction is added up along paths no train can take, and the total changes on Construct.**

*Cause:* `water_beyond` (`net/validate.rs:437`) takes the longest wet piece at the node without looking at which side it leaves from. It also reads `node_ports`, which leaves out the track a planned junction stands on (`ports_at`, `net/edit.rs:61`, includes it). A branch drawn onto built track stays a planned junction until Construct (`wasm/draw.rs:125`, `docs/track-and-service.md:677-679`). The 30 km limit could live with this; a 100 m limit can't.

*What the player sees:*
- **Legal branch refused at Construct:** built flat track crosses a 100 m lake, and a branch leaves it 10 m in and crosses 88 m more, a real path of 98 m. The preview and the draw accept it. Construct cuts the track, adds 88 + 90 = 178 m and refuses with the 100 m message. On blueprint track the draw itself is refused.
- **Legal crossover refused at Construct:** a 50 m crossover in the middle of a 90 m crossing goes the same way.
- **Over-long branch accepted until Construct:** leave that lake's track 90 m in and cross 88 m more, 178 m in a row. The draw accepts it and only Construct refuses.

*Fix:* walk with `ports_at` and `port_s`, and go on only to pieces on the other side of the node. Measure the planned junction's host track from the junction outward.

**3. The new test misses both faults.** `t8272_small_water_is_crossed_flat` (`wasm/bridge_tests.rs:274`) has no row that draws on from a raised end with under 100 m left, and no branch or crossover on wet track followed by Construct. `drawing_on_from_an_end_left_up` leaves 200 m of water, so it can't catch the first. Add one row for each.

**4. A doc line contradicts the new rule.** `docs/track-and-service.md:2637-2638` still says "Level 0 cannot be built over water". No player sees this, but it is the price section the wiki points to.

## What you asked about

- **Chains of short pieces, and edits in two steps:** plain joints are counted through, and a split or a moved node is checked the same way. I found no way to build past the limit in steps. Junctions are the exception (fault 2), and there Construct still refuses.
- **Double track:** measured once, on the centre line, for both tracks.
- **Widest water that gets through:**
  - **Drawing:** just under 112.5 m on the water map stays flat.
  - **Lowering, rebuilding or moving:** just under 137.5 m can pass, since the check allows 125 m as read and each bank can hide half a sample.
  - **On the drawn coast:** up to about 15 m more, because the map trims the banks.
- **Slivers of land:** drawing joins water across one dry sample; the check does not. So two stretches of up to 125 m with a thin strip of land between are bridged when drawn, but can be lowered to the ground with Rebuild. The land really does break the water, and joining it in the check could make a drawing refuse itself. I accept this.
- **Price:** water is charged once, at ground 0.5 plus water 2.5. The preview and the laid track read the same water.
- **Old saves:** there is no step on load, so track stays as it is. A fault that was there before an edit doesn't block it, and half of a cut piece keeps its old fault.
- **Undo, flyovers and automatic bridges:** undo is unchanged. Flyovers and bridges leave small water flat, and the same check covers them.
- **Water not loaded yet:** unchanged. When a mask arrives, water and price are worked out again for the track it reaches. Terrain blocks affect only the price.
- **Work per edit:** fine. The walk runs only for a piece lying low over water and stops past 125 m. The fine reading of long routes is gone.

## Tests changed

- **Removed test:** approved by the plan, and right. A strip of land wider than one sample is always seen by the cut pieces, and a narrower one is joined when drawing, so the fine reading is no longer needed. The replacement checks that the drawing is accepted and that the river itself is bridged.
- **Long route beside a river:** it can now run flat through every stretch of 100 m or less where it clips the bank. That follows from the rule Anita approved, so it isn't a hidden loss, but she may notice it on snapped real lines.
- **Fixtures:** every changed one is in the plan, and the moved ramp positions match the moved banks. None hides a loss.

VERDICT: FIX 4
