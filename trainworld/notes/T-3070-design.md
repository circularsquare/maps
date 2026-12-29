## What a player would see

You build a line between an office district and a shopping district. Almost nobody lives at either end. Today, very few people have a reason to take that line directly between the two.

With this change, people could take the train from work to the shops or from the shops to a restaurant. You could select either place under Destinations and see the other place.

There would be slightly more trips shown under Destinations and fewer under Homes. The same people would make those trips. There would be no new controls.

**Would a player notice?** Probably on that particular line, especially in a city with separate business and shopping districts. I doubt most players would notice across their whole network. We haven't measured that difference.

## Two ways to do it

**Keep today's game.**

No work, no extra storage, no extra calculation.

The game already counts journeys with intermediate stops when deciding how many trips people make. It simplifies where those trips start. The missing piece is who travels directly between two busy places.

One in five shopping and social outings already goes farther into a busy centre. Those are the trips most likely to fill a train.

The cost of leaving things alone is that a good connection between two places with few residents can look less useful than it should.

**Move a small share of existing outings away from homes.**

Try one in ten errands starting at workplaces and one in ten social outings starting at shops. Keep the other nine starting at home. Use the same distances and times of day as today.

In the US, that would move 58 errands and 42 social outings per 1,000 residents each weekday, before trips shorter than 500 metres are removed. One in ten is a proposed experiment. I found no evidence for that particular share.

Count both places under Destinations. A workplace would gain trips to shops without someone having to live there.

The work covers choosing trips, showing them on the map and making the same rule work across adjoining areas. No new information about cities or saved games is needed.

Two extra numbers per small map area would cost about 0.8 MB per 100,000 areas. The extra journey calculations would cost more.

Today the game tries between 2 and 16 destinations for each starting area and kind of outing at full detail. Every newly active starting area adds that much work.

For scale, an earlier New York test took 655 milliseconds to prepare everyday trips with today's sampling approach and 1,085 milliseconds with 16 choices everywhere. Those are measured results for a different change. I can't give an honest slowdown for this one.

The risk is taking riders away from residential lines to create journeys that are mostly short enough to walk. A shopping trip from work would also imply a return to work, even when the person really went home afterwards.

## My recommendation

**Leave it out for now.** The game deliberately simplifies demand, and I haven't found a player example where this omission spoils a useful line.

Airports already mix homes, workplaces and hotels. Attractions also draw visitors from places with leisure jobs. Neither gives us a general way to count both ends as destinations.

If the goal is to make more kinds of lines worth building, the second option is worth a small trial. I wouldn't follow individual people through their day or try to piece together their previous journeys.

## Questions for Anita

Would you like a line between offices and shops to earn riders specifically because people shop from work, even if that takes some riders away from lines serving homes?

If so, would you be happy for Destinations to show both ends of those trips, so its total can exceed Homes?

--- for the orchestrator

Read only. No changes. `trainworld/TASKS.md:142–145` names no task notes. The fuller original request is in `trainworld/notes/tasks-before-T-3394.md:131`.

**Simplicity verdict.** Keep aggregate outings. If approved, store each origin's home and activity contributions once when constructing demand. Use them directly for sampling, totals and selections. No inference from route geometry, previous trips or edit order.

`trainworld/docs/demand-rules.md:6–18` and `trainworld/SPEC.md:38–50` favour simple, visible rules and aggregate flows.

`trainworld/notes/T-509.md:623–631` confirms survey legs already include chains. Adding a separate trip allowance would double count.

`trainworld/docs/demand-rules.md:53–63,69,79` supplies the rates, distance cutoff, centre share and airport and attraction precedents.

`trainworld/wiki/read/who-travels.md:9–13` gives the player explanation.

**Implementation surface and sizes**

`trainworld/sim/src/demand/everyday.rs:850–865,1351–1380` (111,798 bytes). Both sample allocation and subsequent weighting use population for errands and social outings. Give both the same stored origin budget.

`trainworld/sim/src/demand/everyday.rs:1332–1339` already mixes residents and leisure jobs for attractions.

`trainworld/sim/src/demand/cross.rs:187–211` (41,867 bytes). Crossings separately use population. Share the origin rule and preserve each originating area's budget before distance exclusions.

`trainworld/sim/src/demand/everyday.rs:2224–2240` and `trainworld/sim/src/demand/everyday/selection.rs:138–146` (11,192 bytes for selection). Airport reversal still assigns one home end. Both activity ends need direct counting.

`trainworld/docs/ui-demand-views.md:260–265,425–430` describes the existing cross boundary exception and selection semantics. Do not copy that exception.

`trainworld/sim/src/demand/purpose.rs:158–180` (15,778 bytes). Reuse current purposes and schedules. `trainworld/docs/demand-rules.md:105–114` shows the timing approximation.

`trainworld/sim/src/demand/lod.rs:28–37` gives 2 to 16 fine samples and 1 to 8 coarse. Two additional 32 bit origin contributions cost 8 bytes per cell before sample growth.

`trainworld/notes/archive/t0001-0499/T-397.md:41–51` gives the historical speed comparison and New York peak memory of 198 versus 259 MB. No proposed feature benchmark exists.

`trainworld/SPEC.md:401–404` supports zero additional player save fields.

**Blockers and landings**

Approval of the gameplay change and unequal Homes and Destinations totals. No established worldwide share for these trips found.

First landing if approved, implement the shared origin split and both destination ends together for local and crossing trips. Keep unchanged the existing purpose totals before exclusions.

Second landing, verify bubbles, selections and trip explorer against the same contributions. Update the rules, spec and wiki alongside the visible change.

Done when both ceiling tests retain at least 85% and 50% respectively, trip budgets balance before exclusions, and a real office to shopping connection shows a useful, explainable difference. `trainworld/SPEC.md:374–380`.

Compare rider changes and added sample counts on both saves in `trainworld/checks/player-saves.json:2–13`, covering 50 and 336 lines. If the benefit is invisible, drop the experiment.

Benchmark runs and game checks used: 0 runs, 0 minutes.
