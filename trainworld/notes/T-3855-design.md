**What happens today**

The game already does more than send people to nearby shops. That part of the November complaint was addressed on October 24.

People make about 0.58 errands per weekday in the US, or 0.50 where there is no national survey.

Four errands in five favour nearby shops and services. A shop twice as far away can still win if it is big enough. For equally attractive places, an extra 700 metres halves the chance of going there.

The other fifth favours dense shopping centres. There it takes another 4.2 km to halve the chance.

What is still missing is that building a train to a better shopping centre cannot persuade people to shop there. They have already chosen where to go when they decide how to travel.

**What a player would see**

Imagine two shopping centres, one nearby and one across town. You build a fast train to the farther one.

Today you can win passengers who already wanted to go there. With a different rule, you could also make that centre more popular at the expense of the nearer one. You would see the difference on the map with Errands selected.

**Three choices**

**Leave it alone.** The October change already took New York errands over 5 km from 13.0% to 21.7%, while keeping errands under 2 km almost unchanged at 37%. There is no extra work when the player edits a line.

**Give big shopping centres more pull.** This is cheap to calculate. An earlier experiment nearly doubled the share of New York errands going to the densest employment areas, from 8.9% to 17%. That is a lot of extra business for downtown without evidence it deserves it. The train still cannot change where people shop.

**Let good transport influence the longer errands.** Keep the four local errands in five as they are. For the remaining fifth, let an easier journey make a shopping centre more attractive. Keep the total number of errands unchanged.

That would put about 116 outings per 1,000 US residents each weekday up for reconsideration before short trips are removed. The game would need to compare journeys again when service changes. I don't know how much longer an edit would take.

The figures from October are comparisons from that experiment. The game has changed how it measures short trips since then.

**My recommendation**

Don't build anything for now. The simplest model already gives players both neighbourhood shopping and longer shopping trips worth running trains for.

The transport idea is **on the edge**. It gives players a genuinely new way to shape a city, but it also lets a successful line create more of its own passengers and makes ridership harder to explain.

**Ask Anita:** Did you want people to travel farther for some errands, or did you want building a good train to change where people choose to shop?

If it was the first, I would close this.

--- for the orchestrator

**Verdict**  
Keep the current model pending Anita's answer. No repair stage or stored individual destination is needed. The simulation represents flows.

**Evidence**

* `trainworld/TASKS.md:148–149` records the original request and design boundary.
* `trainworld/CLAUDE.md:141–153` and `trainworld/docs/demand-rules.md:6–18` establish simplicity, stopping criteria and rail share targets.
* `trainworld/SPEC.md:38–50,103–139` describes passenger flows, destination choice across packs and subsequent mode choice.
* `trainworld/docs/demand-rules.md:53–64` gives rates, shop weights, distance limits and the centre share.
* `trainworld/wiki/read/who-travels.md:9–11` gives the existing player explanation.
* `trainworld/pipeline/tier0.py:918–942,1024–1039` supplies shop weights where sector data is missing.
* `trainworld/sim/src/demand/purpose.rs:158–168` and `trainworld/sim/src/demand/everyday.rs:22–26,283–298,1413–1464` implement the two draws and actual endpoint distance.
* `trainworld/sim/src/demand/cross.rs:192–213,423–488,519–525` applies the same distinction across packs.
* `trainworld/notes/archive/t1000-1499/T-1092.md:1–18,30–42,44–72` supplies the historical comparisons and stronger density experiment.
* `trainworld/ARCHIVE.md:2165,2178,2215` records subsequent distance and cutoff changes.
* `trainworld/docs/ui-demand-views.md:85–92` confirms the existing player view.

**Landings**

No implementation landing recommended. If Anita wants transport to change destinations, start with a measured design trial for errands alone. Keep one destination rule across local and crossing trips. Avoid a second adjustment after routes are solved.

Before that trial, agree on a visible shopping centre example, conservation of outings before cuts, and the existing 85% and 50% rail ceilings. Measure edit work on both player saves. The 116 figure is arithmetic from the documented rate and share, not a runtime estimate.

Read only. No files changed. No benchmarks or game checks run.
