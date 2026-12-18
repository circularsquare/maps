# Plan: beta 0.5.0.4, track rework and edit speed

Kept by the trainworld orchestrator; rewritten in place as things land. Last updated 2026-12-18 17:52 (orchestrator 17).
0.5.0.3 shipped to the beta 12-15 ~09:30 (notes/plan-0.5.0.3.md). The live game is still 0.4.7.4.

## The cut (her 12-18 ~17:50: "would lke to try to get these visual changes in"; ~18:00: "prob tomorrow i guess")

Aim: publish 12-19 morning with all of the drawing tasks below in.

The morning's must tasks have landed. The cut now waits on her drawing complaints, which all edit the same shader code
(STROKE_VS), so they land one after another:
- Building now: T-7021 (crossovers beside a station as one pair), T-6998 L2 (Traffic close-in on the Line stroke).
- Then T-7027 + T-7028 in one Neon run (no step at segment joints; one-width high speed middle), about 100 min with landing.
- Then T-7025 L2 (lines on one track of a double stay inside it), about 120 min with landing; plan being revised for the
  readers its check found.
- Speed: T-7019 landed (c71106cbd). T-7011 held: its bench showed no gain and one Asia pan run 2.9x master's; out unless a
  diagnosis and re-bench clear it.
- Then: changelog pass for items since c791, freeze, 8800 rebuild, smoke, perf_bench on three saves, her playtest, her OK on
  new strings, her yes.

## The aim for 0.5.0.4

The next beta, not 0.5 replacing live (her 12-17: "i dont wanna merge until beta has been out for a bit in a state thats good
enough where people aren't really complaining much"). Her goals in GOALS.md, track and performance first (her 12-15: "stay
focused, finish track rework and edit speed before other goals"). She judges edit speed by feel on 8800 against live (her 12-17):
if it feels fine, speed is fine. Publishing waits for her yes.

Her scope call (12-17): "yeah we can prioritize the running now and planned and ready to go next, and i think msot of the "tied to
track goals" are aso like things that we should do soon ideally, would be nice to have in 5.0.4 but if they dont end up making it
that is also fine."

## Where it stands

About 80 changelog items wait since 0.5.0.3. What players will notice from 12-16 and 12-17:
- **Edits on big saves**: no 5-6 s wait for a click after a pause (T-6767); later clicks on running track under 100 ms on her Asia
  save (T-6717, T-6760, T-6763); a far pan no longer rebuilds lines or track (T-6774, T-6784 to T-6786); placed track stays drawn when the map moves (T-6773).
- **Loading**: track and stations show before line ribbons (T-6761, T-6800: NYC track 15.7 to 9.6 s); a first visit opens over the home zone (T-6888).
- **Track**: branches leave built track whole (T-6564, T-6702, T-6710); no line runs past its last stop (T-6705, T-6825); a manual
  crossover counts for a turnback (T-6822); a single carrying on a double joins both (T-6820); stop clicks never change a track's
  direction (T-6827); added tracks connect by themselves (T-6491); widening keeps every join (T-6612, T-6718); stations across a change in
  track count or type (T-6727, T-6729); platforms clear of narrowing tracks (T-6737); a dim stop circle on wrong-way track (T-6834).
- **Map and money**: line pairs 102-106% of one line (T-6176); no drawn gaps on NYC (T-6789); Construct charges what it quotes (T-6788, T-6792); riders stay on where a looping train carries on (T-6632).

## Track tasks (every open track-rework and track-simplify task, P1 and P2)

| Task | What it does for players | Group | Minutes | Plan | Where it stands |
|---|---|---|---|---|---|
| T-6668 | Old saves load as they are; part 3: v0.4 turning goes (7 of 1,053 lines on 0.4 saves) | Must | L2 60, L3 100 | Yes (L3 outline) | L2 code done, landing next; L3 after T-6889 |
| T-6821 | A narrower run carrying on a wider one joins all its tracks (her 12-17) | Must | 90 | Yes | Code written; review and landing next |
| T-6823 | Automatic crossovers recognised one way (step 1 of her Berlin case) | Must | 45 | Yes | Code written; review and landing next |
| T-6318 | Tram and train track snap beside each other (her yes 12-17) | Must | 80 | Yes | Code written; shares route.rs with T-6821 |
| T-6889 | Her Berlin turnback: crossover laid between two singles past a split | Must | 90 | Yes | Next, after T-6823 |
| T-6855 | Train loads count riders who stay on through a carry-on end | Must | 45 | Yes (T-6632 L2) | Next |
| T-6881 | No "Too many tracks meet here" refusal (Discord; Track 4) | Must (her 12-17: "6618 and 6881 should probably be aimed for") | No estimate | No | Needs a diagnosis |
| T-6618 | Old saves load without joins that have no track under them (Track 3) | Must (her 12-17) | 60 | Yes | After T-6668 L3 (both change Network) |
| T-6485, T-6488 | A station at a joint, and a waypoint, stay as picked (Track 6) | Should | No estimate | No | Need plans |
| T-6492 | A platform follows each of its tracks on its own (Track 4) | Should | 90 | No (outline in T-6362's) | Needs its own plan |
| T-6497 | A stop can span street tram and tram track (Track 4) | Should | No estimate | No | Needs a plan |
| T-6609, T-6334 | Track rules 30% shorter (Track 8) | Should | 85, 40 | Yes, T-6609 | Rules page only; no code clash |
| T-6574 | Passing loops run straight along the whole platform | Later | 30 | No | Small |
| T-6838 | Her North America save trips three model checks at load | Later | No estimate | No | Paused until NYC packs are back |
| T-6516, T-6517 | Mark the gap an automatic crossover gets around; a line that can't turn back names the place | Later | 60, 75 | Design only | |
| T-6366 | Old lines over 5% longer after conversion flagged | Later | 60 | Yes | Paused, hers |
| T-5456, T-6545 | Line variants; two-way end loops evenly spaced | Later | Design, 70 | Yes | |

**Order**, 2-3 at a time, never two on the same file (Network in net.rs, save.rs, turns.rs):
1. Now: land T-6668 L2, T-6823, T-6821, T-6318 (reviews and landings about 1-2 h; landings go one at a time).
2. Then T-6889 (turns.rs, crossovers.rs) and T-6855 (demand files), with T-6881's diagnosis or T-6609 in the third slot.
3. After T-6889: T-6668 L3 (turns.rs and Network). Should tasks fill free slots; T-6618 only after L3.
The last must track task lands roughly 5-6 hours from now.

## Other tasks

| Task | What it does for players | Group | Where it stands |
|---|---|---|---|
| T-6891 | Frame rate holds once the map draws everything (her 12-17) | Must | Next: a read-only survey of what is drawn each frame |
| T-6892 | Panning stays smooth while placing a station or track (her 12-17) | Must | After T-6891's survey |
| T-6772 | Placement ghost keeps up while snapping to a street (her 12-16) | Must | Needs a diagnosis |
| T-6311 | Stop edits within 20% of 0.4.7 (P1): T-6804 undo, T-6806 building a station (264 vs 93 ms on live), T-6807 end stop drop, T-6837 | Must | T-6804, T-6807 partly landed; T-6807's plan 35 min; T-6837 paused for NYC packs; her 8800 test decides |
| T-6875 | Riders weigh a ferry and a train line fairly (Discord) | Must | Running |
| T-6880 | Box-selecting over 200 segments doesn't crash (player report) | Must | Needs a diagnosis |
| T-6879 | Fare income shows on routes with riders (two player reports) | Must | Needs a diagnosis |
| T-6310 | The beta shows its changelog on the landing page (P1) | Must | After her board read of the changelog |
| T-6743 | Release translation sweep passes | Must | 20 min; likely already done by T-6759 (12-16): check and close |
| T-6560, T-6565 to T-6567 | Undo, crossovers, unbuilt stations, Construct as fast on a busy line as in open ground | Should | Planned, 70-120 min each |
| T-6260, T-6596 | NYC and Tokyo load and edit within 20% of 0.4.7 | Should | No fix planned yet |
| T-6805, T-6620 | Panel rows keep up with quick stop clicks; Leave works first click after a failed start | Should | No plan; small |

**How I sorted.** Track, by her 12-17 call: must is what runs now or is planned and ready next; should is the rest tied to track
goals. Other tasks: must is P1, a bug players reported in the beta (her playtest included), or an edit 2x or more slower than live;
should is other planned performance work. Later: needs a design, measuring or tools only, or hers to decide: T-6594 (city in view
loads first; fix steps not filed), T-6558, T-6275, T-6345 (her feel test stands in), T-6606, T-6490, T-6457 (waits on a player's
save), T-6637, T-5217, T-4451 (replaced by T-6567).

## Must before publishing

- Land the must group; rebuild 8800 (36 commits behind master) and her speed test there with `?published=1` against live.
- The NYC figure diff owed for the 12-15 to 12-17 landings (NYC packs are offline until world data's US rebuild finishes).
- Release prep (docs/orchestrator/publish.md, the `publish` skill): a Gemini review by area and one fix round; the full text and
  translation sweep; smoke and perf_bench on the three saves; a release branch at the tested commit on its freeze; real network
  packs converted (T-6338's step); changelog and translations on the branch after her board read; her OK on new strings; her yes.

## After 0.5.0.4

Whatever should tasks slipped, first; then T-6574, T-6516, T-6517; T-6594 once its fix steps are filed. Then the beta exit list
plus memory (a-2026-12-17-17) before 0.5 replaces live.

World data runs on its own side (borders T-5548, T-6263, T-6386, T-6814; T-5959, T-6700, T-6730, T-6853 and the region and
census rows); its work reaches 0.5.0.4 only through the release freeze.
