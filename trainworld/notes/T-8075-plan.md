# T-8075 — Fit walking to surveys and add bikes

**Worth doing now? No. Keep it P3.** Players see too many car trips in several cities and cannot distinguish cycling from walking. Nothing breaks without this change. Anita explicitly put it aside for later (`trainworld/notes/T-8075.md:3-10`).

**The whole task is too big for one 90-minute landing.** I recommend a survey comparison first, with no game changes. That is a narrower first landing than the goal in `trainworld/TASKS.md:164-167`. The evidence does not yet justify a particular change to the simulation.

Read against master `bc9f51ba9`. No files changed.

## Simplest model and invariant

**Every trip chooses one way to travel, and every view reports that same choice.**

Walking already represents cycling (`trainworld/docs/demand-mode.md:12-15`). The simplest candidate is to retain one competition between travelling under your own power, taking transit and driving, with walking and cycling distinguished within the first choice.

A separate bicycle network, station access model, player control or second demand calculation has no justification in Anita's request.

**On the edge:** whether bikes need their own travel cost. Splitting the existing walking total into two labels cannot reduce car use. Increasing walking's attractiveness reduces the trips left for both cars and trains. The existing calculation explicitly multiplies the train share by the fraction left after walking (`trainworld/sim/src/demand/kernel.rs:758-774`).

We need to establish what is wrong before choosing between those models.

Track rules added **0**, removed **0**. No track, stop, waypoint, save conversion or refusal changes. No conflict found with `trainworld/GOALS.md:43-58`.

## What the existing evidence says

I checked the 41 recorded results. All 41 city IDs are distinct, all results are final and none has buses (`artifacts/trainworld/scratch/real41/results.jsonl:1-41`).

The comparison needs to count cycling consistently.

| City | Game walking including cycling | Survey walking and cycling | Game car | Survey car |
|---|---:|---:|---:|---:|
| Paris | 22.1% | 42% | 53.6% | 34% |
| Berlin | 21.4% | 37% | 58% | 44% |
| New York | 20.8% | 17.8% | 63% | 66.8% |

Game figures come from `artifacts/trainworld/scratch/real41/comparison.csv:6,25,37`. Survey categories come from `artifacts/trainworld/scratch/real41/published.csv:3,21,23`.

Berlin's discrepancy is **15.6 percentage points** when cycling is included. New York already goes in the opposite direction.

Tokyo combines bicycles with motorbikes. Toronto counts walking only for work and school. Cairo's reported walking figure is already questioned in the source notes (`artifacts/trainworld/scratch/real41/published.csv:4,38-39`).

These are the recorded December 27 results. I have not established that today's master produces identical figures or independently verified the external surveys.

## Split by landing

1. **T-8075 — Establish what needs changing.** Compare like-for-like surveys and trip lengths. Decide whether a single understandable rule can meet Anita's request. One research landing.
2. **Separate demand landing, if supported.** Change the existing competition between modes. Keep the solver and trip explorer consistent. Compare train totals, transit percentages and the ceiling tests.
3. **Separate reporting landing, if still needed.** Carry the agreed bicycle counts through existing demand results and displays. If the chosen model changes the result format, combine its producer and readers in the same landing.

Do not launch the latter two from this plan. Their exact scope depends on the first result.

## Changes for T-8075 alone

Extend `trainworld/notes/T-8075.md` with the following findings.

- Classify each published comparison by geographical coverage, trip denominator, treatment of walking and cycling, and inclusion of other modes.
- Compare the game's current combined walking category with the matching published category. Keep missing figures missing.
- Separate rail-only comparisons from surveys that combine rail and buses.
- Find published trip-length distributions and walking shares by distance for the comparable cities. Establish whether the game lacks short trips or people choose cars too often at the same distance. Where the existing game results cannot answer that, specify the missing measurement.
- Examine Tokyo separately and retain New York as a counterexample to a worldwide increase.
- State which explanation the evidence supports, which remains uncertain and whether a bicycle cost is necessary.
- Record the comparison needed for well-built player cities, including Hong Kong, as Anita requested (`trainworld/notes/T-8075.md:32-37`).

The existing specification treats real networks as loose checks and the two ceiling tests as targets (`trainworld/SPEC.md:374-386`). Do not silently replace that priority with city-by-city fitting.

## Readers and owners

This landing moves, shares and deletes no production data. The following are the relevant existing owners and readers found by search. They establish why the later implementation needs its own plan.

| Existing owner | Readers |
|---|---|
| `trainworld/sim/src/demand/kernel.rs:182,394,747-751` — whole-trip walking cost | `trainworld/sim/src/demand/trip.rs:643`, `trainworld/sim/src/demand/kernel/tests.rs:1312-1323`, `trainworld/sim/src/demand/intercity/tests.rs:2966` |
| `trainworld/sim/src/demand/kernel/mode.rs:258` — mode calculation | `trainworld/sim/src/demand/api/pass.rs:93`, `trainworld/sim/src/demand/kernel/mode.rs:268`, `trainworld/sim/src/demand/trip/tests.rs:201`, `trainworld/sim/src/demand/api/tests.rs:1533,1537,1541` |
| `trainworld/sim/src/demand/kernel/mode.rs:192-193` — walking trips taken by rail | `trainworld/sim/src/demand/api/pass.rs:133-134`, `trainworld/sim/src/demand/trip/tests.rs:239`, `trainworld/sim/src/demand/kernel/tests.rs:2663` |
| `artifacts/trainworld/scratch/real41/run.py:10-12` — recorded city results | `artifacts/trainworld/scratch/real41/results.jsonl:1-41`, `artifacts/trainworld/scratch/real41/comparison.csv:1-42`, `trainworld/notes/T-8075.md:14-30` |

The current display already carries separate train, walk, drive and unserved amounts (`trainworld/app/src/map/modeBar.ts:13-17,42-44`, `trainworld/app/src/map/bubbles.ts:27,46,197`). A genuine fourth travel mode reaches beyond a new label.

## Deletes

None in this landing. No replacement system, temporary fallback, saved field, migration or permanent measurement script.

If a later landing separates cycling, remove the existing statement that walking includes cycling and replace every affected calculation and display together. Keep no parallel interpretation of the old walking figure.

## What the player will see

Nothing changes in this landing. In the eventual feature, players would see cycling separately from walking, fewer journeys by car where the evidence supports it, and approximately the train use they have today.

## Not asked for

Should the game also show transit's share of transit and car trips alone?

This was suggested but unanswered (`trainworld/notes/T-8075.md:37`). Leave it out.

## Edit time and derived state

**Edit time ok.** No runtime changes, scans, cache changes, preview work or extra work per edit.

**Derived state: none.** The research uses recorded results. No additional simulation state needs synchronising.

## Production files

- `trainworld/notes/T-8075.md` — extend the existing research note.

No Rust, TypeScript, game tests, wiki or standing checks change.

## Done command, fixtures and budget

**Done when** all 41 recorded networks are accounted for, each usable survey has an explicit comparable denominator, and the note distinguishes supported conclusions from missing measurements.

Fixtures are `artifacts/trainworld/scratch/real41/results.jsonl:1-41` and `artifacts/trainworld/scratch/real41/published.csv:1-39`. Use the original observations, without inventing networks.

Check that the revised comparison reproduces Paris, Berlin and New York above. Stop if the source categories cannot support a proposed conclusion. Do not infer missing bicycle shares from the remainder.

Done command:

`node trainworld/checks/gates.mjs --change docs`

The command form is documented in `trainworld/checks/gates.mjs:6,17`. The worker permission check could not complete because this read-only environment has no usable temporary directory (`trainworld/tools/worker_allowlist.py:915,929`, `trainworld/tools/gemini_agent.py:136,168`). Permission remains unverified.

No game checks or benchmarks in this landing. No existing game-check result on current master is claimed.

Any later demand change must preserve the existing ceiling targets of 85% and 50% (`trainworld/docs/demand-rules.md:8-13`), compare against master in the same run, and name cities losing transit share. Anita has supplied no numerical tolerance for “about as before.”

## Estimate

**45–60 minutes, Gemini Neon**, for the research landing.

Comparable elapsed launch-to-landing times were approximately 35 minutes for T-7990 and 55 minutes for T-8152 (`trainworld/notes/launches.jsonl:2600,2778`, `trainworld/notes/landings.jsonl:1935,2109`). These are imperfect comparisons because neither required reconciling surveys.

**Gaps:** the distance evidence, the acceptable change in train totals and the worker permission check remain unresolved. I would not send a simulation implementation to a builder yet.

VERDICT: simplest
