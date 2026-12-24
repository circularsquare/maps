# T-7600: hand-over to the second planning session (2026-12-24 14:30)

From the first planning session (local_778f28aa-bde0-44cb-a3df-61a877d41f79, out of context and web searches) on
Anita's word: 12-23 "ill pause this for tonight and come back and then u can hand off to a new planning session",
12-24 "hi. hand off i guess?". You now own `notes/T-7600*.md`, the design and the plan. You build nothing.

## Read first, in this order

1. `trainworld/CLAUDE.md`, and her global CLAUDE.md on final messages and the "For you" block.
2. `docs/orchestrator/planning-session.md` (what a planning session is) and `docs/orchestrator/plan-check.md`.
3. This file.
4. `notes/T-7600.md`: the calls table at the top, all of it, in her words. **Later rows override earlier ones**; several
   early "Decided" rows were withdrawn the same night (listed below). Then only the sections named under "Where things are".
5. `notes/T-7600-state.md` from "THE PLAN IS NOT AGREED" to the end.
6. `docs/regional.md` lines 23-52 (the rule in the game) and `docs/demand-plain.md` on long trips.

## Where it stands

**The design is not settled. Nothing is to be built.** `notes/T-7600-plan.md` is a draft she did not agree to (banner
at its top). The world data orchestrator holds T-7601 as not to be built. **Tell no orchestrator to build or schedule
anything until she says in her own words that the design is settled.** An "ok" to a narrow question is not that.
Putting proposals in front of her is wanted (her 12-23 21:15: "i do want you to put stuff in front of me. i meant
dont tell others to build it").

In the game since 12-23 18:34 (commit 506280699, the world data orchestrator's): an interim dampening she approved,
far level 1.3 for China, India, Indonesia, Pakistan, Bangladesh, Egypt, Philippines and 1.2 for Japan. Not the design.

## What she has decided (her words are in the calls table; dates are 12-23)

- **The rule is the core** (21:40): a country's domestic trips over 300 km per 1,000 residents a day = one world number
  x income factor x far share. Income factor: min(GDP per head / US, 1)^0.7, one per country. Far share: the
  people-weighted share of fellow residents 300 km or more away. Plain fit of the world number on twelve countries: 12.
- **Fit to country totals, never to city pairs** (21:35). Beijing-Shanghai and the like are not tests of this piece.
- **A good fit** (21:20): over and under reality weigh alike, neither is absolute.
- **Far level capped at about 3, and not 0** (21:45). A floor of 0.5 was my proposal; she has not confirmed a value.
- **A country's domestic total does not depend on trips abroad** (20:55). That is all "separate" means.
- **Shorter long trips are not forced wholly inside the country** (20:40).
- **Small countries come out naturally** (20:55): a country 25 km across has no trips of 25-300 km, one 300 km across
  none over 300 km, with no patch and no stuffing of trips into domestic. A property she wants, not yet a design.
- **Crowding may move trips between places in a country, never scale a country's total** (17:10).
- **Not shaped by the US and Japan setups** (16:55, a leaning). The game may sit above real where people can't travel (17:00).
- **Keep the model simple**, no extra free numbers where avoidable (20:20, a leaning).
- **Later, their own pieces:** holiday places (Jeju, Florida, Gold Coast) (17:45); income by region is out (20:05).
- **Her lean, and the next design step** (21:50): "i feel like we kinda have to fit short trips and long trips
  together. im not really sure it makes sense to fit just long trips holding short constant."
- Publish order is not this session's question (21:05). She doesn't mind curve smoothness (18:55).
- **Her end factor:** she multiplies everything by a flat 1.2 at the very end, after the fit. It is fixed, it is not a
  dial, and it is **never mentioned to her or weighed in a design** (21:25, and again 21:30 when I slipped). Show her
  plain fits to reality only. The plan's last step applies it; say so once in the plan file, nowhere in chat.

## Withdrawn or superseded (still in the notes as record; do not build on them)

- Calls table rows 20:25 ("near kind at one world level spent at home"), 20:55 ("only trips over 300 km change") and
  21:05 ("the cap; the rule only lowers"): each was my over-reading of an "ok"; overridden by 20:40, 21:10, 21:45, 21:50.
- Sections in T-7600.md: "First test of separate sharing for the near kind", "Small countries under the design" (its
  home-only part), "If being over reality is not a fault", "A balanced fit, first by hand" (it fits pairs), "Where the
  plan undershoots reality" (pairs again), "Income by region" (withdrawn the section after), "With her 1.2x".
- `lev.py` used a tilt of 1.03 for unmeasured countries, wrong for Europe (Germany 1.14, Britain 1.17, Spain 1.19);
  `farlevel.py` measures it per pair. `farlevel.py`, `cap.py`, `cap3.py` carry her end factor (world number 14.4):
  divide by 1.2 before showing her anything from them.
- The draft plan: levels-only, far knob alone, cap 2, world number 14.4. Its code facts and both plan checks
  (`notes/T-7600-check.md`) still hold for the mechanics of a levels build: a level is a plain multiplier on domestic
  trips after the sharing; levels are baked into the rows and the corridor file; a stored levels file avoids stale
  levels; readers at `sim/src/demand/intercity/tests.rs:913-935` and t1148.

## Open, in the order to take it

1. **Research pass** (start it at once, in the background, as helpers; you have a fresh 200 web searches, shared with
   your subagents). Firm up the weak real totals of domestic trips over 300 km (Canada 5.0, Russia 4.2, Turkey 3.8,
   Korea 2.2-3.2, Spain 7.0, Germany 6.5, China's rail and car parts) and find real totals of trips of 100-300 km for
   more countries (have about twelve: T-7600.md "Small countries, real figures"). All modes, one-way, per 1,000
   residents on an average day; say for each how far it can be trusted and why. No downloads without her OK.
2. **Design the fit of the two kinds together:** two knobs per country (shorter kind, far kind), two targets (trips of
   100-300 km, trips over 300 km), solved together. The rule above gives the second target. The first target needs a
   rule too, one that has her small-country property; "by reach" (T-7600.md "Does the system have her property") is
   one written-up candidate, not adopted. Countries with a real total could take it; the rule fills the rest. Why the
   far knob alone fails: state file "12-23 21:55".
3. Check what the cap of about 3 and a floor still do once both knobs move. Ask her for a floor only if one is needed.
4. What it means for trips abroad: that session agreed its fit keeps its own "no border" numbers and wants nothing per
   origin from T-7600; if the shorter kind's level changes per country, ask it again (its fit reads both levels,
   `pipeline/border_fit.py` 223-226).
5. Then rewrite `notes/T-7600-plan.md`, run the plan check, split into landings (owner, order, builder minutes).
6. Only on her own words that the design is settled: message the world data orchestrator.

## First thing to show her

One table, about twelve countries she knows (China, India, Japan, US, Germany, France, Britain, Spain, Australia,
Canada, Korea, Turkey), four numbers each, all trips per 1,000 residents a day: trips of 100-300 km real and in the
game today, trips over 300 km real and in the game today, with a word on how far each real figure can be trusted. It
shows both bands at once, which she has not yet seen side by side. No knobs, no levels, no factor in it.

## How to talk with her (corrections she gave me; memory files `feedback_domestic_not_stay_home.md`, `feedback_fit_reality_then_fun_factor.md`)

- Never "stay home", "spent at home", "at home". Say "domestic" or "inside the country", and "trips abroad".
- No shorthand column names. Say "the knob" or "the number that turns a country's long trips up or down", and show
  what the game gives at a setting (China: knob 0.5 gives 5.3 trips over 300 km per 1,000 a day, 1.0 gives 7.0, 1.3,
  where it is now, gives 8.0; real 5.3).
- Before asking for a yes, state the design's consequence with a place name ("Greece would have no ... ").
- A leaning is not a decision; an answer to a narrow question is not agreement to a plan. Write her words in the table.
- Don't end a turn on "next I'll do X": start X in the background first. Run `date` before writing a time.
- Never AskUserQuestion or question cards; plain text, and the For you block for new asks.

## Figures at hand (trips over 300 km per 1,000 residents a day; rule at world number 12, plain)

| Country | Rule | Real | Trust in the real figure |
|---|---|---|---|
| Japan | 5.0 | 4.8 | high |
| Britain | 2.5 | 2.4 | good |
| China | 5.1 | 5.3 | fair (air published; rail and car estimated) |
| Australia | 7.9 | 8.2 | fair |
| US | 11.3 | 10.2-14.2 | fair |
| France | 6.4 | 7.3-8.6 | fair |
| Germany | 5.3 | 6.5 | rough |
| Spain | 6.7 | 7.0 | rough |
| Canada | 7.9 | 5.0 | weak |
| Korea | 1.4 | 2.2-3.2 | weak |
| Turkey | 5.3 | 3.8 | weak |
| Russia | 7.3 | 4.2 | weak |

Full trust table: T-7600.md "How far the real totals can be trusted". In the game today a country's trips over 300 km
= the shorter kind's part + far level x the far kind's part at level 1: China 3.4 + L x 3.55, Japan 2.2 + L x 3.30,
US 6.5 + L x 4.28, Germany 5.9 + L x 0.53, France 6.0 + L x 0.71, Australia 1.3 + L x 1.19, Canada 2.5 + L x 0.73;
shorter kind alone: Britain 2.9, Spain 7.6, Turkey 4.5, Russia 4.5, Greece 5.3 (`farlevel.txt`; these parts carry no
end factor). That is why the far knob alone runs to 0 or past 5 in half the countries.

Real trips of 100-300 km per 1,000 a day: US 26-32, Japan 17-19, Britain 22-29, Germany 27-29, France 21-31,
Netherlands 23.5-27, Switzerland 19-21.5, Austria 14-19, Denmark 29-34, Ireland 14-15, Israel 2-5.

## Where things are

- Scratch: `artifacts/trainworld/scratch/t7600/`. Scripts run from `trainworld/` with `../venv/Scripts/python.exe`,
  one core. Useful: `farlevel.py` (+ `.txt`, `.json`), `cap3.py`, `zones.py`, `lev.py` (143 countries), `far.py`
  (falloff test), `kinds.py`. Reports: `check2/report.md` (second look), `build/report.md` (code inventory),
  `plancheck/report.md` and `report2.md`, `china/`, `testset/`, `small/`, `income/`. Write your own in
  `artifacts/trainworld/scratch/t7600/s2/`; copy an old script there before changing it.
- T-7600.md sections worth reading: "The rule by country", "A distance falloff ... does not help", "The second look",
  "Where the cut lands", "Does the system have her property", "How far the real totals can be trusted", "How the three
  models relate", "Small countries, real figures", the trips abroad session's two entries.
- Code: `docs/regional.md` 23-52; `sim/src/demand/intercity/market.rs:374`; `pipeline/market_zones.py:319-342`;
  levels in `pipeline/longhaul.json`.

## Limits (the same ones I had)

- Read anything. Write scripts and outputs only under `artifacts/trainworld/scratch/t7600/`.
- Web: never her name, email or the project's name in a request. Downloading a data file needs her OK.
- Edit and commit only `trainworld/notes/T-7600*.md`, by explicit path, one sentence per commit, never push. No code,
  no data, no TASKS.md, no handoff files, no freezes, no solve runs. Nothing you do may touch the game or a release.
- One core. Ask the world data orchestrator before anything heavier.

## Other sessions

- The world data orchestrator owns the topic; its id changes when it hands over, so read the current one from the
  "World data" line of `notes/handoff.md` or from `list_sessions` (12-24: world data orch 22,
  local_312917bf-651e-49c6-8677-91e910ff3148).
- Trips abroad planning (T-6730): local_b36dd195-1aad-4e10-be88-3d83bdd9cd66. Its replies are its view, not her word.
- She talks to you directly. Orchestrators don't relay you to her.
