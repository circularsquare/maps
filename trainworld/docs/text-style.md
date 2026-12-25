# Text style for player text

Read before adding or changing anything a player reads (sections 3 to 5), and first in a Gemini Neon text pass: player strings, changelog items and other text put to Anita get one before
she sees them (her 12-06). The rules live in the sources in section 2; this file holds the method, the word list, her
corrections and the game's units.

## 1. Running a pass

**Input**, one row per string: the key (or changelog id), where it shows (the key's note in
`app/src/i18n/context.json`: button, hover, notice, panel), the English now shown exactly (or "new"), and the
proposed English. Rows that are Anita's own words or reused from the game are marked so.

**Output**, one table with every input row, nothing dropped:

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `issues.noRoomToSpread` | refusal while placing a platform | No room to spread the tracks here. | No room to spread out tracks here. | example 25 |

- "Why" names the rule or the example below it follows ("word list: disembark", "global: periods only on full
  sentences"). A row that is fine says "keep". One proposal per row; put real doubts in a short list under the table.
- Then run the greps in `research/llm-isms.md` section 6 over the Proposed column and fix what they catch.

**Keep existing wording** (Anita, 2026-12-25: "can u please not touch the wording of anything in a way that doesn't change the meaning? in general i like the wordings we have"): start from the text as it is and change only the
words whose meaning changes. Text whose meaning stays is "keep", in a text pass too, unless it breaks a rule here.

**Never change**: keys; `{placeholders}`, ICU `select`/`plural` option names and `#`; numbers and what they say (add
no facts, drop none a player needs); line, station and place names; a glossary term's meaning. Text in Anita's own
words stays hers: fit only glossary terms and end punctuation, and say so in Why. Changelog items she edited on the
board (`edited` set) are never touched. Text copied word for word from her message, or from a string already in the game,
needs no review: it is still listed, marked as reused. For the rest, propose the wording; never ask her to write it. A narrow place (the note says button, segmented, short) gets no longer text.

**Changelog items** follow `docs/changelog-style.md` (its own pipeline and ops); sections 3-5 here apply to them too.

**Other languages come after.** The pass and Anita settle the English first (she answers "text acknowledged" or names
lines). Then translations follow `docs/localization.md` "Translating": the changed keys go stale and are
re-translated through `checks/l10n.mjs batch`/`merge`, never by hand in `messages/` or `sources/`; a key whose
meaning moved gets its `context.json` note rewritten. `node trainworld/checks/i18n.mjs` passes at the end.

## 2. Where the rules live

| Source | What it covers |
|---|---|
| `C:\Users\anita\.claude\CLAUDE.md` "User-facing text" | Her voice and the base checklist: plain words, no dashes, no "not X, it's Y", hovers earn their place, toggles start with a verb, periods only on full sentences |
| `trainworld/CLAUDE.md` "Player text" | How strings are listed for her and what she doesn't review |
| `research/llm-isms.md` | The evidence behind her rules; section 2 the patterns, section 6 the greps to run on a draft |
| `research/player-voices.md` | What players of other rail and transit games praise and complain about (tutorials, opaque demand and money); background for help and hover text, no style rules |
| `docs/changelog-style.md` | Changelog voice (lowercase, about 15 words, tense), banned words, bug tiers, grouping, v0.4.7 before/after examples |
| `docs/ui-panels.md` "Look", "Hover tags" | Panels show what can change, no how-it-works sentences (a kept fact goes in a hover); every drawn quantity has a hover |
| `docs/localization.md` | Message rules (one sentence per message, ICU), number and unit formatting, translation passes and style per language |
| `app/src/i18n/glossary.json` | Each game term's meaning and its rendering in every language |

## 3. Trainworld's word list

The English words to use. Meanings and translations are in `glossary.json`; this table is the one list of
use/avoid pairs.

| Use | Not | Note |
|---|---|---|
| bus station | BRT station | BRT describes lanes and lines. A street stop is a bus stop. |
| trips | rides, riders | what people want to take, by any means (demand) |
| rides, riders | trips, passengers | only what happens on the player's lines; her "passenger" hover shipped as "rider" (11-29) |
| board, boarding | get on | |
| disembark, disembarking | get off, getting off, alight | her 11-24; "alight" is code only |
| manually | by hand | published old changelog lines keep "by hand" |
| segment | run | a stretch of track |
| point | corner | a point the player clicked, on track or a building outline (12-24) |
| reverse | | a train or tram changing direction partway along its line (her 11-24: normal train terminology) |
| turn around | turn round; "round" for "around" | American spelling |
| turn back | | a train or tram changing direction at the end of its line |
| v0.4 turning | | a turnback with no crossover, the 0.4 way ("no crossover fits, so trains use v0.4 turning") |
| one-way track | one direction track | |
| level | elevation | the track's seven heights ("Ground level (0)"), 11-03 |
| construct (paying), built (the state) | build for paying; "Cost to build" | Build is the tab and tools, which draw blueprints too |
| blueprint | plan, draft | drawn, not yet constructed or paid for |
| calculating trips | settle, updating demand, solving | the figures updating after a change; never "demand" or "rides" for this wait |
| loads | | a game or city loading |
| shows up | appears, renders | the map catching up to an edit ("deleting a station shows up faster") |
| uses N MB less memory | | only if the release's overall memory went down |
| Save and reload, Save and quit | Reload, Quit alone | wherever saving makes sense; the button really saves first (11-28) |
| minus | less | money: "fares minus running costs" (10-24); "less than" in a comparison is fine |
| fewer | less | for counts: "Fewer tracks" (11-30) |
| branch, carry on, end | split, narrow, narrowing; turnout, switch | what track does where its count changes (12-11); branch, never turnout or switch, for one track becoming two (12-13: one word for one thing); split is only cutting one track in two |
| transit | public transport | the player's whole system as a way to travel |
| line bullet | a bare line name | anywhere the UI lists lines (12-01) |
| Sign in | Log in | 10-24 |
| trainsworld | anitabuilder, Trainworld | the game's name, lowercase (10-27); trainworld is the folder name |
| worked out, calculating | "the demand model" asking or deciding | a model is not a person (10-24) |

- One phrase per wait, in the game and the changelog alike: "loads", "shows up" and "calculating trips", as above.
- No object or colour as the subject ("grey fills"), and no dropped words ("from street zooms").
- A gesture with no visible control gets its instruction in a tag ("Click to close the loop").

## 4. Her corrections

Her own rewordings, and agent proposals she picked, oldest first. Each teaches more than a rule.

| # | Date | Before | Her wording | What it teaches |
|---|---|---|---|---|
| 1 | 10-24 | Asking the demand model. | Working out this trip | "ur treating demand model as an agent": that's an LLM-ism |
| 2 | 10-24 | Sandbox: fares less running costs, upkeep, trains and construction since day 1 | minus, and drop "since day 1" | "less" for minus reads as LLM; cut filler |
| 3 | 10-24 | A sandbox game: nothing is refused for money | Infinite money | the plain fact, no label repeat |
| 4 | 10-24 | Real railways drawn faintly under yours, for reference: ... | Draw real-world railways on the base map | a toggle starts with a verb and says what it does |
| 5 | 10-24 | Disabled: {pieces}. Construct and the total leave these out | ...will not be constructed | say what happens to the player's thing, not what the button does |
| 6 | 10-24 | Trains cross on the level here and wait for each other. | Trains wait to cross each other here | one short sentence, the thing a player sees |
| 7 | 10-24 | Add a recovery email. Without one, a forgotten password means a lost account. | No recovery email (in red) | show the state; skip the lecture |
| 8 | 11-03 | elevation | level | one game word per thing |
| 9 | 11-18 | Quad Track (in the track hover) | Quad, then no word at all: just the icon | no word where the icon is clear |
| 10 | 11-18 | Sandbox tag on a copied network | Copy | name what it is |
| 11 | 11-19 | 2 hours at least | Each period needs at least 2 hours | an error must make sense away from the box it is under |
| 12 | 11-19 | Name all existing stations after their complex? / Use complex names / Only new stations | Make new stations named after their complex, or also rename all existing stations after their complex? / Rename all stations / Apply to new stations only | the question names both choices; buttons name the action |
| 13 | 11-19 | changelog line listing 17 Caribbean countries | caribbean | group a long list of places |
| 14 | 11-23 | (how to word it) a plain bus connection now takes 1 minute longer than a passage | "don't mention the loss; say building a passage saves one minute" | say what the player gains |
| 15 | 11-24 | Getting off only; "riders get off ... and get on" | Disembarking only; "disembark ... and board" | rail words |
| 16 | 11-25 | Paste a list of names into a box to fill it and the ones below | Paste a list of names to fill multiple | shorter; add the hotkey "(R)" to the button's hover |
| 17 | 11-27 | Auto hover: Picked for your device and how big the game is; Cores (no hover) | Auto hover dropped; Cores: How many CPU cores to use for calculating trips | a hover says what the control is, not how it was picked |
| 18 | 11-27 | a "Show modes" row beside "Show levels" | one row, "Show", one "Show all" for both | fewer labels |
| 19 | 11-28 | Demand stopped ... worker 0: its code could not be downloaded | There's a new version of the game. + Save and reload (her button) | no technical cause; the state and the action |
| 20 | 11-29 | Moves this line's trains so waits are even at stops shared with other lines. Trains you moved stay put. | Moves this line's trains to minimize longest passenger wait time. Manually adjusted trains don't move (shipped with "the longest rider") | name the goal; "manually" |
| 21 | 11-29 | Average over all the trips the train can serve between the two ends. The choice between train and car is made on this figure. | Average over all trips the train can serve. Used for choosing whether to take the train. | cut what the panel already shows |
| 22 | 11-29 | Average wait with the Red Line, Blue Line: 3.1 min | Average wait with [bullets]: 3.1 min | line bullets, not names; "the" goes |
| 23 | 11-29 | Stations can't have two tracks running the same way yet. | (never shown) | "we only ship when we actually support this feature": no text about missing features |
| 24 | 11-30 | Exact stops; hover: List each stop in the order trains reach it, out and back | Use exact stops; hover: Specify each stop in order | toggle starts with a verb; short hover |
| 25 | 11-30 | No room to spread the tracks here. | No room to spread out tracks here. | small fixes count |
| 26 | 12-02 | 0.5 beta (unranked). ...; Opens a copy in the beta; your 0.4 save stays untouched | 0.5 beta. ...; Opens a copy in the beta, leaving your 0.4 save as is | a detail belongs where it matters (unranked: leaderboard only); no semicolon joins |
| 27 | 12-06 | Track at -1, 18 m under the water | 18m below surface | shorter, and "below" over "under the water" (unit spacing: section 5) |
| 28 | 12-10 | (proposed) The track shifts sideways partway along the platform. Move the station at least 25 m away. | the first sentence only | "i dont really like when we tell the player what to do, it feels a bit forceful ... just giving information is good enough": a refusal says what is in the way, not what to do |

The changelog's own before/after pairs are in `docs/changelog-style.md` "Examples from v0.4.7".

## 5. Units and numbers

The game writes every figure in code (`game/format.ts`, `i18n/intl.ts`; rules in `docs/localization.md` "Numbers,
money and durations"). A message never formats a number, so a pass changes the words around a value, not its unit.

- Distances: "180 m", "3.2 km", "18 km"; US units "500 ft", "1.2 mi". Speeds "160 km/h", "100 mph". A space
  before the unit.
- Counts and money: "763k", "1.17M", "$74.0M" (lowercase k, capital M and B, no space); exact figures with commas,
  "1,312,237"; percent "35%"; ranges with a hyphen, "5-7", "$10-55M".
- Time: minutes "5.5 min"; short durations "4m08s", "1h01m"; play time "2 h 5 min"; clock "06:00-10:00".
- Rates: "/day" in a compact label ("{n} trips/day"), "per day" in a sentence ("Upkeep $40 per day"); trains
  "trains per hour" (the glossary term); a count against its limit "12/30".

Open, for Anita (follow the game as it is until she answers):
- Her 12-06 "18m" has no space; the game writes "18 m", "3.2 km", "5.5 min" everywhere. Which?
- Durations come three ways ("1h01m", "2 h 5 min", "65 min"). Fine as is, or one form?
