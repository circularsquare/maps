# T-7674 plan: a new kind of vehicle gives one list of the texts to word

Written 12-27 from master (5b739c4fd) by reading and counting; nothing was built. Checked, fixes folded in (T-7674-check.md). Anita, 12-24: "if we add future mode like cable cars its a
quick switch rather than having to find and ask about every single case".

**Rule:** in a text worded by vehicle, `other` stands for exactly one kind of vehicle, so a kind nobody worded is a fault in the check and never
reads as "train".
Exception: six trip texts are also shown for a trip over several kinds and name every kind; their `other` is the word "ride".
All English texts fit the rule today (run as a script over en.json: 125 selects, 0 faults).

## True today
- `app/src/game/vehicle.ts`: `Vehicle = "train" | "tram" | "bus" | "boat"`. A text picks its words with `{vehicle, select, ...}`, and ICU
  makes every select have an `other`. A kind the text doesn't name gets `other`, mostly the train's words, without a warning.
- `checks/i18n.mjs` checks each translation's options against the English ones and knows nothing about vehicles.
- Counted in en.json, selects on `vehicle`: 83 name `tram` (`other` is the train; for track and rail lines), 28 `train, tram, bus`
  (`other` is the boat), 7 all four (the trip texts), 6 `tram, bus, boat` (`other` is the train), 1 `boat` (`other` is the bus).

## The change (about 60 lines in, 5 out)
1. New `app/src/game/vehicleKinds.ts`, no imports, so the check can load it as it loads `i18n/intl.ts`:
   `VEHICLES = ["train", "tram", "bus", "boat"] as const`; `VEHICLE_GROUPS = { rail: ["train", "tram"], busPanel: ["bus", "boat"] }`, the sets
   a text may be written for besides all of them; `kindsFor(named)`: the first group holding every named kind, else `VEHICLES`.
2. `vehicle.ts`: `Vehicle` is `(typeof VEHICLES)[number]`, still exported from there; `onRails` reads the rail group.
3. `checks/i18n.mjs`, on the English: for each select on `vehicle`, one by one on the parsed message (`placeholders` joins the options
   of several selects in one text, as in `troubleList.leftBehind`), `kindsFor(its options without other)` minus those options. Not exactly
   one left: `en <key>: other stands for tram, bus: name all but one`. The six trip keys sit in a short list there (`trip.waitRoom`,
   `tripInspector.firstToCome`, `.fullWaitTip`, `.waitForRoom`, `tripText.termFirstToCome`, `.termWaitingForRoom`) and must leave none. An
   option that is no vehicle: a fault too. The English options already have
   to be in every translation, so the 15 other languages are held to the same list.
4. The same file, `--vehicles`: prints every text worded by vehicle in groups (all kinds, rail, bus panel), plus the 16 or so that name two or
   more kinds under another name (`kind`, `bus`, `mode`, `noun`), for a person to read. Never a fault.
5. `i18n/index.ts#render`, in dev only: when `values.vehicle` is given and the English text selects on it, a kind of `VEHICLES` must be in
   `kindsFor` of that text's options ("ride" is let through), else `console.error` once per key ("shown for a bus, worded for train, tram"). This catches a rail text given a bus.
   Read the options from the compiled English message: the select nodes named `vehicle` in `compile("en", key, en[key]).getAst()`, nested
   ones too (5 texts hold another select inside; a regular expression misreads them). `import.meta.env.DEV` drops it from the published game.
6. docs/localization.md, "The check": the rule, and the steps to add a kind: add it to `VEHICLES`, and to the rail group if it runs on track;
   the check then lists every text that needs words, and the typecheck lists the tables.

**What adding cable cars then does:** on `VEHICLES` alone the check names the 38 texts written for every kind; in the rail group too, 121 texts.
Both counted with the same script. The person adding it words those and is done.

## Traps
- `vehicle.ts` imports `../i18n`, so `VEHICLES` can't live there: the check couldn't load it, and index.ts would import in a circle.
- `kindsFor(["boat"])` must be the bus panel and `kindsFor(["tram"])` rail. A text naming `bus, boat, tram` belongs to all kinds.
- About 12 functions take `vehicle = "train"` when a caller leaves it out (capacityKinds.ts, issues.ts, today.ts and others). Other trees hold
  some of those files, so leave them and list them in the report: dropping those defaults is a second small task.
- A dev error may turn up in the game run. It is a text shown for the wrong vehicle today: report it with its place, don't reword it.

## Proof
- `node trainworld/checks/i18n.mjs --no-scan`: 0 faults, as on master. Then with `"cable"` added to `VEHICLES` by hand: the texts for every
  kind are faults (38 on 12-27), the rail ones aren't; with it in the rail group too, both are (121). Put it back; quote the two counts.
- Typecheck, and one game run on player-typical: open a train line, a bus line and a station; no such console error, or each one named.
- Player text and changelog: none.
## Production files
- `trainworld/app/src/game/vehicleKinds.ts#*` (new)
- `trainworld/app/src/game/vehicle.ts#Vehicle#onRails#use`
- `trainworld/app/src/i18n/index.ts#render#use`
- `trainworld/checks/i18n.mjs#*`
- `trainworld/docs/localization.md`

**Size:** 65 lines, about 40 minutes. Sonnet: the rule, the groups and the counts are settled here.
