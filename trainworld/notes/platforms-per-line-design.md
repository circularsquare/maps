# Click the platforms a line may use

Track lead, 2026-12-28, second version, after Anita tried it herself. Nothing built, no plan yet. Replaces this morning's version (in git, 703022de9) and T-7911's
"any means every platform". What players say: `notes/T-7911-what-players-want.md`.

## Her words, 12-28 afternoon

- On taking away the Pick platforms switch: "was thinking the same thing regarding removing pick platforms. really happy to see that you came up with same thought!"
- "i think the "A" is weird. idk. it doesn't really work. i feel like at a terminal we should just be able to do a certain type of click that doesn't add another stop in the
  stop order, but rather just adds another optional platform."
- Her test: two lines on double track merge, then go into a 6 platform station. "i think this is a pretty canonical thing players would want to do." "both the red and blue lines
  just stop on the middle tracks. (before i make the station a "terminal", it's even worse, with both the red and blue lines stopping and turning on one of the platforms instead
  of pickign 2 middle ones.) the edfault should probably be that the lines try to path onto free platforms."
- "if i put one stop on the bottom platform, then click "A", it ignores my click on the bottom platfform and instead shifts the line back to the center 2."
- "i should ideally juts be able to click any number of platforms to be able to add them as options that line 18 can use, you know?"

## Why it does that today (read in the code, not run)

- **A forgets the pick.** `OpenEnd::open` (`wasm/platforms.rs`) sets the stop to Any or Auto, and routing then chooses again without it.
- **A stop holds one platform or any.** `RunStop` has one `place` and a `Pin`. Settled for 0.5 on 12-14 (a-2026-12-14-53), with a picked list to come later. The save block
  LRS1 already has room for a list of (station, platform), always written empty.
- **The lean to free platforms is weak.** `aimed_platform` ranks platforms by the lines that pass through, then the lines that stop. The lean is worth 1.5 s (`UNAIMED_S`), looks at the
  arrival platform only, and the part about lines that stop counts only for a stop with no platform yet. The way to the outer tracks probably costs more than that; to be measured on her setup.
- **Without a Terminal there is one platform**, whatever the track allows (`end_turn`, `EndWhy::NoTerminal`). Hers, 2026-11-30.

## The design: at a line's last station, lit means used

1. The platforms the line uses are lit in its color. Click another to add it. Click a lit one to take it off. Taking off the only one removes the stop, as now.
2. However many are lit, it is one stop: one number, one row in the list. The same with and without Exact stops. A second stop at that station is still possible with the + in the list.
3. Trains take a lit platform that is free. They never use one that isn't lit.
4. A goes away, and so does the Pick platforms switch. A line that is on A now gets lit platforms: the ones its trains use today.
5. **Default for a new stop:** a pair of platforms no other line stops at, if trains can get there. If there is none, the pair with the fewest lines. A running line never moves by
   itself afterwards (hers, 12-22, T-7432).
6. A platform trains can't get into and out of: the click plans the crossovers with their price, as clicks do now. Where they don't fit, the hover says so.

7. **Terminal.** More than one platform still needs the upgrade (hers, 12-24: "yes using both platforms at end of line needs terminal"). At a station without one, the click that adds a
   second platform plans the upgrade too, with its price, so nobody has to know about it first. A new stop at a station without one gets one platform, a free one if there is one.

At stations in the middle of a line a click moves the stop, as now (with Exact stops it adds one). Several platforms there can use the same list later.

**Changes her yes of this morning** ("yeah they can do every platform"): with every platform by default, red and blue would both spread over all six. Now it is two free ones, and one
click for each one more.

**Doesn't cover:** ends where trains turn past the station (Dale X at Xinzhuang). That stays its own piece of T-7911.

## To settle

- **Go-ahead on this design.** Asked 12-28, with the default (two free platforms, not all) named.
- Rule rows that change, wording to her once she says go: E30 (which platforms a turn stands on), R93 (A), R67 (what a click does), R71 (numbered circles), maybe D2 and R80.
- For the plan: measure the lean on her setup; how capacity is shared where two lines have some platforms in common; the finder in `notes/T-7911-plan.md` (every platform with a way in and
  out) is still needed; whether an end needs one circle a platform, not two.
