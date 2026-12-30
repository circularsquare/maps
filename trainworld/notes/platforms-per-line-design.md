# Click the platforms a line may use

Track lead, 2026-12-28, second version, after Anita tried it herself. She said yes to the design 12-28; and to the rule wording, with a limit of 60 s for free platforms. All wording is approved, and "this general tsructure is good to build". Nothing built. Replaces this morning's version (in git, 703022de9) and T-7911's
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

**Changed 12-28, her yes (a-2026-12-28-47: "these changes are fine. yes new crossover rule"):** a click never buys or plans a Terminal. Without one, a click on another platform moves the stop, as today, and
the hover says "Build a terminal to use more than one platform".

## The design: at a line's last station, lit means used

1. The platforms the line uses are lit in its color. Click another to add it. Click a lit one to take it off. Taking off the only one removes the stop, as now.
2. However many are lit, it is one stop: one number, one row in the list. The same with and without Exact stops. A second stop at that station is still possible with the + in the list.
3. Trains take a lit platform that is free. They never use one that isn't lit.
4. A goes away, and so does the Pick platforms switch. A line that is on A now gets lit platforms: the ones its trains use today.
5. **Default for a new stop:** a pair of platforms no other line stops at, if trains can get there. If there is none, the pair with the fewest lines. Up to 60 s on the round trip (hers): the 1.5 s lean isn't enough here. A running line never moves by
   itself afterwards (hers, 12-22, T-7432).
6. A platform trains can't get into and out of: the click plans the crossovers with their price, as clicks do now. Where they don't fit, the hover says so.

7. **Terminal.** More than one platform needs the upgrade (hers, 12-24: "yes using both platforms at end of line needs terminal"). At a station without one, a click on another platform moves the stop there and
   buys nothing: on a built station a Terminal is paid at once and is final. The hover's second line says to build one. A new stop there gets one platform, a free one if there is one.

At a stop in the middle of a normal line, zoomed in, the platforms show too where there is a choice, as Anita said yes to (a-2026-12-28-40): a click on another moves the stop there, a click on a lit one takes the whole stop off (`T-8169-plan.md`). Several platforms there can use the same list later.

**Changes her yes of this morning** ("yeah they can do every platform"): with every platform by default, red and blue would both spread over all six. Now it is two free ones, and one
click for each one more.

**Doesn't cover:** ends where trains turn past the station (Dale X at Xinzhuang). That stays its own piece of T-7911.

## Her yes and additions, 12-28 later

"yeah i think this makes sense." "default being 2 platforms is fine i think. though people should just be able to click more platforms to allow it to spread out over all 6." On 1.5 s: "doesn't sound
like enough but idk". On the hover: "Allow Line 2 to use this platform to terminate" or "Disallow Line 2 from using this platform to terminate" "or something". On the circle: "not be a < or > sign, but
rather a terminate sign (still pointing in a certain direction relative to the track). we might even want to offer both a terminate sign and a < or > ? idk. so that people can choose whether they want to
add it as a terminal or to add it as a normal stop? cuz like for people who want the line to continue past and loop around". Then: "we dont necessarily need to build like more explicit passing track
handling right now, but its probably worth thinking about how we might build terminal logic in a way that could be extendeable into more explicit passing track handling (this line runs on this track past
this station, or this line runs into this platform idk)".

## Her 7 track case: one-way platforms

Her words, 12-28: "when i extended this double track into 6 /7 tracks it actually made the top 4 one way and the bottom 3 the otehr way. which maybe partly explains why in the curent game it was reluctant to
use the bottom 2 tracks to turn. other people are probably also making this sort of mistake. how might we handle this?"

- **Why the tracks come out that way** (`bundle_widen`, T-4993): every new track copies the nearest track it grows from, so a double becomes 4 one way and 3 the other. That is right for a station trains
  run through, and nothing crosses.
- **Why it matters today** (read in the code, not run): the second platform of a turn is the track's partner (`other_platform_slot`), and partners always run opposite ways. By the pairing rule (T-4033) the bottom track of
  her seven is paired with the second from the top, the next one up with the third, and the two middle ones with each other. So two neighbours running the same way are never a pair. Some platforms are also
  refused with "One-way track runs the wrong way".
- **What trains can do already:** turn on one-way track and run back against its way to a crossover, at full speed within 450 m of the platform (`stubturn.rs`, R73). No track's direction changes (R12, and hers 12-17:
  clicks never change a direction).
- **So:** at a line's last station a track's direction doesn't matter for turning back. Every platform there gets the turn back sign, and that click is never refused for one-way track. Players don't have to
  notice the directions.
- **Crossovers follow the rule the game has (D1), for each platform the line turns back on.** The ones already there count, whoever laid them. New ones are planned where trains can't turn back on a platform
  without them, or where one saves more than 20 s. Hers, 12-28: "if its technically possible for trains to run using ur placed crossovers but still would benefit a lot from laying new ones, it should suggest
  laying new ones. we should just try to be consistent with existing crossover rules too. dont want to complicate this too much. i dont think "the fewest" is necessarily the goal. just something intuitive and
  not clunky to play with." Before that: "this definitely seems like the messiest / riskiest part of it."
- **In her case** one X on the double, before it widens, would let trains reach all seven and get back from all seven.
- **The price of that X:** all trains go through it, so at some number of trains it is the limit, not the platforms. Capacity has to count that and say so.
- **Any set of platforms can be chosen.** Hers, 12-28: "would pairing make it so that you can't choose any pair of platforms? thats slightly annoying / would be confusing to players." So a track's partner plays no
  part in turning back: not in what can be clicked, what is used together, the default, or where crossovers go.
- **The default pair** is two free platforms side by side, sharing an island where there is one, not a track and its partner.

## The signs

Picture: `artifacts/trainworld/review/platform-signs-2026-12-28.png` (a drawing, not the game).

- **Turn back:** an arrow against a bar, pointing the way trains come in. One a platform at a line's last station. Not the U-turn arrow: the track end warning already looks like that.
- **< and > beside it, only where the track goes on past the station** to somewhere trains can turn or loop. They mean stop and go on. This is Dale X's case.
- A line turns back at the station or goes on past it, not both: clicking one kind turns the other kind off.
- The lit sign also tells what the line does today: a line that already turns past the station shows lit > and <.

## One model underneath, so passing tracks fit later

**For each direction at a station, a line holds what it does there and on which tracks.** What it does is one of: turn back, stop and go on, run through. The tracks are a list.

| What the player wants | What it does | Tracks | When |
|---|---|---|---|
| Line 2 ends on these platforms | turn back | several | now |
| Line 2 stops here, turns farther on | stop and go on | one each way first | second |
| Line 2 stops at any of these mid-line platforms | stop and go on | several | later |
| The express runs past on this track | run through | one | later |

- "Run through on one track" is what a waypoint on that track does now (R25), so it needs a sign and no new routing.
- **The limit:** several tracks mid-line work only where a train can get back to the line's own track before the next stop. Otherwise it is another route, not a platform choice (`notes/T-5456-platforms.md`).
- For the first landing this asks two things: the list is saved with what the line does there, not as "platforms of an end"; and the finder of ways in and out takes a station and tracks, not an end.

## Order

1. Turn back signs, picked platforms, the new default; A and Pick platforms go (T-7911 landing 1 with T-8169).
2. < and > at a last station, with turning past the station (T-7911's second piece).
3. Later, not planned: several platforms mid-line, the run through sign.

## Hovers

| Where | Old | New |
|---|---|---|
| Turn back sign, not lit | Move the stop to this platform | Allow {line} to turn back at this platform |
| Turn back sign, lit | Remove the stop at this platform | Disallow {line} from turning back at this platform |
| The only lit one | Remove the stop at this platform | keep |
| Second line, no Terminal, on a platform that isn't lit | new | Build a terminal to use more than one platform |
| < and > | Add a stop at this platform | keep |

Hers, with "terminate" changed to "turn back", the game's word (`docs/text-style.md` word list). Gone: "Pick platforms", "Any platform", "Turn back on any platform", "Trains use any platform here".

## Rule wording (her yes 12-28: "fine" to R93, E30 and D2, "first 3 seem good" to R67, R71 and R48)

- **R93** old: At a turning end with multiple places and arrival buttons, A opens the end to any platform and clicking it lit removes the stop (R67, R71).
  New: At a Terminal where a line turns back, clicking a platform adds it, clicking a lit one takes it off, and taking off the last one removes the stop.
- **E30** old: A turn stands on its arrival platform track, and on its partner too where a line ends unpicked at a Terminal and scissors or a branch join them.
  New: Trains turning back at a line's last station use whichever of its lit platforms is free, whichever way its track runs; using more than one needs a Terminal.
  (Approved 12-28.)
- **The lean, in "What the player set stays"** old: An Auto stop leans 1.5 s toward the platform fewest lines pass through without stopping, then the one fewest other lines use (Anita, 2026-12-21).
  New: the same, then: A new stop at a line's last station takes the platforms fewest other lines use, if that adds at most 60 s to the round trip.
  (Her 12-28: "i think we shouldnt do 'however many secconds that adds' that sounds like it might cause weird long detours. should probably have some limit. idk. 60s?")
- **D1 and D2** (her yes 12-28: "yes new crossover rule"). D2 goes; D1 covers it.
  - D1 old: The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s.
  - D1 new: The game lays new crossovers only where a line has no round trip or can't turn back on a platform it uses without them, or one saves over 20 s.
  - D2 old, to go: A Terminal station always gets arrival-side scissors on the arrival track and its partner, whatever the cycle needs.
- **R67** old: Clicking another platform of a station moves the line's stop there; with Exact stops, a platform you picked stays and the click adds another stop.
  New: Clicking another platform of a station moves the line's stop there; with Exact stops, a platform you picked stays and the click adds another stop (turning back at Terminals: R93).
- **R71** old: Each exact stop in `made`, ring laps too, gets a numbered row; only A or a numbered stop fills a circle.
  New: Each exact stop in `made`, ring laps too, gets a numbered row; only a numbered stop fills circles, one for each platform it uses.
- **R48** old: Running an exact line pins all stops except ends open to any platform, and every click changes just one stop.
  New: Running an exact line pins all stops, and every click changes just one stop.
  With it, "On an exact line every stop is set except an end open to any platform (`R48`, `R93`)." becomes "On an exact line every stop is set."

No row is added. For the plan: how capacity is shared where two lines have some platforms in common; the finder in `notes/T-7911-plan.md`; where a new stop's free pair needs crossovers, the price shows as
now.
