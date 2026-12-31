# T-8497: last stops look like normal stops unless it matters

**Call made mid-build, 12-30 21:10 (orchestrator, to t8497):** Good, go straight on, the review comes after. Now: the other tests the plan names (t6901, t6543, the one in mend_tests.rs and every stop, sign and end filter) in one call; WASM once; typecheck; gates. T4773's new setup with two arriving tracks is fine if every assertion about the click stays; keep the old four two-way tracks as one extra scene if it costs only a few lines, since players do have such stations. Then the one game run on her Macau save (a copy in your scratch folder): the last stop of a tram line is a normal dot; right click on the station's box, away from the dot, closes the loop; a Terminal there brings the signs. Two pictures in your scratch folder: the last stop beside a middle stop, zoomed in enough to compare them, and the same stop with a Terminal. Fate done if all pass.

**Call made mid-build, 12-30 21:17 (orchestrator, to t8497):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8497-T-8497-code-written-20261230211423352972-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-30 21:22 (orchestrator, answering t8497's question 1):** Your first way: open cable Line 1's ring in the copy and close it again by right click on the station's box, away from the dot. That is the very case she reported. One right click on the tram's box too: the hover must not offer a loop there. Both pictures of tram Line 3 at Qiaoguang Rd, without and with a Terminal. No new track. Question: "Macau day 2 read-only inspection shows neither tram has a close-loop offer. Tram Line 3 is Simple and can show the dot and Terminal at Qiaoguang Rd. Cable Line 1 is a closed ring and can be opened and reclosed on the station box. I would verify right click on both the tram box (no loop available feedback) and cable box (closes), and take both pictures of Line 3. Alternative is laying new tram track in the copy to make a loop. Which do you prefer?"

**Call made mid-build, 12-30 21:25 (orchestrator, to t8497):** Yes to your fix: the Terminal's removal is checked on a separate double_line fixture, your restoration step goes, every original assertion stays. Now finish without another stop unless something real fails: t6901 and the Berlin end test filtered (no second full suite, the landing runs it), WASM, typecheck, gates, then the Macau run as agreed (cable Line 1 opened and closed again on the station's box, no loop offer on tram Line 3, two pictures of Qiaoguang Rd without and with a Terminal, close enough to compare with a middle stop). Fate done if it all passes.

Track lead, 2026-12-30. Read on master (4 files, all [R]); counted on 36 held saves; no game run. One small landing, before T-8371 L1. Checked (`T-8497-check.md`), its points are in.

Hers, 12-30: "i guess i feel like the last stop icon looks a bit unconcordant with the normal stop buttons, especially in simple mode. like i kinda wanna just see a normal station
dot there. i feel like we only really need to see the new last stop icons if we're in exact mode or if there's a terminal constructed there and it's the last stop of the line."
And: "right clicking doesn't work for some reason. oh never mind it does, i just have to right click on one of the new last stop buttons".

## 1. The rule

**A line's last stop has turn back signs with Exact stops, or at a station with a Terminal. Anywhere else it is a stop like the line's others, with the same dot and the same clicks.**

| At a last stop without Exact stops or a Terminal | Today | After |
|---|---|---|
| Double track | a sign on each platform, at every zoom | the normal dot |
| More platforms for trains coming in that way (four tracks) | a sign on every platform | the normal dot, and from zoom 14.5 a circle for each of those platforms, as at other stops |
| Click the dot, or a lit circle | takes the stop off (R93, R67) | the same |
| Click an unlit circle | trains turn there (R67) | the same |
| Click the platform on the other track of a double | trains turn there | **gone**: no button. With Exact stops, or with a Terminal, it is there |
| Shift+click, right click | on the signs | on the dot, the circles and the station itself |

**What she loses, so she is told:** without Exact stops or a Terminal, she can't choose which of a double's two platforms trains turn at. The game picks the quicker one, as it does until someone clicks.
Counted (`artifacts/trainworld/scratch/track-lead/ends8497.mjs`): of 1,726 such last stops, 1,662 are on a double or have one platform for the trains coming in, and a player had picked the platform at none of them.
64 have two or more such platforms and keep circles. One of those was picked, and its circle stays lit.
Signs stay at 543 last stops with a Terminal and 298 with Exact stops.

**Nothing picked before is lost.** No save, stop or route changes: this only changes which buttons are shown. A platform picked on the other track stays picked until the stop is moved or taken off.

**Right click, the cause:** the hover and the left click take the button under the pointer or else the station as it is drawn (`lineTool.ts` `aimAt`, `onStation`). The right click and the long press take a button only (`stopMarkers.ts` `pick`).
So the station's hover says "Right click to close loop" and the click does nothing. All four should find the station by one function.

## 2. What changes

1. `wasm/platforms.rs`, one question on `TurnEnd`: does it have signs: `d.exact || click == EndClick::Adds`.
   - `station_platforms`: `end` is only an end with signs (it already leaves out `AddsStop`), and so is the extra side in `ends`. Without one, the side's buttons are `stop_places`, as at any stop.
   - `line_turn_signs`: no row for an end without signs. Kind 0 with Exact stops stays.
   - `plan_click` and `reach_row` keep `TurnEnd` as it is: an unlit circle at such an end still moves the stop, by the same code.
2. `app/src/map/stopMarkers.ts`: nothing in `buttonsFor`, `wholeStop` or `usersOf`. They read `turn`, and without it the last stop takes the normal stop's branch. Rewrite the comments that say "where it turns back".
   - If the stop's lit platform is one on the other track, no circle would be lit: `buttonsFor` then gives the dot already, as it looks only at sides with a lit circle. Look at this once at a four-track last stop.
3. **One function for "the stop under the pointer"** in `StopMarkers`: the button, else the drawn station. `aimAt`'s `onMark ?? onStation()`, the `contextmenu` handler and the long press in `pressDown` use it.
   - The long press keeps its order: button, then a waypoint's dot (drag), then the drawn station (loop), then track (waypoint).
   - **Right click and long press take the drawn station only where the line stops** (`isStop(tierOf(id))`): only there does the hover offer it. Else a finger held on track inside a station the line passes would no longer put a waypoint there, and
     a bus or port stop would answer about loops. On a button they work as today, whatever the station is.
   - Where the line stops, a right click on the drawn station does what it does on its button, also for a middle stop ("Right click the first or last stop to close a loop") and with Exact stops.

No save change, no new string. No rule row: R67 and R93 stay true word for word.

## 3. Player text

None in the game. `stopMarkers.needsTerminal` still shows with Exact stops.
- Wiki, `line-capacity.md`, "Turning on more platforms". First sentence, old: "While you edit a line's stops, the station where it turns back shows a sign on each platform." New: "While you edit a line's stops, the station where it turns back shows
  a sign on each platform if it has a terminal or the line has Exact stops." Last sentence, old: "Without a terminal, a click moves the stop to that platform." New: "With Exact stops and no terminal, trains turn back on one platform."
- Changelog, two raw items: "without a terminal or exact stops, a line's last stop is a normal dot, and the game picks which platform trains turn back at"; "right click works on the station itself to close or open a loop, not only on its dot".
- `docs/ui-building.md` "Platforms at a line's end": the first paragraph gets the rule from section 1, "Without a Terminal" becomes "With Exact stops and no Terminal", and "A normal line's other stops" becomes "A normal line's stops".

## 4. Tests

In tests that exist:
- `plats_tests.rs` `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it` (R67). **Expected result changed, approved here:** four buttons at a four-track last stop become the two for trains coming in, and `across` with them. The rest stays: the
  click on the other one moves the end there. Added: no signs. With Exact stops on: signs.
- `t6901_any_marks_the_platforms_it_uses` (R93): the Terminal keeps two signs. Terminal taken off: no signs, one lit button.
- `t6543_only_turning_ends_with_extra_room` (R93) reads the signs of an end that has no Terminal yet. **Expected result changed, approved here:** no signs at W, B or D before the Terminal, `[true, false, false]` after it. Take the two
  platforms from the station's own platforms instead of the signs. Its clicks and lit counts stay.
- `mend_tests.rs` about 1285 reads `line_turn_signs` to see where Line 11 ends. If that line has neither, read the last stop of its run instead: **approved**.
- Any other test that reads signs or counts buttons at a last stop without either: approved to expect the ordinary buttons. A test whose *click* no longer works, or whose route changes, is a stop and a question.
- App: typecheck and one game run on her save from the pictures or any normal line: the last stop is a dot; right click on the station's box, away from the dot, closes the loop; a Terminal there brings the signs. Two pictures.

## 5. Production files

- `trainworld/sim/src/track/wasm/platforms.rs#TurnEnd#station_platforms#line_turn_signs`
- `trainworld/sim/src/track/wasm/plats_tests.rs`, `trainworld/sim/src/track/wasm/mend_tests.rs`
- `trainworld/app/src/map/stopMarkers.ts#pick#pressDown#buttonsFor`
- `trainworld/app/src/map/lineTool.ts#aimAt`
- `trainworld/docs/ui-building.md`, `trainworld/wiki/line-capacity.md`, `trainworld/changelog/next.json`

Order: after T-8473 landing 1, which changes a line each in `platforms.rs` and `stopMarkers.ts`. Before T-8371 L1.
About 40 minutes. Sonnet, Neon or Astra: the calls are made here.

Goals: Track 6 ("anything you pick stays") holds; Track 8 (at most 120 rules) unchanged.

VERDICT: simplest
