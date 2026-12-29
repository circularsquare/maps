# Repeat asks

Things Anita has raised more than once. Before filing anything she asks, grep this file and ARCHIVE.md for it. A match
is a repeat: add her new words to its entry. The next brief carries the whole entry and starts by saying why the last
fix didn't reach her, read from the code, before any new fix. A repeat closes when she says it's gone on 8800, not on an
agent's measurement. Don't ask her to test one until we think it feels right on 8800 (her 11-25); mention progress
meanwhile.

## The loading bar sits at 90% for minutes

- Her words: 11-25 02:26: "still fills to 90% and then stops for a while and i have to wait minutes for the demand.
  this is literally like the 10th time ive brought this up"; the 11-22 call to show 90% as half the bar "doesnt seem
  to actually apply here". 11-25 02:35: "the cities that sit at 90% are inconsistent. they tend to be larger cities,
  but its nothing about the cities themselves. any city can sometimes load fast and sometimes slow."
  11-27 19:16: "is it expected that the selected city sometimes still takes > a minute to load? im experiencing that. on using oen core."
  11-28 10:00: "im waiting for like 3 minutes for chongqing demand bubbles to load. is that expected? (ive asked this before, ideally you should just be able to find the answer)". Cause and fix: notes/T-4501.md (a city a new line first reaches waited for the whole recalculation).
  11-28 14:06 (on T-4640, the quick stage for edits opening new cities): "if i forget and ask about it again in the future you should know that this is why / you should be able to remind me rather than rederiving it from scratch". So: a city a new line reaches shows rail at the first estimate, about 78 s on her Asia save on one core (T-4614); under a minute needs T-4640 (P3, later, her call).
  12-11: "the issue is that it shows 'a few seconds left' then jumps to saying like '4 minutes left' and actually ends
  up taking about 4 minutes"; "the first 50% loads in like 2-5 seconds ... then the second 50% shows a more realistic
  '4 minutes left' and takes like 4 minutes". Still there after T-5826 (artifacts/trainworld/scratch/v5826/samples.md).
  12-17: "the time it takes for a city's demand bubbles to come into view and like for me to click on a demand bubble to
  see its destinations is still pretty slow if it happens to get stuck behind something. can wait for about a minute";
  then "yup we should definitely answer from last finished figures." Filed T-6924 (destinations from the last finished figures).
- Claimed fixes: T-793 (10-21), T-884 (10-21), T-1195 (10-24), T-2552 (11-05), T-2638 (11-07), T-3876 (11-20),
  T-3881 (11-20), T-4051 (11-24), the half-bar shift (11-22, app/src/game/loadBarCore.ts), T-5826 (12-11). Open: T-344
  [P4], T-6184 [P1].
- Why they didn't hold (T-4263, from her 11-25 diagnostics and the code): seven of them changed the bar's model, not
  the wait; T-4051 sped up a zone with no figures. Her Shenyang wait was a whole recalculation no question can answer
  from: 24 s after the load's first final the pool was cut 2 -> 1 (the load-time memory check left out the aux worker;
  fixed in T-4263) and everything was solved again on one worker for 4-6 minutes. T-4204 had stopped the same re-solve
  after a restart, not after a cut, and measured with "Use more cores" off, where this never fires; her tab had it on.
  Her, 11-25: "i feel like that might not be the whole issue, but its a good find." Still open: after any edit on her joined-up Asia save, a city's bubbles wait for the whole solve (T-4265).
  The bars themselves (T-4264): every bar ran a time guess into a 95-99% cap that the never-back rule then held, shown
  at 83-91%; the top bar's "Loading data…" for bubbles had its own 3 s guess to 95%, never the half-bar shift, and
  never looked at the running solve. Now a guess stops at half; past half only on the workers' own-pace time left.

## Panning with a build tool lags on big saves

- Her words: 12-17: "panning on large saves while in station placing and track placing mode is still laggy on big saves. i
  think this is the second time you've said it was done and i didn't notice any real change, so maybe theres a misunderstanding
  somewhere? the lag doesn't scale with how much is on screen, just how much is in the world. i can be in a different country and
  itll feel slow."
- Claimed fixes: T-6891, T-6892, T-6894 (12-17), each checked only on a fresh Berlin game.
- Why they didn't hold (notes/pan-lag-world-size-2026-12-17.md, measured on asianita-day633): a CSS `:has()` rule from 12-12
  (style-inspector.css, the line panel's alert text) makes Chrome restyle the whole page, one label per station across the world,
  on every tool tag change: 16-29 ms each, 0.9 ms without it. The earlier tasks cut per-frame work that was small. Open: T-6936
  (the rule), T-6937 (Snap beside), T-6938 (marks rebuilt each frame), T-6939 (terrain tint stall).
- 12-17 ~22:40, on 8800 a075294de (T-6936 in): "pan speed feels great btw! and yeah with snap beside it's still a bit alggy"
  (T-6937). Tool panning closed by her word. New, with no tool: "it does feel a tad laggy to pan even when no construct tool is
  selected ... seems to scale with size of world ... even if i'm just looking at empty space" (T-6946, being profiled).

## Edits on her Asia save take about a second

- Her words: 11-24 18:50: 1 s between track clicks, stations 1 s to show. 11-25 00:51: "the game reworking the whole
  network after each edit is really the target". 11-25 02:26: "like the 10th round of placing station fixes ... the
  first station lands, subsequent stations dont ... partition where we're currently editing from the rest of the
  network so that nothing scales with the save size ... deleting track still takes like a second to respond". 02:44: "creating a
  new line should really be instant ... ideally it falls out of a general edit speed solution ... nothing is changing
  anywhere on the map. deleting a line also seems like it should be instant."
- 11-25 04:18, on the hold stage: "i am not fully understanding it i think, but currently i am not a fan of this hold idea. if the finished look doesnt arrive until 500ms after a click or 5s after a click, thats basically not faster edit speed at all ... did we decide that theres no way to just silo off whatevers on screen and just have our edits only depend on the nearby stuff? why does that not work? i want to be able to tell within like 100ms whether there's are any conflicts with the click we've made, and i want it to confirm that the click goes through or it doesnt. any conflicts should be local, so there should only be a bounded amount of things to check. i dont understand why this still has to scale and take on the order of 500ms. if it's not possible, just say its not possible. i dont want you to hide things and say that you'll figure it out if we dont actually have a plan to fix it."
- Plans and fixes: the T-4144 plan (11-23: show each edit at the click, the checked version in a third of the time);
  DECISIONS T-4097 (11-25: root cause first, drawing at the click deprioritized). Each later stage cut one step
  (T-4240, T-4214 A, T-4153 s1-5, T-4150 s1); the steps left still scale with the save.
- Why: no design took every step of an edit off the save's size; each stage removed one. 11-25 the reworked design
  still put a timer (the hold) first and maps-c5 passed it on as a recommendation; her 04:2x: "i've literally asked as
  explicitly as i possibly could, that we should *only be targeting the root cause!!!! we should not be doing any of the
  cheap fixes!!"
- Now: Gemini's end-to-end design, artifacts/trainworld/gemini/ask-0226/editscale.md, goes to her before building.

## Orchestrators drift heavy and cycle fast

- Her words: 11-25 02:26: "this orchestrator did not last very long. are we sure we're following normal orchestrator
  practices to stay light? i feel like i have to ask this every 4 orchestrators, we quickly drift."
- maps-3e (about 2.5 h): read whole reports, diffs and Gemini reviews itself, fixed tools itself, wrote long briefs
  inline, retried failed landings.
- Light: briefs in files, report heads only, review findings go to the fix agent unread, tool fixes go to agents,
  landing with `finish` only.

## Too much review and testing during development

- Her words: 11-27 ~14:30: "i feel like we maybe rely too much on review, especially when we aren't actually ready to
  ship. this is a repeated complaint of mine. how might we make changes to speed up development time / require less
  review and testing during active development?" Earlier: 11-24 "review, not playtest"; the 11-24 testing budget.
- Adopted 11-27 (her yes to 1-5; notes/workflow-review-2026-11-27.md): development lands on its own tests, only save, slot and cash diffs get review, only save, edit-loss, crash and wrong-money findings are fixed then, no waiting for Gemini; one Gemini pass at release prep with notes/release-findings.md. Where: docs/orchestrator.md "Landing, commits, 8800", publish skill step 0, DECISIONS.md Tooling and process, T-4426 (occasional non-default settings check). Closes when she says development feels faster.

## Station ghost box and arrows misaligned with target tracks

- **Closed.** Her 8800 check 12-08: alignment good (`T-5126`).
- Her words: 11-30 21:17 (on `905cf088`): "ghost of station box still isnt consistently aligned with the track its gonna be on. neither are the arrows."
- Claimed fixes: `T-4870` (11-30), `T-4991` (11-30), `T-5067` (11-30), `T-5090` (11-30), `T-5126` (`809ceaed8`, 12-01, awaiting Anita's confirmation on 8800). Open: `T-5126` [P1].
- Why prior fixes missed: `pickPreview` scaled arrow offsets by `grow = boxLinePx / gap` (1.3x-7x at z14-16.5), drew straight chords on curves, `pickSpan` returned `ST_SPAN` on 1/2-track pieces, unjoined picks dropped spreads, and `pick_pushes` passed `plen = 0`. `T-5126` fixed all five in `stationTool.ts`, `spread.rs`, `across.rs`, `draw.rs`.

## Island platform at dead end of double track does not part tracks

- **Status 12-25:** `T-5127` landed 12-08. No word from her found since.
- Her words: 11-30 21:17 (on `905cf088`): "placing an island platform station at the very end of a double track seemms to not part the tracks so it just looks as if its a side platform station."
- Claimed fixes: `T-3976` (11-30), `T-4828` (11-30), `T-5088` (11-30), `T-5089` (11-30), `T-5127` (`c9f2be79e`, 12-01, `c196`, awaiting Anita's confirmation on 8800). Open: `T-5127` [P1].
- Why `T-5089` missed: `Stop::Loose` only ran for anchor stations with `PlatformAt::On` faces; clicking a dead-end node fell through `anchor_clear_of` (`p.n == 1`) into a plain node `Op::Station` with no faces or spread. `T-5127` extended `anchor_clear_of` to anchor dead-end template stations inward so `T-5089` parts tracks to the dead end.

## Bare double vs quad track zoom-out width mismatch

- **Status 12-25:** a new line drawing replaced the old one in 0.5.1. Her 12-23: "i liek new line drawing i thinkits fine as is basically". The old drawing is deleted by T-7302.
- Her words: 11-30 21:18 (on `905cf088`): "double track seems to now be drawn differently from other track. like double track still gets thickening as we zoom out. would rather have its appearance match, say, how quad track looks when we zoom out. im talking about bare track, no lines or anyhting on it. on level/speed/profit mode actually it seems to be reversed, double track gets less thickening while individual tracks of a quad track are thick. would rather have them both look thin."
- Claimed fixes: `T-4704`, `T-5068` (11-30), `T-5130` (`098c0437d` + `1773bbea6`, 12-01). **Reopened 12-02** (`T-5265`): Anita uploaded a screenshot showing single-track segments thin and 2-track bundle segments much thicker in colored views: "how we draw line thickness is inconsistent, in level/speed/profit mode... lets have them all look like how single track currently looks. lets actually also apply this to 'line' coloring view thickness: track thickness should be the thinner variant".
- Why `T-5068` missed: only removed `G + 1.0` floor on `F_MEMBER` (3+ tracks/`apart`), leaving normal bare double on the old solid-pair path, and reversed on Level/Speed/Profit (`wLine`). `T-5130` unified `bareOpen` tracks down to `G = 4 px` in `rendererDraw.ts` and `rendererShaders.ts` (left colored view bundle vs single widths inconsistent).
- Her words: 12-03 12:00 (on `37e5638d`, `artifacts/trainworld/t5265-line-mode-thickness.png`): "in 'line' coloring mode the thickness of tracks is inconsistent. ive complained about this a lot of times. in fact, i think it was consistent earlier and then we made a change that made it inconsistent. the other modes (traffic, level, speed, profit) look fine, but 'line' looks inconsistent. earlier, it was the other way around, with 'line' looking good, but level, speed, profit looked bad." (`T-5265` stays OPEN — fix `Line` view width parity with Traffic/Level/Speed/Profit!).
- Why Round 1 missed `Line` view (`T-5265` Round 2): `T-5130` unified dark track strokes only (`u_kind != 1`), leaving coloured `Line`-view line strokes (`u_kind == 1`) on 2+ track pieces/crossovers using the 1.24x double-track scale vs 0.71x single-track scale (`lfd = 0` for all built lines fixes it, awaiting 8800 confirmation).
- Her words: 12-10 ~12:40 (on `a3f960d93`, `artifacts/trainworld/review/her-8800-2026-12-10/line-view-width-quad.png`, bare track in Line view): "also in line view, tracks have inconsistent width at medium zoom again. i think this is like the 5th time ive complained about this, so we should really try ot look for a more general fix. its not blocking or super urgent but yeah. you can kinda see that the single tracks that go into this quad track are thinner than" -> T-6066 (general fix: one width rule for every track in every view).
- Her words: 12-14 ~16:40 (0.5.0.2 on 8800, Berlin): "a tram line's visual thickness juts changes a lot when i would want it to be
  uniform. seems like it gets thinner whenever nearish an island platform." And: "visual weird drawing of high speed line: the white
  stripe in between the green line disappears / fills in for a portion when it gets close to the purple tram line." Pictures:
  `artifacts/trainworld/scratch/orchestrator/berlin/` (`tram-width-a.png`, `tram-width-b.png`, `hs-stripe-fills.png`).
- Why earlier fixes didn't hold: a line on both tracks of a double is sent as one stroke, or as one per track beside platforms and on
  quads. T-5265 (12-03) gave both forms one width; T-6143 (12-11) added the tracks' spacing to the first form only, and the test checks
  each form alone. The stripe: T-6176's first landing (12-11) drops it wherever a line narrows at all, and any line within 20 m
  narrows it. `notes/line-width-changes-2026-12-14.md`. Open: T-6176 (one width for both forms, stripe back); no task yet for lines on
  other tracks narrowing each other.
- Her words: 12-17 ~20:00 (on `5cfe45175`, after T-6900 L1; Leeds, Edward St to New York Road; pictures and save in
  `artifacts/trainworld/scratch/t6900/fetched/`): "first screenshot: 3 thin blue lines, then 2 thick blue lines, then 2 thin blue
  lines. second screenshot: 2 thin blue lines, then 2 thick (so thick they touch and dont show any white between them), then 2 thin
  blue lines. third screenshot: just 2 lines. this looks good. these 3 screenshots are taken of the same spot at pretty similar zoom
  levels. it just is quite jarring." Passed to T-6900's step-4 run (Astra t6900), which names the cause from the code first.
- Her words: 12-20 ~10:15 (on 8800 08c05d819, her Warsaw save, pictures artifacts/trainworld/review/warsaw-bundle-*-2026-12-20.png and warsaw-swaps-*-2026-12-20.png): "the top green track changes thickness when it really shouldn't" ... "no i dont want to change bundles in general. i just dont want lines like repeatedly aggressively changing thickness. the order swapping also seems quite over the top ... the red and yellow lines swap order 3 times in a very short distance. that should never be possible ... we've solved this changes too frequent problem i think twice in the past already. im not sure how we reintroduced it. it looked fine on live" -> T-7258 (P1).
- Her words: 12-20 ~20:05 (on 8800 63ef9cf7f, the 0.5.0.5 cut with T-7258 in; her Warsaw day-382 save, Warszawa Zachodnia and al. Prymasa Tysiaclecia; pictures `artifacts/trainworld/review/warsaw-lone-green-{1,2}-2026-12-20.png`): "line drawing also still looks bad. there is no reason for this green line to thicken here and unthicken shortly after. it is nowhere near being bundled and it still thins out. lines should only be thin when they are bundled and bundling should only happen when they would overlap. this is like the 8th time ive brought this up. what was the misunderstanding?" The misunderstanding: each fix took one cause (the swap wobble, one join) and closed on a screenshot of that spot; her rule itself was never written down, and `docs/ui-map.md` still lists sanctioned width changes for a lone line (`WIDTH_CHANGES`). -> T-7302 (P1): the rule is the goal, every width change that breaks it is listed first. ~20:25, after hearing the plan: "wait ok i complained about line swapping but also about this other thing. we just only filed one task? fine for it to go into next update. sinec drawing looks messed up right now. i'm not even sure if what we curently have is even an improvement tbh. but whatever. one way in which what we currently have is a regression is that the thickening happens super suddenly on 8800 but more gradually on 0.5.0.4. i liek the more gradual." Both complaints went into T-7258 (swapping done, width only partly; T-7257 closed); the swap shear is T-7254 (done, next update). The regression is added to T-7302's diagnosis.
- Her words: 12-20 ~20:55 (after hearing that published builds draw lines the old way; pictures `artifacts/trainworld/review/warsaw-reduta-traffic-2026-12-20.png`, `warsaw-prymasa-line-2026-12-20.png`): "lets stick with the 8800 version. there rae definitely some real issues with published. ... the main remaining things are like * thickness changes too suddenly * bundling happens too early / the fade/shift toward bundling starts happening too early (should always remain covering track, i thats possible (it might be really hard idk) * track turns too suddenly, in general when lines are drawn i think we should try to avoid their angle changing super sharply, especially if the actual track doesn't turn much ... im pretty sure we like literally fixed exactly this issue for "line" view and its stillbroken on "traffic" view. this purple track gets bent upward to bundle early with the red/yellow/green lines, and its drawn completely off its track. ... the proper thing to do would be to just keep it on its track. and only bundle it once we're zoomed out too far for it ot matter at all. ... i think every time you'ree like "yes it's totally clear now" and go off and build something that doesn't work." -> T-7302 becomes a design round: a mockup of the rule on her Warsaw save, in both views, that she judges before any game code (scratch/orchestrator/brief-line-mockup.md).

## Waypoint placement silently does nothing and plays success pop sound

- **Status 12-25:** `T-5203` landed 12-02. No word from her found since. The cause under it, waypoints kept apart from stops, is T-7727 and T-7782.
- Her words: 12-02 15:20Z: "also sometimes waypoint placement still just doesnt place the waypoint, though it doesnt show a rejection / reason why, and it makes the success 'pop' sound. we shouldn't play the sucess sound if it didn't actually place a waypoint.."
- Prior fix: `T-5158` (2026-12-01, "Show refusal notes for silent line, waypoint, and crossover knocks").
- Current task: `T-5203` [P1] (why `T-5158` missed it: `buildSound.ts` plays `"pop"` synchronously in `beforeEdit` before the worker responds; `vias.rs` `put_line_via`/`vias_now` can silently drop a newly placed waypoint after `run_line_turnbacks` while returning `r === 0`; exact-mode Shift+click fallthrough).

## Exact stops force-redirecting clicked platform to opposite track (T-5199 repeat)

- **Status 12-25:** `T-5244` (12-03) and `T-5348` (12-09) landed. No word from her found since.- Prior fix: `T-5199` (2026-12-02, "Never override picked platform in Exact stops and Pick platforms mode", `fb961cfa4`).
- Her words: 12-02 15:24 (on `7bfc30af5`, Tallinn Line 4): clicking south platform at `Bastioni käigud` or `Madara` in exact stops still force-redirects to the north platform (and at `Bastioni käigud` causes double track / double stop at `Kaubamaja`; `Madara` north says `"no track joins it to this line"`).
- Her words: 12-03 09:19 (on `287db12e5`, Tallinn Line 4, applies to non-exact too): "red line 4 is running wy past the left stop bastioni kaigud despite there being a crossover to tthe right of bastioni kaigud that it could use. also if i try to add the southern platform of bastioni kaigud it says no route to this platform despite itliterally running past there." (`artifacts/trainworld/t5348-bastioni-{turnback,no-route}.jpg`).
- Filed: `T-5244` (S1-3 landed, S4 ready to land), `T-5348` (queued #1).

## Track extension ghost lags on big saves

- **Closed.** Her 8800 check 12-08: looks quite good (`T-5278`); branching: "preview is a lot smoother now" (`T-5828`).
- Her words: 12-02 22:36 (playtesting on a big save): "track extension ghost is not instant. definitely a regression from live. it takes a while to catch up. this is just for like normal extension of a double track with a double track, the most common case."
- Claimed fixes: T-5124 (12-01, cached per-station spreads across hover trial/sketch cycles, optimized `spread_clear`, WeakMap-cached `slotLines`).
- Open: T-5278 [P1]. Next brief must first diagnose from the code why normal double-track extension hover/preview is still slow on big saves (e.g. changes landed after T-5124 or un-cached full-network work in `route`/`preview`/`bundle_pick`/`part_route`/`networkMarks`). Closes when Anita says it feels instant on 8800.

## Drawn line routes have gaps / are not continuous

- **Status 12-25:** `T-6364` (12-12), then the new line drawing in 0.5.1, which she calls fine (12-23), and `T-7672` (12-24).
- Her words: 12-03 09:23 (on `287db12e5`, Tallinn red Line 4 near Kopli & Estonia pst): "the drawn route of a line is still not completely closed. theres gaps here. it onyl happens sometimes, likeon the red line." 12-03 09:30 (yellow Line 1 at A. H. Tammsaare tee): "when i set up line 1 to use a differnt route it drew like this. ehre the drawn pathis also not continuous. i've asked for a genrall fix for this like 10 times. really want to have a general fix where we can ensure that the train path ddrawn is continuous." 12-03 12:00 (on `37e5638d`, post `T-5349` Stage 1 `8692684b2`): "still seeing line gaps? is this supposed to be fixed? some line gap cases are fixed but not this one... but yeah still lots of gaps in how trains are ebing drawn... quite confusing" (`t5349-tammsaare-still-gap.png`, `t5349-lillekula-gap.jpg`).
- Evidence: `artifacts/trainworld/t5349-line-gap-kopli.png`, `t5349-line-gap-estonia.jpg`, `t5349-line-gap-tammsaare.png`, `t5349-tammsaare-still-gap.png`, `t5349-lillekula-gap.jpg`.
- Open: `T-5349` [P1]. Stage 1 (`8692684b2`) fixed `networkLines.ts` per-track spans on bundle pieces, but STILL leaves gaps on (a) crossover single pieces (Tammsaare tee diagonal single stays grey) and (b) mid-station gaps (`Lillekula`). Next brief must trace from the sim's actual `run` edge list (including crossover singles & station spans) all the way through emitted map polylines and assert geometric endpoint continuity along the entire drawn run! Closes when Anita confirms on 8800.
- 12-08 15:03 (8800, 909d07446): brown line gaps at its westmost stop and ~4 places (board pads 20261208-150332-99df.png, 20261208-150439-615a.png) after T-5349 closed on "seems good so far": T-5833.
- 12-12 ~18:30 (8800, 2e4a73a90, Niigata save trainsworld-niigata-day-1.save): "the way the line is drawn at the point where the two platform station has its tracks merge into the two-way single track is discontinuous. ive seen this in a bunch of cases, but this is one of them." Triage: notes/playtest-2026-12-12-evening.md (the sim's rows join, the gap is in networkLines.ts). Open: T-6364.
- 12-12 (8800, Niigata day 1, T-6364). The routed rows joined. A shared stroke kept its halves 4 m apart where the rails met. The sim now supplies their spacing at each point and `checks/drawn-joins.mjs` checks the emitted stroke ends in both directions.

## Additional track or crossover placement moves already-placed track

- **Status 12-25:** joins (`T-6551`), branches (`T-6478`) and station curves (`T-6577`) are stored now. No word from her found since.
- Her words: 12-03 12:05 (on `37e5638d`, placing a crossover on a 4-track tapered stretch between two spread stations): "this click should absolutely not mess with already placed track! as i've said many dozen times, additional track placement should *never* move already placed track, visually or otherwise. taht should be something we test for. if we detect it ever happenign with any code path, we should detect that as an error and consider it as an issue that absolutely has to be addressed."
- Evidence: `artifacts/trainworld/t5401-crossover-before.png`, `t5401-crossover-after.png`.
- Open: `T-5401` [P1] (`invariant fix`). Must fix the structural cause (splits/crossovers/branches/extensions preserving exact world rail geometry and drawn offsets of all existing rails) AND add a standing automated invariant test suite across all track/crossover/split/branch edit paths that fails if any existing rail moves. Closes when Anita confirms on 8800.

- Her words: 12-14, branching a single off a single near Nisu on her Tallinn save: "it atually just seeems a bit broken
  in general here. if i branch off this single track the branch does not join up with the line. first screenshot is
  beefore i click to place blueprint, second screenshot is after. the already placed track shifts, and theres no
  continuity." Pictures and save: `artifacts/trainworld/scratch/t6478/fetched/`. Open: T-6478 [P1], designed together
  with T-6476 (the clicked track kept through every step).

- Her words: 12-14 ~16:05, adding tracks at Berlin Central from the platforms view: "it looks lik theyre being added in a way that
  actually overlaps with the existing tracks"; then "these really weird track shifts make the game pretty unplayable." Save and
  pictures: `artifacts/trainworld/scratch/orchestrator/berlin/`.
- Why earlier fixes didn't hold: they covered drawing and branching. Adding a track marks the whole widened piece as just laid, so
  old tracks are bent onto guessed joins, and the station's spread is worked out again. The check that reports moved track skips
  moves made by a station's spread. `notes/berlin-add-platform-2026-12-14.md`. No task yet beyond T-6551 (the joins).
- Her words: 12-14 ~16:40 (0.5.0.2 on 8800, Paulstrasse): "oh also passing tracks looks really bad. i think this a regression?" Add
  passing tracks also moves placed track: with a joint close past the platform, the station's push lands twice on the track beyond,
  which ends about 2 m off the line, and grey links appear. New since 12-13 (T-6414, by reading); the overlap beside the platform is
  T-6422's longer parting. `notes/passing-tracks-shape-2026-12-14.md`. No task yet.

## Track ghost bends and snakes behind the mouse

- **Closed.** Her 8800 check 12-08: good (`T-5443`).
- Her words: 11-24 ("wiggly" ghost, `notes/T-4208.md`). 12-04 10:08 (on `8800` `f8b41875`): "also the 'bendiness' of track ghost is still an issue. like as i move my mouse around the track sorta snakes behind in a weird feeling way."
- Claimed fixes: `T-4208`, `T-4210`, `T-4136`, `T-5128` (`bend()` pivot fix).
- Why they didn't reach her (12-04 trace): `T-4210` only enabled local curve drawing (`ghostLocal.ts::ghostTangent`) for chained `free -> free` starts. Between worker `preview_route` replies (16–250 ms pacing), `drawGhost` (`trackDraw.ts:626-634`) still falls back to `bend()` for every start on existing track/node/station (`st.end.kind !== "free"`), snap targets, quad/tram/busway, or non-4 m spacing. `bend()` warps the previous curve with radial smoothstep (`eased`), pinning the base to the old direction while pulling the tip to the cursor, creating an S-curve that snakes behind the mouse until the next sim reply snaps it.
- Open: `T-5443` [P1] (`invariant fix`). Replace the smoothstep `bend()` fallback with unified local curve computation across all start kinds and track widths/modes. Closes when Anita confirms on 8800.

## Bare track shows between lines sharing a track (Kaubamaja tram loop)

- **Status 12-25:** `T-5464` landed 12-10, and the new line drawing replaced that code in 0.5.1.
- Her words: 12-05 (screenshot, Kaubamaja): red and orange lines on the single tram loop drawn thin, split to either
  side of the bare grey tram track. 12-10 (on `d31e7c44c`): "huh, i feel like we've had like at least 5 tasks to try to
  address this but loading into 8800 im still seeing this track drawing issue where the gray track line shows up when
  it shouldn't. there's only a red and a pink line here. but we draw it with a huge gap between them, and a weird gray
  thing in between." (`artifacts/trainworld/review/her-2026-12-10-tallinn-gap.png`)
- Claimed fixes: T-5398 (12-03, band width = slot), T-2141 (12-04, ribbon pull), T-5464 (12-05, Traffic view only),
  T-5473 (12-05), T-5878 (12-09), T-5854 (12-09). Open: T-5464 [P1, held after core cleanup by her 12-05 answer],
  T-6004 [P2, Bastioni, a different case].
- Why they didn't hold: lineBands gives the loop's two lines the outer slots of the double's 3-line ribbon (the hold
  and fit/snap curve carry it over the loop), leaving line 1's slot empty over the tram track. Every fix changed widths,
  pulls or the sim's rows; none changed which slots exist. T-5464 found it on 12-05 and was held.
  Diagnosis: artifacts/trainworld/review/tallinn-gap-diagnosis-2026-12-10.md.

## Right click on a line's end stop doesn't close it into a loop line

- **Status 12-25:** `T-6073` landed 12-10. No word from her found since.
- Her words: 12-10 (8800 a3f960d93, Line 36, plain double-track loop, 4 two-way stations;
  `artifacts/trainworld/review/her-8800-2026-12-10/loop-stop-order-acbd.png`): "i add all 4 stations on the loop as
  stops ... it's putting the stops as A C B D rather than the much more intuitive A B C D. also if i get them in the
  right order A B C D it doesn't let me right click either of the endpoints to make it a loop line. this is the legacy
  behaior and super commonly desired by people so we should make sure it works."
- Claimed fixes: T-3118 (11-10, right click on any stop of a loop opens it, on an end closes it), T-4223 (11-24, closing
  a loop refused as "can't loop back here"). Open: T-6073.

## Drawing from a track extends a different one than clicked

- **Status 12-25:** `T-6476` and `T-6482` landed 12-15 and 12-16. No word from her found since.
- Her words: 12-14, station Nisu on her Tallinn save: "if i try to extend this eastern single track loose end with a
  double track, it instead extends the west track! this is also definitely a repeat complaint. it should respect the
  track that is actually clicked on. what is the mechanism by which we keep switching / using a different one?"
- Pictures: `artifacts/trainworld/scratch/t6476/fetched/`.
- Earlier fixes, each for one case: T-3190, T-3709, T-4067, T-4691, T-5400, T-6081, T-6115, T-6183, T-6197, T-6417.
- Why they didn't hold: being worked out in notes/T-6476-design.md (12-14). Open: T-6476 [P1]. Closes when she says so
  on 8800.

## Trains drawn off their track at end stations

- **Status 12-25:** `T-6477` landed 12-19. Her 12-23: "i think it looks fine so sure but im not sure if it just happens weird in some rare cases. fine to close".
- Her words: 12-14, on her Tallinn trams (Suurekivi põik): "im seeing trains curving weird at end stations. we've ran into
  this before a couple times, would be great if we could have a general fix.... what is currently implemented in two
  places that could be implemeneted in one that might help fix this? trains really should not be ever drawn off track."
- Earlier fixes, each for one case: T-3053 (11-10, trains stopped halfway into an end platform), T-4075 (11-24, up to 13 m
  off on curves), T-4816 (12-01, loop terminals). T-6201 (open) is the same fault on her Tallinn line 61.
- Why they didn't hold: being worked out in notes/T-6201-design.md (12-14), which looks for one owner of the path a whole
  train occupies. Closes when she says it's gone on 8800.

## Fake crossovers and tracks stepping sideways at a joint

- **Status 12-28:** not reported by her since 12-15. T-8190's count over 59 saves: 2 places in one game (New York, 0.5.2) where the rails jump 3 m
  between or at stations, one of two neighbours holding its tracks apart and the other closing. With T-8179's landing 1.
- Her words: 12-11: every crossover mark should be one she can select and delete (R13). 12-14, Berlin: "i made a 6 track and
  then deleted two of them. it made a diagonal fake crossover that i cant select! this is bad, we tried to get rid of these
  and i thought we completely got rid of these." Then "this blue line ... gets forced along these fake crossovers", and
  "ugh yeah these really weird track shifts make the game pretty unplayable."
- 12-14, her clean case: "adding some tracks next to this station. then deleting some of the additional tracks ... it warns that itll
  break my red, orange, and yellow lines ... which is true, they do break, though it definitely shouldnt".
- Save and pictures: `artifacts/trainworld/scratch/orchestrator/berlin/`.
- Claimed fixes: T-6111 (12-11, same counts), T-6146 (12-11, singles beside wider track), T-6150 (12-11, different counts).
- Why they didn't hold: each changed how a joint's joins are guessed, and kept the guess. A joint nobody had edited stored no
  joins, so a delete or an added track changed the count and the guess moved every track's join. T-6150's fan merged placed
  tracks into each other, its check allowed merges, and no test deleted or added a track. Wrong joins also bend placed rails.
- Open: T-6551 [P1] (joins stored when track is laid, old saves repaired on load; takes in T-6552). Plan:
  notes/T-6551-plan.md. Closes when she says so on 8800.
- 12-15 ~09:45, after T-6551 shipped in 0.5.0.3: "still seeing fake crossovers 😕 definitely want to make sure all of these are
  gone eventually." Picture: a grey diagonal between converging single tracks at a junction badge. Save and diagnostics asked for. Her: beta, fresh 0.5.0.3 game, "i tried merging quad track into single"; not reproduced on 8800, which runs the same code (088e66b5), so it depends on the exact drawing, not the build. No save; ask for one if it shows again.

## Turnback between two singles past a split (Berlin, Friesenstrasse)

- **Closed.** Her 12-19 on 8800: "nice!! friesnstrasse works" (`T-7112`). The cause under it, crossovers decided in several places, is T-7751.
- Her words: 12-19 morning, playing 0.5.0.4 on 8800: "the berlin crossover still doesn't work... i gave you this exact
  case, right? it still doesn't use my manually placed crossover. between the two singles. it also doesn't place a
  crossover automatically if i delete it. how did we not test the case i gave?" Hover: "No room for a turnback
  crossover at Friesenstrasse". Pictures: `artifacts/trainworld/scratch/orchestrator/berlin-1219/`
  (`manual-crossover.png`, `no-room-friesenstrasse.png`).
- Claimed fixes: T-6889 (12-17, "her Friesenstrasse test and the full suite pass").
- Why it didn't hold: not yet known; T-7112's diagnosis reads it from the code and her save first.

## Connected track judged as not joined (T-7118)

- **Status 12-25:** `T-7118` landed 12-19. What players still report is track joined by position with directions that disagree: T-7736 and T-7767.
- Reports: 12-15 to 12-19 feedback box and Discord, about 12 reports, 8+ players, 0.5.0.3: a line says no route, or a loop won't close, on track that looks joined. Sweep: artifacts/trainworld/scratch/fb1219/sweep.md.
- Claimed fixes: T-4223, T-6073, T-6544 (loop closing); T-6515 only shows where a route breaks. Open: T-7118 [P1].

## New track off a bundle by a station comes out wavy

- Her words: 12-23 22:27 (Helsinki save): "track can still sometimes be weirdly curved !! in cases where we're drawing from a bundle where a station spreads out track. this is cleraly not the most direct / smoothest route
  between these two endpoints. ... how can we come up with a general fix? how have all our previous fixes not been general enough?" Then: "can we drop the correction and do this the right way? and make certain we dont just patch
  more  corrections?"
- Fix: T-7617 (12-24): new track is one smooth curve between the rails it joins, and the corrections are gone. On 8800, not live. Left: T-7619 (changing a station can leave a bend), set aside by her 12-24.

## Trains take a long detour

- Her words: 12-23 12:55: "what do we think about very long detours? at a high level, what are the failures of our models and what might a general catch all solution look like?" 12-24 19:48: "people do often have routes that go on
  long detours and we should try to improve their experience somehow. ... do we understand why some of these people are getting detours, why they expect non detour, and why our system fails to give them the direct eoute?"
- Causes so far: a missing crossover (T-7751), tracks joined with directions that disagree (T-7736, T-7767), a stand-in platform the line never passes (T-7764). T-7681 makes the line say where the detour is.
- 12-26, her question which causes are left: a ramp that slid when track was cut (T-7950), an offer that can't be built (T-7951), new track that no line looks at (T-7960), a turnback needed away from a stop (T-7961), room counted too strictly (T-7962). List and untraced lines: `T-7960.md`.

## One-way warning where no tracks meet

- Her words: 12-25: "we've arleady fixed many cases of false "unusable diverging one way track" alerts. somehow they iddn't cover this case. ... we should come up with a simple general solution." Case: one track deleted from each of
  two double pieces, on opposite sides, so the two singles left end 4 m apart.
- Claimed fixes: T-6085 (12-10, a loose end), T-6141 (12-11, 137 badges on her Tallinn save), T-6251 (12-11, wrong-way turnbacks).
- Why they didn't hold: each excused one shape, and the test still counted any single one-way track at a joint without asking whether it is joined to anything. Open: T-7829. Closes when she says so on 8800.
