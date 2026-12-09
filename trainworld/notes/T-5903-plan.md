# T-5903 plan: riders pile up at stations after an overnight closure

Written against master f44f064a3. Paths are under `trainworld/`. I only read code; nothing was run, and the numbers below are worked by hand. This session has no file-writing tool, so the orchestrator should save this as `notes/T-5903-plan.md`.

## Cause (found by reading the code)

The game's numbers are right. The fault is in how the crowd is drawn.

- **How the crowd is drawn.** `grownAt` (app/src/game/boarding.ts:156-159) works out a platform's crowd as: what the last train left, plus `steady × (t − t0)`, plus transfer pulses.
  - `steady` is one arrival rate for the whole hour, taken at the hour's middle (sim/src/track/boarding/hour.rs:229-232).
  - `t0` is the last train before the hour (hour.rs:198-215, event `first − 1`).
- **After a night with no trains, `t0` is hours back.** The hour's rate then gets multiplied over the whole closure.
- **That rate is at its highest exactly then.** Two things push it up:
  - The night's arrival shape is busiest at its two ends (`Shape::Valley`, boarding.rs:64; night factor 1.5, params.rs:798).
  - The T-842b mask scales up the riders who arrive near the first train, so the night's total is kept (`eff`, boarding.rs:176-179).
- **In the 06-07 hour it is worse.** At a stop whose first train comes after 06:00, the rate is the morning peak's, so the crowd reaches the 5,000 cap. That fits the report: thousands waiting at 6 am.
- **The account itself counts correctly.** It uses the exact arrival count (`arr.cum`) and boards those riders on the first train. After a long gap it holds the platform to one train's room (`hold`, boarding.rs:1921-1925).
- **Worked example** (the test fixture below: 100 riders an hour at night, no night trains):
  - the drawn crowd at 05:56 is about 6 h × 271/h, about 1,600;
  - the account's crowd is about 600, the night's riders.
  - On a busy line the night is large: it carries 8% of trips to work and 6% of trips home (sim/src/demand/api.rs:34-36).
- **Three more copies of the same sum** inherit the error: the drawn train's boarding (boarding.ts:310), the station faces (map/stationLife.ts:84), and the timing of fares within the hour (workers/clockMoney.ts:664-675, which also hard-codes the row length as `S = 12`).

## Simplest model and invariant

- **Invariant:** a drawn platform crowd only ever holds riders the account has arriving.
  - The hour's steady rate grows the crowd only inside its own hour.
  - When the last train left before the hour, the crowd starts at the account's own count when the hour starts: what that train left, plus `arr.cum(hour start) − arr.cum(that train)`.
- **How it is stored:** one number per platform row, worked out once by the account's owner (`Boarding::line_platforms`). One app function (`grownAt`) reads it, and one helper (`boardedBy`) replaces the three copies of "riders a train took".
- **Why nothing simpler works:**
  - **Clamping the growth to the hour with no starting count** draws an empty platform at each hour start. The first train then fills from nobody, the problem T-1793 fixed, and the crowd jumps at every hour boundary.
  - **Moving the first event to the hour start**, as T-680's opening splice does, breaks what that event means. Its `left` is read as "the last train left riders behind" (`crowdAt.leftBehind`, read in complexLive.ts:98-109), and `trainStands` reads its stand.
  - **Changing the account** so closure riders come only shortly before the first train does not shrink the crowd at that train, because they all board it. It is an arrival rule, not the fault that was reported.
- **On the edge:** a per-window model would be simpler overall.
  - It is T-1793's "left as is": the account sends its own arrivals for each stretch between two trains, and the drawing lands on them.
  - That would remove `steady` and `fit_pulses` altogether.
  - But it changes the events layout for every reader (boarding.ts, stationLife.ts, clockMoney.ts, hour.rs, `fit_pulses`, the tests).
  - Windows longer than an hour would also need pulses to agree between two hours' arrays.
  - It is worth its own task only if T-1793's under-drawn windows ever show.

## Steps

0. **Confirm the cause first.** Write the new test (see "Done command") with its crowd helper using today's formula (`left + steady × (t − t0)`). It must fail at about 1,600 against 600. If it misses by less than 1.5x, stop and report: the cause would then be the account's own arrivals during the gap.
1. **sim/src/track/boarding/hour.rs, `line_platforms`:** just before `queues.extend_from_slice` (:238), add:
   ```rust
   let t_first = events[start * 2] as f64;
   let at_start = if t_first < 0.0 { events[start * 2 + 1] as f64 + (arr.cum(epoch) - arr.cum(epoch + t_first)).max(0.0) } else { 0.0 };
   ```
   Push `at_start as f32` as the 13th value of the row.
   - Pulses stay as they are. The ones at or before 0 are inside `at_start`, and the app no longer counts them.
   - `epoch` here is already the line's local time (:174).
2. **sim/src/track/boarding.rs, `hour_whole`** (:1099-1112): the same lines, identical arithmetic. The kept and whole versions must match to the bit (wasm/trip_memo.rs:215).
   - `QUEUE_STRIDE` goes to 13 (:1612).
   - The array doc (:977-984) says "then the riders waiting when the hour starts", and "between two events" becomes "inside the hour".
3. **app/src/game/boarding.ts:**
   - `QUEUE_STRIDE = 13` (:17), and the `BoardHour.queues` doc (:71-73).
   - `grownAt`: `from = max(0, t0)`; `base = t0 < 0 ? queues[b + 12] : left`; return `min(WAITING_CAP, base + max(0, t − from) × steady + pulsesBetween(from, t))`.
   - New exported `boardedBy(h, q, e)`: 0 when `e <= first`, otherwise `max(0, grownAt(h, q, e − 1, events[e*2]) − events[e*2+1])`.
   - `trainStands` :310 calls `boardedBy`.
4. **app/src/map/stationLife.ts, `boardedAt`** :84: `boarded = e < end ? boardedBy(b, q, e) : 0`. The `waiting` value stays, for the `waited` figure.
5. **app/src/workers/clockMoney.ts, `shapeHour`:** read the array through `readBoardHour`, loop events `first + 1 ..`, and weigh each by `boardedBy`. `S = 12` and the inline sum go.
6. **Docs:**
   - docs/track-and-service.md 6.6, :2788-2791: "So nobody arrives hours before…" becomes "So the only riders who come hours before a peak-only line's next train, or overnight before the first, are those who would wait that long".
   - Same section, :2855-2859: the hour also sends the crowd when it starts, and the steady rate counts only inside the hour.
   - Same section, :2883-2884: the fares' timing reads the same boarded count as the map.
   - docs/ui-map.md :814-815: "grows between trains at the hour's steady arrival rate, from the account's own crowd when the hour starts [T-5903]".
7. **Changelog:** one fix item, area schematic, for example: "Platforms no longer show thousands waiting before the first train after a night with no trains".

## Readers, from a search

The account owns how many riders came (`Arrivals::cum`). `Boarding::line_platforms` sends it, and `hour_whole` is its checked copy. `game/boarding.ts` (`grownAt`, `boardedBy`) is the only place the app turns it into a crowd or a count boarded.

- **The row length (`QUEUE_STRIDE`):**
  - sim: boarding.rs:1612, :1134; hour.rs:354-358, :368; boarding/tests.rs:154, :824, :960, :967, :975, :1035, :1066-1068, :1094-1096; wasm/ferry_tests.rs:4, :249. All of these use the constant.
  - bin/boarding_bench.rs:155: the `TW_DUMP` text dump gains a number per row. It is only used for by-hand diffs.
  - app: boarding.ts:103, :121, :143, :158, :170, :244, :264, :288-289, :300; complexLive.ts:88; networkTips.ts:127; platformCrowds.ts:156; stationLife.ts:63, :76, :104; transferBubbles.ts:161, :185.
  - **clockMoney.ts:657-658** is the one hand copy (`S = 12`), and it goes.
  - clockDemand.ts:296-300 reads the hour, runs the `?patch=check` comparison, then calls `shapeHour`.
- **The drawn crowd (`grownAt`):** waitingAt :165-174, crowdAt :178-183, platformsAt :241-256, trainStands :310. Further out: complexLive.ts:98; networkTips.ts:129; platformCrowds.ts:58; stationLife.ts:83; CrowdingPanel.tsx:445; StationInspector.tsx:562; rendererTrains.ts:304.
- **The count boarded, now `boardedBy`:** boarding.ts:310, stationLife.ts:84, clockMoney.ts:664-675.
- **The Rust test's copy of `crowdAt`:** boarding/tests.rs:1100-1103. Its first event is the T-680 opening at 1200 s, which is 0 or later, so it is unchanged.

## Deletes

- clockMoney.ts `shapeHour`: `S = 12`, the hand-computed offsets (:657-658), the pulse walk and the inline growth sum (:664-675).
- boarding.ts:310 and stationLife.ts:84: their inline boarded sums.
- No flags, probes or scripts are added.

## What the player will see

Before the first train after a night with no trains, or after a peak-only line's last peak train, a platform shows the riders the account has waiting for that train. Today it shows a crowd grown at the hour's rate for the whole closure, which reaches the 5,000 cap at busy stops in the 6 am hour. A busy station can still show a few hundred just before the first train: the night's riders who wait for it. The same number shows in the station panel, the station complex panel and the map hover. Fares, trips, loads and money totals don't change. Only the timing of fares within that hour follows the corrected count. There is no new control or text. The change doesn't alter a rule a player reasons about, so it needs no ack.

## Edit time

Edit time is fine.

- **Per platform:** two `Arrivals::cum` calls when a line's hour is built. That build is kept per line and hour by T-4456's keys, which already cover the account and the events.
- **No new scans:** nothing scans the whole world inside a loop over stops, pairs or lines, and no cache is skipped.
- **No per-edit work:** nothing is added per edit or preview.
- **Fare timing:** `shapeHour`, once a game hour, now does a binary search per event in place of its linear pulse walk.
- **Size:** the hour array gains one number per platform, about 10 KB on the real NYC save.

## Derived state

None. The hour-start crowd is worked out from the account with the rest of the hour's array, every time the array is built.

## Production files and overlap

- **Files:**
  - sim/src/track/boarding/hour.rs
  - sim/src/track/boarding.rs
  - sim/src/track/boarding/tests.rs
  - app/src/game/boarding.ts
  - app/src/map/stationLife.ts
  - app/src/workers/clockMoney.ts
  - docs/track-and-service.md
  - docs/ui-map.md
  - notes/T-5903.md
- **Read only:** span.rs, `simulate_carry`.
- **Overlap with open trees:**
  - **t5950** changes boarding.rs:46 (a comment) and lines in both docs. These are text conflicts only.
  - **t5932**, a world-data tree, has these boarding files deleted from its index and back as untracked. That looks like an index quirk, not edits; make sure its landing doesn't carry the deletions.
  - **t5815 and t5900** touch track-and-service.md in other sections.

## Done command, tests, fixture

- **New test** `a_night_with_no_trains_draws_the_crowd_the_first_train_finds` in boarding/tests.rs.
  - Copy it from `a_new_lines_platforms_fill_from_when_its_trains_start` (:1080-1117).
  - Use `setup`'s A-B-C network (:100-112), with `headway_line(&mut w, &[a, b, c], [6.0, 3.0, 0.0])`, so there are no trains 00:00-06:00.
  - Riders: `riders(l, [500.0, 200.0, 500.0, 200.0, 100.0])`, then `b.hour(...)` at 05:00 on day 2. If the first train at A leaves after 06:00, use the 06:00 hour.
  - At A, run 0: `found = b.trip_account(l, 0, epoch + t)[0] + left` for the first in-hour event.
  - Assert the drawn `q[12] + q[4] × t` is within 10% of `found`, and that `q[12] > 0`.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `npm run check --prefix trainworld/app`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `play.mjs` game run: a new game in one city, a subway line with high and medium trains and night left at none, day 2 at 05:40 and 06:10 after trips are final. Record the station panel's waiting count at its busiest stop, and take one zoom-15 screenshot at 05:50.
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** the "App logic" row plus the Rust tests a sim/ change needs. No benchmarks and no NYC figure diff, since trips are unchanged.

## Estimate and builder

- **Estimate:** 45-60 min, from similar finished work:
  - T-4052, Opus, 44.8 min, 5 files: platform caps in the same account.
  - T-1793, Sonnet, 36.6 min, 4 files: the drawn crowd's pulse fit.
- **Builder: Claude Opus.** This is boarding and drawing, not track work. Neon builds track rework and tooling (docs/orchestrator.md:14-15). Neon reviews at "Code written", as sim work requires. Sonnet would also do with this plan settled.

## Left as is

- **Riders who wait for the first train stand on the platform from when they come** (the T-842b mask). So the crowd builds through the closure, and the line's "longest wait" for that hour (`wait_h`) counts the whole closure. When they come is an arrival rule; it gets its own task only if Anita finds it odd.
- **Riders beyond one train's room after a long gap are turned away only as the train leaves** (boarding.rs:1924). For a moment the crowd can exceed what the train takes, as on any overfull platform.
- **The station faces' "average waited"** (stationLife.ts:87-90) assumes riders came evenly since the last train, so after a gap it shows hours.

VERDICT: simplest
edit time ok
derived state: none
visible: before the first train after a closure, platforms show the account's own crowd (at most a few hundred at a busy stop), not thousands up to the 5,000 cap
gaps: three, with owners: the arrival rule that keeps the first train's riders on the platform through the closure (a separate task, only if Anita finds it odd); the turn-away that applies only as the train leaves; the per-window drawing model, which is on the edge and its own task if T-1793's under-drawn windows show
