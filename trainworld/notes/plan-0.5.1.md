# The next update: 0.5.1, the beta merged into the main game

**12-23 09:15, Anita decides (this replaces the dates and scope below):** "i'd like to just ship 0.5.1 around tomorrow. it's been too long i think. and we can get more testers. i think there are no game breaking bugs anymore. ideally we get most of the other stopped lines fixed today but it's not a must." On the drawing: "i like new line drawing i think its fine as is basically. would like to have the bundles open over half the zoom range."
- **Goes in:** the new line drawing for players (T-7362 flips the switch, the old code stays until after the release), with T-7545. 0.4 save fixes as they land: T-7493, T-7508, T-7526, what T-7506 finds. Everything else that is on master by the cut.
- **An open row in old-saves-0.5.md no longer blocks** (her "it's not a must"); each stays listed.
- **Today:** code lands until about 20:00, then the cut. **Tonight:** full suite, held saves on all 40, the 157-save survey, release review, paired speed run against 0.4.7.4 (`--workers 2`, both) and 0.5.0.6, the 75-minute session. **Morning:** text OK, playtest list, her yes, publish by day. No publish overnight.
- **Speed on the laptop (09:20, notes/laptop-timing-2026-12-23.md):** New York converting from 0.4: track shown 10.7 s against 7.6, lines 18.9 against 7.6, settled memory 1,893 MB against 1,442. The trip times aren't a fair comparison. A second round with an already converted save runs today; Anita is told both before her yes. **Superseded 09:40: not like with like. The numbers for her yes come from `perf_bench.mjs compare` (T-7306), or she is told there are none.**
- **Text (her 12-23 13:45):** the lines for older changelogs and the boat/tram string are OK; T-7564 adds the two lines. She reads the 0.5.1 changelog on the board. Translations at the cut. The beta mark is already off the 0.5.0.x series (T-7548).
- **Freeze:** 20261223-142834 (nine mended networks). market-corridors.bin of 13:13 fits it.
- **At the upload:** read deploy.py's "verifying the data" output for FAIL before any push (T-7567: it doesn't stop by itself).
- **Her yes is still needed** for the publish, the website push and the server deploy (T-7293, T-7296), each asked when it is ready.

Her calls 12-21: the new line drawing goes in; not tomorrow but in a few days, so more complaints and data come in from the beta first, "since the merge is such a risky thing to do, with respect to annoying players."

**12-22 17:15:** she asked whether 0.5.1 is basically the track drawing and "might want to aim for a slightly earlier merge but not totally sure". My answer: merge without the new drawing, which goes in the update after; still a few days of beta complaints first. Needed for the merge: T-7482 (beta saves join the main list, starts when T-5906 lands), the paired speed session against v0.4.7.4 (T-6260, T-6596, T-6804, T-6805, T-6807), T-7397's 75-minute test and a few days of reports, T-7363's old-save survey rerun. These go before drawing work when they compete. She gets the speed numbers when they exist; her call on the date is open. The redraw rows below no longer decide 0.5.1.

| What | Task | Where |
|---|---|---|
| Lines thin gradually, and only near a real overlap | T-7347 | set aside 12-21: the first load got 5 times slower; the full redraw replaces it |
| The full redraw of lines, in Rust | T-7368 to T-7376, then T-7302 | started 12-21 on her yes; about 13 h of agent time in a row. 0.5.1 does not wait for it: decide at T-7370, once its timing is known |
| 0.4 saves where single track splits into double convert whole | T-7350 | probing her two saves, then a plan |
| Stop list edits keep the line broken instead of refusing | T-7198 | on master |
| No rider pays more than the fare limit | T-6532 | on master |
| Automatic crossovers keep clear of blueprint nodes | T-7226 | on master |
| Reach tool follows trains, turning back included | T-7255 | on master |
| Community saves show their game version | T-7250 | on master; the server half waits for a deploy |
| Saves made mid-calculation load at full speed | T-7252 | on master |
| Lines keep their width at swaps; no gap on Warsaw Line 1 | T-7254, T-7295 | on master |
| Across edits leave no parted rails | T-7292 | on master |
| Opening a save solves its city once | T-7305 | on master |
| A blueprint station never stops a running line | T-7319 | on master |
| Automatic train shifts stop at midnight | T-7243 | on master |
| Lines set by train count overtake in both directions | T-7192 | on master |
| Copy line and Construct wait only at the click | T-7238 | on master |
| Complexes follow platforms as drawn | T-7290 | on master |
| Converting a 0.4 save never loses the original | T-7333 | on master |
| Clicking a save always opens it or says why | T-7332, T-7349 | on master |
| Old models deleted | T-7286, T-7288, T-7294, T-7219 | on master. T-7287 stays open for old saves' last node stations |
| Monorail groundwork, not visible to players | T-4483 to T-4485, T-7299 | on master except T-7299, which waits for T-7329 |

**Beta exit conditions** (docs/orchestrator/track.md): real world networks run every line (T-6330, met 12-14); track tools work by tap (met 12-12);
no line newly not running on the held community saves (check on the final build); first map, loads and edits within 20% of 0.4.7 on the three test saves
(T-6260, T-6596: not met when last measured, re-measure with both builds side by side; T-7306).

Edit speed on 12-21 (T-7330, closed): the drawing preview is as fast as 0.5.0.5. The first click of a quick run of stations read 53-68 ms in both builds and 177 once on master (35-51 on 12-17 to 12-19): in the release comparison, run New York's `edit_bench` for both builds in turns and read that row. The build measured, da5ec32b1, is older than T-7288 and T-7238.

No new modes (monorail, maglev, cable cars) before or in 0.5.1: it "has more than enough changes for players to grapple with" (her 12-21).

Before publishing: `docs/orchestrator/publish.md` "Release prep". The server deploy (T-7293, T-7296) waits on her word. While we wait: read each new beta complaint daily.
After it: the blueprint speed chain (T-7227, T-7231, T-7237).
