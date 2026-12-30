# T-8401: a join no train can use is marked at stations too (track lead, 2026-12-30)

From the review of T-8329 (`T-8329-review.md`, fault 1). Read from code, nothing run. **The rule text needs Anita's yes, after step 1's count.** Not before T-8329 lands.

## What a player sees now

A double runs into a station and one single leaves on the other side, so one track of the double ends loose at the station. The player draws a second single from that loose track and forgets to turn its direction. The track
is joined, no train can go from one to the other, and nothing says so. Away from a station the same join gets the red mark.

## The rule

- **R58 today:** "Away from stations, a red warning shows where a track joins others but no train can go between them; track ends that aren't joined show none."
- **R58 new:** "A red warning shows where a track joins others but no train can go between them, at a station only where no train can turn onto it either; track ends that aren't joined show none."
- **For a player:** the same red mark, with the same hover, can show at a station. Nothing is refused and no track or line changes.

Stations were left out because a line may end there: a train arrives, turns and leaves, and no train goes across. So "can turn" has to count at a station.

## Step 1, before the rest: count

On the held saves and Anita's newest one, every station that would get a mark, with the line numbers on the marked track. Code for the count goes again.
- **A track a running line uses must never be marked.** One case, and the test for "used" is wrong: mend that first.
- More than about 20 marks over all saves together: send me the list before going on. On 12-11 her Tallinn save had 140 marks and 137 were false (T-6141).

## Change

1. `compile.rs` `node_unusable`: the station exception goes. `end_moves`, the one test for "used", also counts a turn at the station (`turns_from`, each way). Stub turns are in it already. `one_sided` stays, so a line's last
   station with nothing beyond gets no mark.
2. `networkMarks.ts`: the condition on `platform` goes. At a station the mark stands on the marked track at the platform's end, on the side of that track, not on the station's dots.
3. Docs: R58's row, `ui-map.md` "One-way track no train can use". Changelog, area track, one item.

## Tests

- The scene above, both directions of the second single: marked, then turned round and not marked. A row in `t7227_branch_construct_keeps_auto_joins`, which builds nearly this.
- A Terminal with trains turning, a through station on double track, and a station where one line ends on one-way track and turns: no mark. Rows in `t6141_crossovers_show_no_unusable_badge`.
- One picture of the mark at a station, for Anita.

Small, P3. Rare, and the direction arrows already show it to someone who looks.
