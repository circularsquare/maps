# Who gets the trains when track is full: today's rule, the old one, and options (2026-12-30)

Anita, 12-30: "we swithed train assignments a while ago to first come first serve. people complain and wanna go back. im wondering
if we could consider this / compare pros and cons."

Read only: docs, notes, changelogs, code, player text on disk. Nothing was built, run or fetched.

## The brief's reading was off

The brief took this as sharing out train cars when there aren't enough. That never happens: an edit that needs more cars buys them or is
refused for money, and a game that opens short buys them (track-and-service.md, "Trains"; T-8016). The only switch to "first come,
first served" for lines is about **full track**: more trains an hour are asked for than the track, junction or line end can take
(T-7517). Its changelog line uses her word: "lines cannot be assigned more trains if their track is full at any point"
(changelog/v0.5.1.json, c1026). Everything below is about that. A read inference, not confirmed with her.

## History

| When | What | Source |
|---|---|---|
| 10-16 | Trains an hour capped by the track. Lines on a full place are all scaled down in proportion to what they ask | T-517, ARCHIVE-to-2026-10-19.md:248 |
| 12-13 | "i dont think its good to silently lower other lines' train counts, thats very confusing" | DECISIONS.md, T-6430 |
| 12-19 | Lines set by headway and by train count should "behave consistently and both run a little less often" | asks-log, a-2026-12-19-71; T-7203 |
| 12-22 | "can we make it first come first serve? i feel like thats less confusing" | T-7517-plan.md, Context |
| 12-22 | "yes new line on full track can get no trains. if u click up it says the track is full already, right?" | asks-log, a-2026-12-22-41 |
| 12-23 | First come, first served lands (8d74f8ea4), live the same day in **0.5.1** | changelog/v0.5.1.json, published 12-23 20:28 UTC |
| 12-24 | Two players: schedules stay low or at 0. She says yes to trains coming back by themselves, unsure: "i do feel like doing this would be confusing" | diag-players-2026-12-24.md; asks-log, a-2026-12-24-72 |
| 12-25 | That is built (T-7739) and taken out the same day (T-7852), never released: "lets take out trains come back by themselvves". Also "maybe it was just not worth doing this whole first come first serve thing. idk." | DECISIONS.md:245; T-7852-plan.md |
| 12-26 | 0.5.2: a stop taken off, or off and on again, no longer costs a line its trains | changelog/v0.5.2.json |

Why it was changed: the headway box could say 4 min while the line ran every 8, and pressing + on one line moved others. One number
that is always true needed a rule under which nobody else's edit moves your line.

## The two rules on one example

A line end takes 15 trains an hour. A is set to every 6 min (10 an hour), B to every 12 (5 an hour). It is exactly full. Worked out by
hand from the rules; small waiting effects left out.

| Step | Old rule: asked, runs | Today: box = runs |
|---|---|---|
| Start | A 10, B 5 | A 10, B 5 |
| New line C asks for every 6 min (10) | 25 asked, 15 fit, all get 60%: A 6 (every 10 min), B 3 (every 20), C 6 (every 10). Boxes still say 6, 12, 6 | A 10, B 5, C none, in red; hover "... is full" |
| A is deleted | B 5 and C 10 at once | B 5. C stays at none until the player sets it |
| Instead of C: a track edit halves the room (7.5), then it is mended | A 5, B 2.5, then back to 10 and 5 | A 5, B 2.5, boxes rewritten to 12 and 24 min. After mending they **stay** there unless undone or set by hand |

Today's rule in full (track-and-service.md, "Full track is first come, first served"):
- A line keeps what it ran just before the edit. "First" is what ran, not the line's age or place in a list, so there is no order to show or change.
- New lines and raises get the room left. Lines started in one edit share it by the same percent.
- When room shrinks, every line there loses the same percent. Exact daily timetables are never cut.
- The box is overwritten with what runs, so **what the player asked for is forgotten**.

## What players say (on disk, 12-23 15:28 to 12-28 09:46)

Searched: 1,762 Discord messages and 153 in-game reports written since 0.5.1 went live, by keywords in English and some in Japanese,
Chinese and Korean, plus most bug and suggestion posts read by eye. Nothing after 12-28 09:46 is on disk.

- **2 players complain, both 12-24, both about the same thing**: after mending what stopped a line, its old service doesn't come back and has to
  be set again by hand (Discord 1585778745485037669 and 1585793463906074637). The cause was traced to this rule (diag-players-2026-12-24.md, part 1).
- 0 ask for the old rule. 0 praise today's. 0 mention a new line getting nothing, one line starving another, or having to reorder lines.
- Near, not counted: 1 trams stuck until service on the other lines was cut (1586040355353264360); 1 merges feel low (1586282331843330140);
  1 wants trains an hour as a track color, to see where it is full (1586318992404910151).
- Bigger and beside it: about 12 players say line ends allow only 15 trains an hour or use one platform (player-sweep-2026-12-28.md, T-7911). That makes
  track fill early, so it feeds this complaint.
- Anita says "people complain", so she has probably seen more, live or after 12-28. This count can't rule that out.

How common it could be: when 38 saved networks (one per network) were opened on 12-25, 13 had lines that could be hit through a full place where another line waited,
172 of 4,446 lines (T-7852.md).

## Is it the rule or something beside it?

Mostly beside it. The hurt is the forgetting, and that nothing says so:
- After a cut the box shows the new number as if the player had chosen it. No mark, no old number.
- A line with no trains has no alert, only a faded bullet (ui-inspectors.md, Alerts). The red "none" and the hover are in its own panel only.
- There is no list of lines that full track cut.
- Undo does bring everything back, but only if the player notices in time.
- Sandbox and normal games follow the same rule. Cars play no part.

## Options

Minutes are guesses for an Astra builder, coding only; add about the same again for plan, review and landing. Yardsticks: T-7739 (trains come back) took
Astra 19 min for 34 files, after a 23 min design round. T-7517 took an Opus builder about 6 hours. T-7852 (taking T-7739 out) 66 min.

| Option | Short of room, the player sees | Old saves and running games | Speed of an edit | Simple? | Size |
|---|---|---|---|---|---|
| 1. Today's rule | New line gets none; others untouched; cuts are permanent | Nothing changes | As now | Yes, but forgets | 0 |
| 2. Old rule back | Every line there runs less; box and real number differ, so a second number is needed | Set numbers were overwritten in 0.5.1, so lines open as they run now. Older saves not opened since still hold theirs | More lines change per edit, so more trips to work out. Not measured | One sentence, but other lines move with every edit, up as well as down | 15-25 files, 90-150 min |
| 3. Today's plus an order the player sets | A line marked "goes first" takes room from the others | New saved field, everyone equal at first | Like 2 when an order changes | More to manage; a raise lowers others, which she called confusing (12-13) | 20-25 files, 90-120 min |
| 4. Mix: every line keeps a minimum | New line gets, say, one train an hour, taken from the others | Lines at none would gain trains on opening, or a special case | Slightly more | Two rules at once, and the minimum is a made-up number | 8-12 files, 60-90 min |
| 5. A setting | Depends on it | Needs a value per game, also for shared ones | Both to be kept fast | Two answers to every question; two models side by side, which CLAUDE.md rules out | as 2, and both tested for good |
| 6. **Today's, and it remembers** | As today, plus under a cut line "Was 6 min" and a button that sets it back as far as there is room | Remembers from the update on; numbers lost before stay lost | As now; the button is an ordinary schedule edit | Yes: nothing moves unless you click | 15-20 files, 45-75 min |

Is it worked out again on every edit? Yes, in 2 and today alike, but only for the lines the edit changed and those sharing track with them
(`settle_scope`). First come, first served cost up to 3% more work in some steps (T-7517.md).

**Going back is not a free undo.** Under the old rule trains come back by themselves when room frees up, because every line keeps asking
for its set number. That is what she took out on 12-25. The old rule also brings back a box that says 4 while the line runs every 8.

## Pick: 6

It fixes the one complaint that is written down, keeps "an edit never touches another line", and moves nothing by itself. Most of the saved field existed in
T-7739 (25a8e83e4); leave out its automatic return (`raise_waiting`), which was where the trouble came from. The reader for that save block
(`LWT1`) is still in the code, read-only.

- Keep the number the player last set wherever the track gives less, a new line at none included. Setting the box again replaces it.
- One place lists all lines running less than set, with the full place named and a button for each. Without it a line at none stays easy to miss.
- Possible second step, only if players ask: on a new line with no room, a button "Share the room", which takes the same percent from every line there, once, with undo.
  That gives the old rule's best part on request.

What would change my mind: if the complaints she has seen are mostly "my new line gets no trains", the share button comes first. If players say
they expect all lines to slow down and speed up together, go back (option 2), and accept trains moving by themselves.

## Not known

- What was written after 12-28 09:46, and what she has read herself.
- How much riders and profit would move under option 2. Only a run on saves with full track would tell.
- Texts above ("Was 6 min", "Share the room") are drafts, not reviewed.
