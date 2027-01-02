# T-8732: the crash counts say why the track model stopped

**Call made mid-build, 01-02 00:49 (orchestrator, answering whystop's question 1):** A, good that you asked. T-8743 lands tonight at about 3:00. Build everything now with failureLine in modelLine, and keep that call in one place so it is one line to change. Report 'Code written' as usual. Once T-8743 is on master I resume you to rebase, put thrownLine there as the plan says, and run the checks again; the Opus review comes after that. Question: "T-8732-plan.md says Order: round179, then T-8743, then this, and calls T-8743s thrownLine in crashCount.ts. On master right now, T-8743 has not landed so thrownLine does not exist in crashCount.ts. Options: (A) Build T-8732 using failureLine directly in modelLine (no JS stack frames on OOM, avoids conflicting with relmaps); (B) Add thrownLine to crashCount.ts here per T-8743-plan.md so modelLine uses it as planned; (C) Stop with Fate: left until T-8743 lands. I would pick (A) to land T-8732 cleanly without duplicating T-8743s code in crashCount.ts, unless T-8743 is landing imminently (then C)."

**Call made mid-build, 01-02 04:05 (orchestrator, to whystop):** T-8743 is on master now (faff9a943), which your change waited for. Rebase your tree (node trainworld/checks/agent-tree.mjs rebase whystop; you keep both sides where they clash), then the one line left: thrownLine in modelLine, as your report and notes/T-8732-plan.md say. Then the checks of your brief, and report. An Opus review follows.

**Call made mid-build, 01-02 04:19 (orchestrator, to whystop):** Opus clears all of it but one thing, and the plan change is approved (artifacts/trainworld/review/whystop-T-8732-final-20270102041732397579-opus.md): a stack goes only with its own error. In modelLine, attach it while text is still the cause; when text is the rebuild's reason, the error has an empty stack. Add the case it names (a Rust first panic, a script frame, a rebuild reason without Rust text: no 'in ...' part), seen to fail first, and correct the sentence in notes/T-8732-plan.md. Then typecheck, the three tests, gates, report. No t988 again.

Planned 2027-01-01 from reading only, on `.tw-trees/round179` (clockClient.ts as it lands tonight) and `.tw-trees/relmaps` (T-8743 as built so far). No game run.
Its check ([T-8732-check.md](T-8732-check.md)) passed with two fixes, both worked in.
**[tried]** = today's strip rules plus the one added here, run over made-up errors in Node. **[R]** read.

**Order: round179 (T-8720), then T-8743, then this.** It uses T-8743's `thrownLine` and changes none of its lines. T-8733 also adds to `crashCount.ts`, in its own effect: either order.

## Model

**Invariant: `modelStopped` holds why the track model stopped, in the worker's own words, and is empty while it runs. The count's line is made from it in one place.**

Today it is true or false, so the count can only say "track model stopped". The reason already reaches the page: `stopModel` (`clockPanic.ts`) writes it, and `clockClient.ts` puts it in the diagnostics file and then drops it.

- Nothing simpler: a second signal for the reason would have to be kept in step with the first.
- Turned down: a new field on the worker's message. The text already has all of it, and `protocolState.ts` is being changed in two other trees.

Track rules: none added or removed. Goals: none nearer or further.

## The lines

| What happened | Line sent |
|---|---|
| More than 3 panics in a minute, or more than 8 | `track model stopped (too many panics), edit copyTo: panicked at copy.rs: index out of bounds: the len is N but the index` |
| Out of memory, at the failure or during a repair | `track model stopped (out of memory), question reach: Error: out of memory: N bytes could not be allocated, N MB held` |
| The rebuild itself failed | `track model stopped (rebuild failed), the hour's trips: panicked at store.rs: called <text> on a <text> value` |
| Stopped while a game was opening, found at the first edit | `track model stopped while a game opened` |
| A panic, and the model was rebuilt | `track model rebuilt, edit route: panicked at edit.rs: index out of bounds: the len is N but the index is N` |

The first, second, third and fifth are 120, 116, 109 and 106 characters [tried, the second counted with its `Error: `]; the limit is 120. They still begin with "track model stopped", so counts from before and after read together.

- **The call** is what the worker was doing ("edit copyTo", "a timer"). The kind of the last edit, which the text also has, is left out: it takes room and is about the player's game more than the error.
- **Out of memory has no Rust file**, so there the functions of our scripts are added by `thrownLine` from the stack, when the stack reaches one. Chrome keeps ten frames and Rust may fill them all, so often there is none.
- **Rebuilt panics are new rows**, at most one a page load. They show a fault before it stops anyone's game.

## Changes

1. **`game/modelStopped.ts`**: `modelStopped` becomes text, empty at the start. New `modelRebuilt`, text too: the newest panic the worker recovered from.
2. **`workers/clockClient.ts`**, the "recovered" message: `modelStopped` or `modelRebuilt` takes the message's `detail`. The "refused" message: the first one sets `modelStopped` to the fixed words "while a game opened", a constant in `modelStopped.ts`. That is the only way there: of `stopModel`'s three callers, `repair` has already told the page, and the other two are a game or the worker starting [grep]. Notices and everything else stay.
3. **`game/crashCount.ts`**
   - New `modelLine(detail, stopped)`. From the first line: the call, and the panic's text. From the second ("repairs attempted: N, not rebuilt: ..."): the reason. `isMemoryFailure` (`loadText.ts`) says out of memory, "too many panics" is the worker's own text, anything else is a failed rebuild, whose own text is then sent in place of the first panic's.
     It calls `thrownLine(what, err)`: with the text alone for a Rust panic, since its file is worth more than our script names and both don't fit; with an error holding the stack when there is no Rust text and the message is still the first failure's (an empty stack when it is the rebuild's reason, since the stack belongs to the first panic). `thrownLine` then puts `Error: ` before the message. That stays, and the tests expect it: an empty name would leave a stray colon.
     The fixed words "while a game opened" are looked at first and give "track model stopped while a game opened".
     A detail it can't read gives the plain "track model stopped" or "track model rebuilt", never the raw text.
   - The "model" effect sends it; a new effect, kind "rebuilt", does the same for `modelRebuilt`.
   - `failureLine`: a Rust source place (`src\track\wasm\copy.rs:412:30`) becomes its file's name (`copy.rs`), before the other path rule. Everything before the name goes, whatever it starts with: `src\...`, `/rustc/<hash>/library/...`, a drive and its folders (`C:\Users\...\.cargo\registry\...`), either slash. Today ours go out as `src\track\wasm\copy.rs:N:N`, and Rust's own as `<path>:N:N`, with no file.
4. **`shonei-server`**: nothing. No deploy.

## Within the privacy page

`privacy.html` "Failure counts" promises: when the game fails, also if it then recovers by itself, the version, phone or computer, and one line about the error, "with numbers, file paths and anything in quotes taken out".

**Its text doesn't have to change.** A stopped model and a rebuilt one are both failures the player is told about. The call, the file's name and the reason are our own words, and no panic message in the track code prints a name a player typed [grep for `name` in `panic!`, `expect` and `assert!`: only tests].
One thing gets closer to the promise than today: folders of Rust files were still sent, in the demand workers' rows too, and a folder with a file is a path. Only the file's name is left.
Line numbers stay out, as promised. A build, a file and the message lead to the place.

## Readers (round179)

| Thing | Readers | Owner |
|---|---|---|
| `modelStopped` | crashCount.ts:77; freezeTrace.ts:212; ui/InstallBanner.tsx:72; ui/ModelStopped.tsx:9; clockClient.ts:1154, :1159 (the two writers) | modelStopped.ts |
| the detail's two first lines | clockClient.ts:1148-1149 (console, diagnostics file); clockPanic.test.ts:38, :54; now `modelLine` | clockPanic.ts `panicDetail`, `stopModel`, not changed |
| `failureLine` | crashCount.ts; crashCount.test.ts; workers/crowdRefusal.test.ts:39 | crashCount.ts |
| `thrownLine` | diagnostics.ts (T-8743); T-8733 later | crashCount.ts, not changed |

The four that only ask whether it is stopped need no edit: empty text is false. No check, and nothing on the server, looks for the words "track model stopped" [grep].

## Deletes

Nothing but the true and false of `modelStopped`.

## What the player will see

Nothing. No string, no changelog line. Not asked for: nothing.

## Edit time and kept state

One short text made once per stop or rebuild. `modelRebuilt` is written by one message and read by one effect.

## Check

- **`clockPanic.test.ts`**, which fills the real memory and throws the real test panic: `modelLine` on the details it already collects gives "out of memory" with the call, for a full memory and for a repair that runs out. One more case with more panics than allowed gives "too many panics". This keeps the worker's wording and its reader together.
  If `crashCount.ts` can't be loaded there, put the cases in `crashCount.test.ts` with `panicDetail` and `stopModel` imported.
- **`crashCount.test.ts`**: a failed rebuild sends the rebuild's text; a Rust place keeps only the file's name, with no number, folder or drive, for each of `src\...`, `src/...`, `/rustc/<hash>/library/...` and `C:\Users\...\.cargo\...`; "while a game opened" gives its own line, not the plain one; an error with a stack and no Rust text has its `Error: `; a call with an apostrophe ("the hour's trips") comes through whole; a text it can't read sends the plain words; one rebuilt and one stopped row on a page that has both, and no second of either.
- `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`, the same with `src/workers/clockPanic.test.ts` and `src/workers/crowdRefusal.test.ts` (its tree needs `agent_cargo.py wasm` first), `node trainworld/checks/gates.mjs`.

**Budget: "App logic" without its game run.** Nothing on the page changes, and a dev page sends no counts (`quiet`, `playtime.ts`), so a game run has nothing to show. No benchmark.

After the release: on twstats the rows "track model stopped (...)" answer memory or panics. Add them up by the words in brackets: each call has its own row. Any plain "track model stopped" from the new build means the worker's wording and its reader have come apart.

## Production files

trainworld/app/src/game/modelStopped.ts#modelStopped#modelRebuilt (new)
trainworld/app/src/game/crashCount.ts#failureLine#modelLine#startCrashCount (modelLine is new)
trainworld/app/src/workers/clockClient.ts#receiveMessage
trainworld/app/src/game/crashCount.test.ts
trainworld/app/src/workers/clockPanic.test.ts

Estimate: 35 minutes [guess, from the size of T-8658: 54 lines added, 22 removed]. One landing. Builder: Sonnet or Gemini Neon; nothing is left to decide.

VERDICT: simplest
