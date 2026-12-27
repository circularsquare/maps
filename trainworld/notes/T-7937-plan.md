# T-7937 plan: the game starts on a slow or broken connection

**Decided (orchestrator, 12-27).** The Cloudflare cache rule is set: the live site's two WASM files answer `cf-cache-status: HIT` (asked twice each, 12-27). When a tab is too old and its files are gone (HTTP 404), the screen shows the existing "There's a new version of the game." text instead of the connection one: part of this landing. The "No progress for {n} s" wording stays. Landing 2 is its own task.

**The check's fixes (T-7937-check.md, simplest, PASS WITH FIXES); these win over the text below.**
1. Counting tries: the try that got furthest is the first of three, so two more in a row that get no further end the file. A dead line fails after about 140 s, as today, inside the 180 s watchdog.
2. "Further" means at least 256 KB more (as read, unpacked) than the best try, so a line that cuts every try a little later can't go round without end. A server that drips bytes keeps a file alive, as it does today: accepted.
3. `startGameWait()` calls `markAlive()`, and so does a tab that becomes visible again, so a healthy start never opens with "No progress". The line shows only while the card has no time left to show, so it stays out of T-7916's way.
4. The clock pair failing ends the load at once, without waiting for the trips pair. With "Play without demand" the clock never waits for the trips files. A file given up on the start menu is started again by the pick.
5. Trips files failing alone report as `trips files did not download:` plus the file and reason. "start files in after another try" is sent only when all four came in.
6. In the tree: the Node test and the one game run through the slowing server. `loadfail.mjs`, `t2704-worker-retry.mjs` and `t3734-load-gap.mjs` run at the landing, not in the tree.


Read 12-27 on master (caf6f485d). Nothing was run. `workers/`, `game/` and `ui/` are in `trainworld/app/src/`. Two landings: the first can go beside T-7827 and T-8035, the second waits for T-7827.
No goal in GOALS.md is made less true. No track rule rows added or removed.

## Rule
**A start file is fetched by one owner, and a try ends only when no start file has had a byte for 45 s. A start fails only after three tries in a row that got no further than the best try before them.**
Nothing simpler works: more tries under today's rule still judge each file alone and still count a try that was getting further. A longer limit makes a dead line wait longer and leaves both faults.

## What happens today
The start files are the clock worker's script and WASM (0.44 and 3.49 MB gzipped in the 12-26 release) and the trips worker's (0.21 and 0.94): 5.1 MB, all from anita.garden.
1. `workerWarm.ts` downloads all four at once as the start menu opens (a game named in the address: at its load). The pick waits for the same downloads.
2. Each file has its own 45 s clock (`patientFetch`), started again by the headers and by every chunk. Silence, a network error or an HTTP error ends the try. The next comes after 1 s, then 4 s, always from byte zero. A try that got far counts like one that got nothing.
3. After the third try the file is given up. The first file given up ends the whole load, even while the others still move, and even when only the trips files are missing. A dead line takes about 140 s; HTTP errors take 5 s.
4. Tries used while the menu is up count too: a pick during a file's third try gets only what is left of it.
5. The player sees "Loading" and "0%", standing still, then the failure screen: "The game's files did not finish downloading. Check your connection and try again. (clock script: No data for 45 s)". Try again reloads the page and starts over.
6. With all four in, the workers start and ask for the same files again, expecting the browser's cache. That second request is not watched. The clock's script gets 60 s in all, twice (`BOOT_LIMIT_MS`), and the WASM 180 s. Separate retries: `initWasm` (1 and 4 s), `BOOT_WAITS_MS`, `SCRIPT_WAITS_MS`, `CORRIDOR_RETRY_MS`.

**Is a slow but working download ever cut off by a timer? Yes, in two ways.**
- **Second request, a total time limit.** Where the browser doesn't keep the files (storage full, some private windows and in-app browsers), the clock's script must arrive again within 60 s. Certain from the code. The 5 rows "its script did not arrive, started twice" fit it, and also fit a worker that hangs.
- **One file waiting behind another.** On a slow line a server may send the four files one after the other. A file whose turn hasn't come counts 45 s of silence while the line is busy. Certain from the code that the timer would fire; whether our host sends that way is not known.
- A single file that keeps getting bytes is never cut off.

## What the rows say
"clock worker start timed out", 12-21 to 12-26 17:05, all builds and devices: 95 rows. By day, computer / phone: 12-24 10 / 13, 12-25 25 / 13, 12-26 21 / 7, against 14,486, 13,548 and 12,807 plays: about 2 to 3 per 1,000.
| Reason | Rows | What it is |
|---|---|---|
| No data for N s | 41 | our 45 s limit |
| BodyStreamBuffer was aborted, Fetch is aborted, The user aborted a request | 34 | very likely the same limit: nothing else in this code aborts these downloads, and browsers word it differently |
| network error, Failed to fetch, Load failed | 15 | the connection broke |
| its script did not arrive, started twice | 5 | the worker's own 60 s limit |

- By file: clock WASM 24, trips WASM 26, clock script 24, trips script 16. The clock WASM is two thirds of the bytes and a quarter of the rows, so size isn't what decides. That fits a line that goes quiet, or files waiting for each other. The rows can't tell those two apart.
- **42 of the 95 name a trips file.** Those players may have had all the clock's files, and could have played without trips.
- **A second try working: the rows say nothing.** One is sent only after all three tries failed. The report goes over the same line, so the worst lines are missing. Each press of Try again can add a row, so rows are not players. Only the first file to give up is named.
- **The one thing to add to the crash report:** a line sent when a start's files came in after a failed try ("start files in after another try"). With the failures it gives how often trying again works. This design doesn't depend on it. No server change: it uses the existing `line`.
- Not explained: 16 rows "worker N: its code could not be downloaded" on 12-24, all from build my0yp8h3.

## Can a broken half file stay in the cache?
- **By the normal rules, no.** A download that ends early is an error in the browser, not a finished file. Our files come gzipped with a weak ETag (notes/T-4725.md), so the browser can't resume one and starts again. Two builds never share a file name.
- **If one got in** (a proxy closing a short answer cleanly), today's retries read it from the cache again, for up to the 4 hours the site allows, and Try again would too.
- **No sign of it:** a half script or half WASM gives a syntax or compile error, and there is no such row from 12-12 to 12-26. So the cure is small: every try after a failed one goes past the cache (`cache: "reload"`). No checksums.

## First landing (this task's build)
1. **`workers/wholeFiles.ts` (new, no file names in it, so a Node test can load it):** a set of files fetched under the rule. It holds one "last byte" time for the set, and each file's best length and its count of tries. A try that got further than the best starts the count again at one; the third in a row ends that file. Waits of 1 s, then 4 s, stay. Tries after a failed one use `cache: "reload"`. `asked()` sets the counts to zero, so tries made while the menu was up don't count against the pick.
2. **`patientFetch.ts#patientFetch`:** takes an optional shared "last byte" time. When its timer fires and the set had a byte since, it waits out the rest. Without it, nothing changes for the other callers.
3. **`workerWarm.ts`:** keeps the four names and addresses, and asks for them through one `wholeFiles` set. It answers for the clock's pair and the trips pair apart. Its own loop and waits go. Each chunk still calls `markAlive`.
4. **`main.ts#startDemandPool`** and the `setFilesGate` line:
   - The clock's pair failing ends the load as today.
   - The trips pair failing alone calls `loadCannotFinish` with `game` false, the same sentence and its own report line. The failure screen then has its existing "Play without demand" button, and the clock starts behind it.
   - The clock still waits until the trips pair is in or given up, and until `startDemand` has run: a network sent before the pool exists is lost (`submitNetwork` with no client). No pool is made once the load has failed.
5. **`ui/LoadingScreen.tsx#LoadingCard`:** until the game is in, once `lastAlive()` is 20 s old, the line under the bar also has "No progress for {n} s" or "No progress for {n} min" (both exist, rounded as `loadLines` does). It goes at the next byte. Checked every 5 s.
6. **`game/crashCount.ts`:** a signal for the line above, set by `workerWarm.ts`, sent as its own kind. crashCount must not import workerWarm (trap 1).

## Second landing (its own task, after T-7827)
Worker starts go through the same owner. The owner is reached by a small module holding today's `filesGate`, so the trips code can ask it without naming the track WASM.
- A worker whose script or WASM did not come asks the owner to fetch its files again, then is made once more. A second failure ends it as now.
- The clock worker's 60 s becomes the longer of 60 s and twice what the page's own download of that file took. The 180 s for the WASM follows the same rule. A browser that keeps nothing then has time to load the file twice.
- `initWasm` and `fetchCorridorFile` use the shared waits. The clock worker must keep starting from a real network answer: handing it bytes would lose Chrome's saved compiled code.
- Files: `clockClient.ts`, `clock.worker.ts` (its `initWasm` call), `demandClientMemory.ts`, `demandClientCores.ts`, `demandClientPacks.ts`, `demand.worker.ts`, `linePlaces.ts`, `wasmInit.ts`, `checks/t2704-worker-retry.mjs`. About 45 minutes, Opus.

**Left alone:** city packs, market rows and drives have their own owner (`FetchLine`), and a pack that fails is tried again until it comes. The page's own scripts load before any of our code runs.

## Deletes
- First landing: `workerWarm.ts`'s `pull`, `once`, `files` and `WAITS_MS`; `workerFilesIn`'s one answer for all four files.
- Second landing: `initWasm`'s loop and `WAITS_MS`, `BOOT_WAITS_MS`, `bootTries`, `SCRIPT_WAITS_MS`, `scriptTries`, `CORRIDOR_RETRY_MS`, the fixed `BOOT_LIMIT_MS` and `READY_LIMIT_MS`.

## Readers (paths in `trainworld/app/src/`)
| Thing | Read at | Owner after |
|---|---|---|
| `workerFilesIn`, `warmWorkerFiles` | main.ts:159, 217, 232, 1030 | workerWarm.ts |
| `filesGate` | workers/clockClient.ts:330, 331, 477 | same; its shape (null or a reason) doesn't change |
| `patientFetch` | 18 other files in game/, map/, ui/, workers/; none passes the new argument except wholeFiles.ts | patientFetch.ts |
| `lastAlive` | ui/LoadingScreen.tsx:14 and its watchdog | game/loading.ts |
| `startTimeout` string | workers/clockClient.ts:599; new: main.ts | en.json, unchanged |

## What the player will see
- Slow line: the game starts, however long it takes, as long as files keep getting further. Before: a failure screen after two to three minutes in the cases above.
- Quiet line: "No progress for 40 s" under the bar. Before: 0% with no sign.
- Dead line: the same failure screen after about the same 140 s.
- Only the trips files missing: the same screen, now also with "Play without demand".

## Not asked for (out of the build until Anita says yes)
- Clearer words in place of "No progress for 40 s" while files download: "Downloading the game's files. Nothing has arrived for 40 s."
- After an update, a tab left open can ask for files that are gone and is told to check its connection (about 15 rows, "HTTP N", older builds). Show the existing "There's a new version of the game." and "Save and reload" there?

## Traps
1. `clockClient.ts` and `crashCount.ts` are in the trips cache's key: neither may import `workerWarm.ts`, which names the track WASM.
2. The loading card's watchdog gives up after 180 s with no byte. The longest quiet under this rule is about 140 s (45 + 1 + 45 + 4 + 45), because a try that got further counts as the first of three. Don't add a fourth try or a longer wait.
3. Playwright's `route` turns the browser cache off, so it can't show what the worker's second request does, and it can't send a file slowly.
4. Count bytes as read from the body. With gzip, `Content-Length` is another number or missing.

## Proof, without the internet
- **`workers/wholeFiles.test.ts` (new; docs/architecture.md "Loading, panics and memory"), with a made-up `fetch` and clock:** a file silent for 100 s while another gets bytes is not cut; both silent 45 s ends the try; a try that got further starts the count again; three that didn't end it; a retry goes past the cache; `asked()` clears the count.
- **One game run** through a small Node server in `artifacts/trainworld/scratch/<tree>/`, in front of the tree's own Vite. It passes everything on, answers the four files with `max-age=14400`, and for a chosen file can send so many bytes a second, hold the answer, or cut the connection after so many bytes. T-4725 and T-5641 used the same kind of throwaway server; checks/ has only `route` (hold, delay, cut), in `loadfail.mjs`, `t2704-worker-retry.mjs`, `t3734-load-gap.mjs` and `t3196-download-stall.mjs`. Cases, about 9 minutes:
  1. The trips script held 70 s while the clock WASM takes 90 s to arrive: the game starts and the held file was asked for once. On master it is cut at 45 s and asked for again.
  2. The clock script cut twice, each try further than the last, then whole: the game starts, and the crash line is set.
  3. The trips WASM never answers: the failure screen has "Play without demand"; pressing it gives a running game with its network drawn. One screenshot of "No progress for" on the way.
  4. Everything held: the failure screen before the watchdog's 180 s.
- Existing checks that must still pass: `loadfail.mjs`, `t2704-worker-retry.mjs`, and `t3734-load-gap.mjs` with ONLY=leave. No expected result changes in the first landing.
- Budget row: App logic. No benchmarks. The site's real cache can only be seen after a publish; the new crash line and the rows per 1,000 plays then show whether it worked.

## Edit time, derived state, changelog
Edits: untouched. Derived state: the set's last byte time, best lengths and counts, gone with the page. Changelog, area `demand`, `--fix`: "the game keeps downloading its files on a slow connection". Strings: none new; three reused in a new place (`loading.stalledSeconds`, `loading.stalledMinutes`, `clockClient.startTimeout`).

## Waits for
- **First landing: nothing.** It opens none of `clockClient.ts`, `protocolState.ts` or `demandProtocol.ts`. T-7916 also edits `main.ts`, in other functions, and nothing here touches its time left or percent. It should land first or rebase over a few lines.
- **Second landing: T-7827** (`clockClient.ts`, `clock.worker.ts`), and it takes turns with T-8006, T-8016 and T-7916 on `clockClient.ts`. Not T-8035: neither landing changes a protocol file.

## Production files
trainworld/app/src/workers/wholeFiles.ts (new)
trainworld/app/src/workers/patientFetch.ts#patientFetch
trainworld/app/src/workers/workerWarm.ts#*
trainworld/app/src/main.ts#startDemandPool
trainworld/app/src/ui/LoadingScreen.tsx#LoadingCard
trainworld/app/src/game/crashCount.ts#startCrashCount
trainworld/docs/architecture.md
trainworld/docs/code-map.md
trainworld/changelog/next.json

## Test files
trainworld/app/src/workers/wholeFiles.test.ts (new)

## Size
First landing: about 170 lines in and 45 out, a third of them the test; about 60 minutes, Opus (a wrong order between the pool and the clock loses the network without an error). An estimate from the size, not from a matching finished task.

VERDICT: simplest
