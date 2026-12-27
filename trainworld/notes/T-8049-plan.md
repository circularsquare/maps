# T-8049 plan: a page whose own scripts don't load says so

**Agreed (orchestrator, 12-27), with the check's fixes (T-8049-check.md, simplest, PASS WITH FIXES); these win over the text below.** 1. Stylesheet: a first failure reloads at once, without the 1 s, so main.ts can't use up the address or the saved start marks first; `tw-started` cancels only the 90 s timer. On a second failure the message lies over everything (high z-index, focus on its button); main.ts gets no new check. 2. If `document.body` isn't there yet, the message waits for DOMContentLoaded. 3. Dark mode: the saved `shade` in localStorage `trainworld-ui`, else `prefers-color-scheme`, read in a try, as privacy.html does. 4. Escape `<` in the inlined strings; the button's handler is set in script, never an onclick attribute. 5. The proof on a published build uses the absolute path `C:/Users/anita/projects/maps/.tw-snap/trainworld/app/dist`, read-only. T-8047 mended loadfail.mjs (12-27): both its cases pass on master. 6. Changelog item `--area bug --fix`. Starts when T-7937 is on master, or is dropped. The "Loading" on the blank page is not in it. 7. While in loadfail.mjs, mend its second part (quietMs=1): the game is sometimes up before the watchdog looks, on master too (1 of 4), so hold one file back there until the failure screen has come. T-7937 landed 12-27 as 6c0e7bc09: start now.


Read 12-27 on master, with the diffs of trees t7937 and t7916 and the website's published copy (12-26). Nothing was run, so what browsers do
below is from the code and the web standards, and marked where the builder must see it. App paths are in `trainworld/app/`.

**Go.** About 65 production lines, no new player string, Sonnet, about 45 minutes. Starts after T-7937 lands.

## Rule
Until the game's own failure screen exists, a few inline lines in the page answer for it. A start ends in the game or in a message with a reload button.
The page reloads itself at most once, and only when a file has really failed, never for being slow.

Nothing simpler: main.ts can't report its own absence, and without the one reload every short drop needs the player.
No track rule rows, no goal touched, no edit time, no derived state.

## What happens today
The page needs 7 files before main.ts runs, 2.1 MB gzipped: main script 843 KB, registry 521, clockClient 476, StartLogo 141, stylesheet 132, two small
ones. Another language adds its messages file, which main.ts waits for (`i18n/index.ts`, a top-level await).

| Case | The player sees now | After |
|---|---|---|
| Main script or one of its static chunks fails | Blank page for good. The body holds only empty boxes | One reload after 1 s, then the message |
| One of them never ends | Blank until the browser gives up, then for good | The message at 90 s. The download goes on, and if it finishes the game opens |
| Stylesheet fails | The game starts without its styles | One reload, then the message |
| Stylesheet never ends | Blank: scripts wait for it | As for a script |
| Language file fails | English, with "There's a new version of the game." | Unchanged (see "Found on the way") |
| Language file never ends | Blank for good | The message at 90 s |
| A file loaded later on demand fails | `vite:preloadError`, then "There's a new version of the game." + Save and reload | Unchanged |
| Worker files | T-7937's | Unchanged |

**An old open page after a deploy is another case**, already handled: its main script has run, `tools/keep_assets.py` keeps the previous build's files,
and past that `staleBuild.ts` offers the reload. One kind does belong here: a tab the browser restores from an old saved page asks for scripts that are
gone (404). It is blank today. The one reload fetches the new page, so it opens.

`refusedWhy`, `noteStaleBuild` and the failure screen all need main.ts, so none of them can help. `legacy-browser.js` runs only in browsers without modules.

## Change
1. **`page-start.js`** (new, beside index.html, ES5, about 45 lines). It does nothing in a browser without modules (`noModule` missing), where
   `legacy-browser.js` speaks.
   - It listens on the document, capturing, for `error` on the page's module script and its stylesheet. A failed static chunk fails the module script too.
   - **First failure**: reload after 1 s, if this page load was not itself a reload and the browser isn't offline. Otherwise show the message. "Was a reload" is
     read from the browser's navigation entry (`type`), else the older `performance.navigation`; if neither exists, no reload by itself. Nothing is stored, so
     blocked storage can't cause a loop. After the player's own reload a failure goes straight to the message.
   - **90 s with no start and no error**: show the message, and don't reload or stop anything.
   - **`tw-started` on the document**: the listeners and the timer go. A message put up by the timer goes; one for a failed stylesheet stays.
   - The message is a full-page box over `#game`: the sentence and the button, styled in the script, right to left for Arabic. The button calls `location.reload()`.
2. **`vite.config.ts#pageStart`** (new plugin, about 15 lines): puts the script inline at a marker in index.html, with the texts read from
   `src/i18n/messages/*.json` at build time. It works on the dev server too. It stops the build if a language lacks a text, if the marker is missing, or if
   the result holds `{{` or `{%`, which the website's Jekyll would read as its own.
3. **`index.html`**: the marker, after the charset and viewport and **before** the content policy, with a comment saying why.
4. **`LoadingScreen.tsx#startLoadingGate`**: dispatches `tw-started` as its last line. From there the watchdog and failure screen own every failure.
5. **`crashCount.ts#startCrashCount`**: the count, below.

### Why inline
- A separate file is one more request on the line that just dropped, and it could be lost with the rest. Inline lines arrive with the page.
- The policy allows scripts only from the site itself, so an inline one after it is refused. A policy in a `<meta>` covers only what follows it, so one before it
  runs, and the policy needs no change. The check catches the marker being moved.
- The address doesn't matter: no URL is used. `deploy.py page_html` adds its metas after the charset and leaves the rest alone.

### Why 90 s
- The files are 2.1 MB, so 90 s is about 190 kbit/s. A 3G phone at 400 kbit/s needs about 45 s.
- The page can't see bytes arriving for its own scripts, only a finished file, so T-7937's rule (45 s of silence) can't be used without downloading them ourselves.
- A wrong guess costs little: nothing is cut off, and the message goes when the game starts. Pressing the button keeps the files already finished.
- Main running into an error before `startLoadingGate` also ends in this message at 90 s. The sentence is then wrong about the cause, but the page isn't blank.

### The reload and one-time notes
With a failed script main.ts never ran, so the address and the notes kept for the next page are untouched. With a failed stylesheet it may run for up to 1 s before
the reload. The "last game died" flag is cleared as the page leaves (`pagehide`), so no false memory message follows. A wish to open the Share dialog after a load could be lost.

## The words
Both strings are in the game and translated, so there is nothing for Anita to review:
- "The game's files did not finish downloading. Check your connection and try again." (`clockClient.startTimeout`, reused)
- Button: "Reload page" (`demandStopped.reload`, reused)

All 16 languages, about 2 KB before compression, from the message files at build time, so there is no second copy. The language is picked as in the game: `?lang=`, the
saved pick, the browser's list, else English. The rule for Chinese (`langOfTag`) is copied in two lines, named in a comment on both sides.

Changelog, one raw item, fix: "the page reloads itself once if the game's files fail to load, then tells you".

## How often
Not measured: no count can see it today. The nearest is "clock worker start timed out": 89 rows in 40,841 plays over 12-24 to 12-26, 2.2 per 1,000, after three tries each
(T-7937-plan.md). Those files are 5.1 MB, the page's 2.1 MB with no second try. By size that is **about 1 per 1,000 starts, some 10 to 15 a day**. It could be off
by several times either way: returning players have files cached, and one try fails more often than three.

**The count can see it cheaply**, for players who get in afterwards. The script notes `script`, `style` or `slow` under one sessionStorage key (in a try). `startCrashCount` reads
it, clears it and sends one row: "page files: script failed", "page files: stylesheet failed" or "page files: slow". Same three fields as every row (build, line, device), no
server change, and privacy.html's "Failure counts" already covers it. Players who never get in, or block storage, stay uncounted. Sending from the script itself isn't worth
it: the line has just failed, and it would need the server's address and the opt-out rules a second time.

## Readers
- `clockClient.startTimeout`: workers/clockClient.ts:602; main.ts `startFilesFailed` once T-7937 lands. `demandStopped.reload`: ui/ModelStopped.tsx:13.
- `startLoadingGate`: main.ts:190, its only caller. index.html as text: tools/deploy.py `page_html`, game/staleBuild.ts `buildChanged` (reads the module script's `src`, unchanged).
- `navigationGate` (checks/gates.mjs) refuses raw reloads in `app/src/` only. `page-start.js` is outside it on purpose: no game is open yet to save.

## Deletes
Nothing is replaced.

## What the player will see
A dropped connection at the start usually fixes itself with one quick reload. If it doesn't, the page says the files did not finish downloading, with a Reload page button,
instead of staying blank.

## Not asked for
- Something on the page while it loads (the first seconds are blank on a slow line). Want a small "Loading" or the logo there? Not in this plan.

## Check
New cases in `checks/loadfail.mjs`, with `--dist <folder>` to run them alone on a built copy through `static-serve.mjs`. Requests are cut by the browser driver, and
`page.clock` moves the 90 s, so they add about 1 minute.

| Case | Must show |
|---|---|
| Main script cut once | Two page loads, then the start menu; no message |
| Main script always cut | Exactly two page loads, then the message; its button makes a third |
| One static chunk always cut (built copy: the registry; dev server: a module main.ts imports) | As above |
| Always cut, with sessionStorage throwing | Exactly two page loads |
| Stylesheet always cut (built copy) | Two page loads, the message, still there after main.ts ran |
| Main script held past 90 s, then let go | Message, one page load, then the start menu without it |

- **Fails without the change**: run it first on today's 8800 build (hard-linked copy of `.tw-snap/trainworld/app/dist`): every case but the held one's ending stays blank or unstyled.
- **With it**: in the tree on the builder's own Vite. The built copy is checked by the orchestrator on the first 8800 build after landing, since trees make no full builds.
  Until then the inline placement in a build is unproven: the plugin runs in both, but the stylesheet and chunk cases exist only in the build.
- **Once, by the builder, not kept**: "always cut" in Firefox and WebKit (both installed for Playwright), since the loop guard rests on them reporting a script's reload as `reload`. If either
  loads the page a third time, stop and report.
- Typecheck, gates, `i18n.mjs`, `crashCount.test.ts` with one row added, one screenshot of the message at phone width.

## Order
- **T-7937 (tree t7937) first.** It changes `crashCount.ts` (same function), `LoadingScreen.tsx` (another function) and architecture.md. Start from master after it lands. Its files are the workers',
  asked for only once main.ts runs, so the two never judge the same download.
- **T-7916 (tree t7916)**: no code file in common. Both touch `docs/architecture.md`, in different paragraphs. Either order.

## Production files
trainworld/app/page-start.js
trainworld/app/index.html
trainworld/app/vite.config.ts#pageStart#defineConfig
trainworld/app/src/ui/LoadingScreen.tsx#startLoadingGate
trainworld/app/src/game/crashCount.ts#startCrashCount
trainworld/app/src/i18n/intl.ts#langOfTag
trainworld/docs/architecture.md
trainworld/docs/code-map.md
trainworld/changelog/next.json

## Test files
trainworld/checks/loadfail.mjs
trainworld/app/src/game/crashCount.test.ts

## Size
About 65 production lines (45 script, 15 plugin, 5 elsewhere), 80 of checks. **Sonnet, about 45 minutes**, a guess from the size: 20 to build, 25 to test. Then about 2 minutes on the next 8800
build. `page-start.js` and `pageStart` are new.

## Found on the way
A language file that fails says "There's a new version of the game." even when only the connection broke, since `vite:preloadError` doesn't ask `buildChanged()`. The game still runs, in English. Worth a
small task only if players mention it.

VERDICT: simplest
