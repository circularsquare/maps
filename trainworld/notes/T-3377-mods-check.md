VERDICT: simplest

1. **Simplest model:** Keeping a mod as one HTML string rendered in a sandboxed iframe (`sandbox="allow-scripts"`) served from `mod-box.html` and talking only through `modBox.ts#answer` -> `bridge.ts#METHODS` is the simplest model that isolates sign-in/saves and still runs inline scripts (`srcdoc` inherits `app/index.html:43`'s `script-src` and runs nothing, verified in `artifacts/trainworld/scratch/modsplan/chrome2.txt:112`). Keeping `ModButton` (`app/src/ui/NewGame.tsx:165-169`, hidden by `MODS_SHOWN = false`) until step 3 is fine because it is a different kind of mod (starting-settings JSON), not a duplicate of this system.
   - rule: A pasted or opened HTML mod runs in a locked panel with no internet access and can only read your network and rename or recolor it; exceptions: none (phones and browsers without Trusted Types do not show the Mods section or open boxes — keep, since phones have no panel space and Trusted Types is part of the sandbox).

2. edit time ok
   - No per-edit or per-preview work and no world scans (`T-3377-mods-plan.md:150`). Only `dayPassed` watches clock hours, and mod calls are rate-limited in `answer` (1 in-flight, 100 ms gap, max 100 queued, `T-3377-mods-plan.md:69`).

3. derived state: none
   - Open boxes follow the stored switch list; `METHODS` is exported from `app/src/game/bridge.ts:816` as the single list rather than copied.

4. visible: Two unasked visible items in Landings 2–3 wait for Anita's yes (already flagged in `T-3377-mods-plan.md:138-141`): pre-populating the three example mods in everyone's Settings list (switched off, no Remove), and showing a broken mod's error in its panel with Copy error. Landing 1 shows nothing.
   - controls: Landing 1 = none new. For Landings 2–3, the plan does **not** yet name the existing component each new control copies (`ModsSection.tsx` rows/switches/remove-confirm/paste/file-picker, and especially `ModPanels.tsx`'s left-edge foldable panel, which has no named existing match). Name the matching components (or confirm the new panel layout) before launching Landing 2.

5. limits: ok
   - No fixed speed or memory stop rule, no removed penalty/rule/test limit, no track rule rows touched. Name length cap (80) and line letter cap (12; `app/src/ui/inspector/LineTitle.tsx:60-76` has no `maxLength`) are new input guards in `answer`.

6. gaps:
   - **Security bypass in `mod-box.html` (DOMImplementation):** `servers.mjs:25-30` blocks `createElement`/`createElementNS`, `DOMParser`, `XSLTProcessor`, and Trusted Types HTML sinks, but a mod can still call `document.implementation.createDocument("http://www.w3.org/1999/xhtml", "iframe", null)` (or `"link"`) and append `doc.documentElement` to create a real `<iframe>` (restoring `RTCPeerConnection`) or `<link rel="preconnect">`. Fix: also delete `DOMImplementation.prototype.createDocument` and `createHTMLDocument` (or shadow `Document.prototype.implementation`).
   - **Defense-in-depth in `mod-box.html` (workers & Trusted Types gate):** `servers.mjs:5` omits `worker-src 'none'`; without Trusted Types, `new Worker(blobUrl)` succeeded in all three browsers (`chrome2.txt:39`, `firefox.txt:39`, `webkit.txt:39`). Add `worker-src 'none'` to `mod-box.html`'s CSP, and make `mod-box.html` stop if `!window.trustedTypes` (not just `self.origin !== "null"`) so Landing 1 is safe alone before Landing 2's UI gate.
   - **Minor checks in Landing 1 code:** Ensure `answer` checks `call` via `Set`/`includes` on `METHODS` (not `in`), and `readPage`/`stopLoops` instruments every executable `<script>` block (skipping non-JS types like `application/json`, and handling or rejecting `<script type="module">` cleanly).
   - **Missing file in Landing 1 `Production files`:** `T-3377-mods-plan.md:60` says `acorn`'s licence line goes where the other libraries' are — that is `trainworld/tools/opensource/files/NOTICE.md:128-142`, which is missing from `## Production files` (`T-3377-mods-plan.md:74-84`). Also clarify that `app/package.json` and `app/package-lock.json` are edited by the orchestrator when installing `acorn` pre-launch (workers cannot run `npm install` or write into the shared `node_modules` junction, `tools/worker_allowlist.py:135`).
   - **Doc heading for `modPage.test.ts`:** The plan doesn't name the docs heading `modPage.test.ts`'s top comment will cite (like `app/src/game/modSettings.test.ts:1` cites `docs/modding.md "The settings file"`), and `docs/modding.md` isn't touched until Landing 3. Cite `docs/code-map.md` or add the heading in Landing 1.
   - **Verified master claims:** `bridge.ts:816` (`METHODS`), `modded.ts:16,49`, `checks/lib/reads.mjs:646`, `app/index.html:43`, `tools/sharepreview/worker.js:50`, reused i18n keys (`app/src/i18n/messages/en.json:403,2124,3011`), `changelog.py:60` (`--area community`), and `worker_allowlist.py:15` (`npm run test:ts --prefix trainworld/app ...`) all match master.

## Brief's specific questions

- **Can code in the box reach sign-in, saves, or the internet?**
  - **Sign-in & saves:** No. `sandbox="allow-scripts"` (no `allow-same-origin`) gives opaque origin `"null"`, blocking `parent` DOM, `localStorage` (`app/src/game/account.ts:3`), IndexedDB/OPFS, and `serviceWorker`. `mod-box.html` stops when `self.origin !== "null"`.
  - **Internet:** Almost closed, with two fixes needed above (`DOMImplementation.createDocument` iframe/link bypass, and `worker-src 'none'` + `!window.trustedTypes` stop). Note one residual minor point: `frame-src 'self' https://accounts.google.com` lets a box navigate itself to `https://accounts.google.com/?...` (sending a request to Google, not an attacker) or `'self'` (opaque-origin reload). Forms, popups, fetch, beacon, websockets, `blob:`/`data:` navigation, and `ping` are all blocked; Chrome's TCP-only connect on a refused `<a>` click is already noted and accepted (`T-3377-mods-plan.md:48`).
- **Is the loop check (`acorn` + `stopLoops`) simplest, or is "mods off after a stuck start" enough?**
  - Keep the loop check. "Mods off after a stuck start" alone is **not** enough: in Firefox and WebKit a stuck loop freezes the entire game tab (`firefox.txt:115`, `webkit.txt:115`), and an AI-written loop inside `game.on("day", ...)` or a button click fires *after* the 10 s startup note clears — so it freezes the game, loses unsaved work, and doesn't even disable the mod on reload. Even in Chrome, removing a stuck box leaves its shared opaque-origin renderer pinned at 100% CPU and blocks all other mods until full page reload (`T-3377-mods-plan.md:28-29`). `guard.mjs` is 18 lines and `acorn` is 56 KB lazy-loaded.
- **Does `frame-src 'self' https://accounts.google.com` in `app/index.html:43` break anything today?**
  - No. `frame-src` only governs `<iframe>`/`<frame>`. Map tiles, fonts, and sounds use `fetch`/CSS/Audio/workers (`worker-src 'self' blob:` is separate). `git grep iframe trainworld/app/src` has 0 hits; Google sign-in (`app/src/ui/AccountPanel.tsx:29,57`) only frames `https://accounts.google.com/gsi/...`; `tools/sharepreview/worker.js:50` strips the CSP meta tag on share stubs.
- **Are the calls the smallest useful set?**
  - Yes: reusing `bridge.ts#METHODS` as-is (all 9 already implemented) avoids a second allowlist, and the single `"day"` event avoids polling `status`.
- **Is Landing 1 safe alone and its `Production files` complete?**
  - Safe alone once `mod-box.html` also stops on `!window.trustedTypes`, adds `worker-src 'none'`, and blocks `DOMImplementation.createDocument`/`createHTMLDocument`. `Production files` is missing `trainworld/tools/opensource/files/NOTICE.md`.
- **What is cuttable from Landings 2 and 3?**
  - Landing 2: the panel **fold/unfold** button could be cut (close/switch-off already exists), though it's tiny and useful for audio/background mods. Keep "Open a file" (Anita asked for files, `T-3377-design.md:3`) and the 10 s crash-latch (covers non-loop freezes like OOM/regex/`onclick`).
  - Landing 3: pre-populating the **three examples in everyone's Settings list** (with special non-removable handling in `mods.ts`/`ModsSection.tsx`) is cuttable if Anita prefers keeping examples in `docs/modding.md` or Discord only.

## Goals

- Task `T-3377` (`trainworld/TASKS.md:289`) has no `{goal:...}` tag in its head.
- goals: none further away.

CHECK: PASS WITH FIXES
