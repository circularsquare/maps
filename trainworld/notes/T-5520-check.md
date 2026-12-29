VERDICT: simplest

1. Simplest model: keeps the existing size checks and `WHY_TOO_BIG` token, formats `{limit}` from `MAX_SAVE` (`workers/cloud.ts:70`) inside existing `whyText()` (`workers/cloud.ts:83-93`), and splits the already-separate copy branch in `shareGame` (`game/community.ts:272-280`) onto `community.errCopyTooBig`. No server change, no new save/sync fields, no parallel fallback. (`game/keepNudge.ts` in the file list is not needed: `keepNudge.ts:46` already passes the raw `WHY_*` token through to `ui/KeepDot.tsx:18`.)
   rule: A game over the account save limit says the limit on its card, crossed cloud and yellow dot, and a game whose copy is too big to share says you can still share the diagram; exceptions: a server 413 on community upload (`game/community.ts:196`) keeps the general "too big to share" text because the server does not say which part exceeded the cap (keep: avoids a server change/deploy for a rare backstop).

2. edit time ok
   Only changes error-string formatting and display in [cloud.ts], [community.ts], [SavesPanel.tsx] and [KeepDot.tsx]; no work on edits, previews, saves or sim loops.

3. derived state: none
   `MAX_SAVE` ([cloud.ts]) already owns the client upload cap (`cloud.ts:329`), and `whyText()` formats it directly on render; no cache, table or stored copy is added.

4. visible: as asked
   Matches T-5520 and Calls (both new/changed strings go on Anita's text review list per `CLAUDE.md`). Note that switching the two hovers to `whyText()` also surfaces `cloud.unreachable` (`"The server seems to be down"`, [en.json]) in place of raw English `"The server could not be reached"`.

5. limits: ok
   No fixed speed/memory stop rule, no penalty/refusal/test limit removed or loosened, and no track rule rows touched.

6. gaps:
   - **`checks/i18n.mjs` will fail on all 15 non-English languages**: `cloud.tooBig` is translated without `{limit}` in all 15 `app/src/i18n/messages/<lang>.json` files (e.g. [ar.json], [de.json]). Adding `{limit}` to `cloud.tooBig` in [en.json] triggers 15 `{limit} missing` faults in [i18n.mjs] (and `smoke.mjs`). Fix: drop `cloud.tooBig` with `node trainworld/checks/l10n.mjs drop cloud.tooBig` and add a new key (e.g. `cloud.tooBigLimit`), or remove `cloud.tooBig` from all 15 `messages/` and `sources/` files so they fall back to English until translated.
   - **Two standing cloud checks break when hovers switch to `whyText()`**: [t2614-cloud-fail.mjs] asserts `'Not on your account yet\nThe server could not be reached. ...'` and [t988-cloud.mjs] asserts `/^Not on your account yet\. .*(could not be reached|Offline)/`. Because `WHY_UNREACHABLE` ([cloud.ts]) maps to `cloud.unreachable` (`"The server seems to be down"`), fixing [KeepDot.tsx] and [SavesPanel.tsx] to call `whyText()` breaks both checks. Update both checks' expected strings (or align `cloud.unreachable`), and add them to the plan's file list.
   - **Card display & formatting details**: specify formatting `{limit}` via the existing `accountPanel.megabytes` key (`t("accountPanel.megabytes", { size: tNumber(MAX_SAVE / 1048576) })`, matching [AccountPanel.tsx]); note that [SavesPanel.tsx] (`SlotFacts`) must add `WHY_TOO_BIG` alongside `WHY_DAMAGED || WHY_NEWER` so cards show it; update [context.json] (`savesPanel.notSyncedWhy`) which still says `"(stays in English)"`; drop unused `game/keepNudge.ts` from the file list.
   - **Test placement, docs heading & done commands**: Calls item 4 does not name the test file(s), the docs heading their comment will cite (e.g. `docs/ui-windows.md "Card actions"` / `"Community"`), or the done command / budget row (App logic: typecheck, `checks/i18n.mjs`, TS unit tests, and 1 screenshot per new text; all commands are allowed by [worker_allowlist.py]).

## Goals

- No goal tag in [TASKS.md].
- goals: none further away

CHECK: PASS WITH FIXES
