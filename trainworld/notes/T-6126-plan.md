# T-6126 plan: a broken loop says why

This is the app landing that notes/T-6122-plan.md splits off (its bullet "New task {after:T-6122}, 'A broken loop says
why'"), checked with that plan (notes/T-6122-check.md). T-6122 landed 3cc2ec69f: a both-ways ring that can't run its
return lap is broken with `Issue::NoLapBack`; today the app shows the generic "No route between these stops".

Invariant: every broken reason the sim can give has its own text in the line panel and the trouble list.

**Call made mid-build (orchestrator 2, 04:50):** the alert says "Set the line to One way", but the One way / Both ways
toggle only showed inside RoundTrip, which a broken line doesn't render. One `LoopDirection` row now renders in
RoundTrip as before and under the broken alert when the reason is `noLap`, so the alert names a control the player can
see. No Rust changes.

## Places that change (copy the `noTurn` reason's pattern)
- app/src/game/issues.ts: entry `NoLapBack` -> `issues.noLapBack`.
- app/src/game/oneWay.ts#brokenReason: `NoLapBack` -> new reason `noLap`.
- app/src/ui/inspector/LineInspector.tsx `BROKEN_TEXT` (and the stale T-3835 comment at the toggle, now "a balloon runs
  once until T-5723"); app/src/ui/TroubleList.tsx `BROKEN_TIP`, and `noLap` skips `troubleList.fixBroken` as `noTurn` does.
- en.json and context.json, drafts for her:
  - `issues.noLapBack` (new, refusal): "This loop's track only goes around one way."
  - `lineInspector.brokenNoLap` and `troubleList.brokenNoLap` (new, broken alert): "This loop's track only goes around
    one way. Set the line to One way to run it."
- Translations wait for her "text acknowledged".

## What the player will see
A loop broken because its track only goes around one way says so in its panel and in the trouble list, with how to
fix it, instead of "No route between these stops".

## Production files
- app/src/game/issues.ts; app/src/game/oneWay.ts#brokenReason; app/src/ui/inspector/LineInspector.tsx#BROKEN_TEXT;
  app/src/ui/TroubleList.tsx#BROKEN_TIP; app/src/i18n/messages/en.json; app/src/i18n/context.json

## Done
Typecheck; `node trainworld/checks/i18n.mjs`; one screenshot of a broken loop's panel if a scene gives one cheaply,
else say so; `node trainworld/checks/gates.mjs --change fix`. Budget "UI, text, CSS". About 25 min, Neon.

VERDICT: simplest (the T-6122 plan's, checked)
