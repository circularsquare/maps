# Brief: wording-sweep (T-5568)

You are `wording-sweep`, a Gemini Neon worker on T-5568, in tree `.tw-trees/wording-sweep`. Read trainworld/CLAUDE.md
"Player text" and `trainworld/docs/text-style.md` (the text pass guide). Grep TASKS.md for T-5568.

Anita's calls (12-06), apply them across every player string and the number/time formatters, English first:
1. Units take a space: "18 m", "3.2 km", "5.5 min". Keep or make it so everywhere.
2. Rates say "per" or a slash: "per hour" or "/ hour", "per day" or "/ day"; never "an hour", "a day" (e.g. "trains an hour" -> "trains per hour", "15 an hour" -> "15 per hour"). Same for similar cases ("a week", "a year", "a km"...).
3. A train changing direction at the end of a line is "turn back", never "turn around" (e.g. "{line} needs this crossover to turn around" -> "... to turn back").
4. Durations use one form: "1h 5min" (hours and minutes, no spaces inside each part, a space between). Today they show as "1h01m", "2 h 5 min" and "134 min": find each formatter (app/src/game/format.ts and friends) and make one rule. Say what a duration under an hour shows ("45min"?) and over a day, and keep that consistent with rule 1 only if she said so (she chose "1h 5min", so durations are the one place without a space before the unit; say this in docs/text-style.md).

Then update all locales (translation passes per docs/localization.md), `i18n/context.json` where it describes these, and record the four calls in docs/text-style.md (replace its open questions on them). Run `node trainworld/checks/i18n.mjs` and `npm run check --prefix trainworld/app`. Code changes only in formatters, no behaviour change otherwise.

Report: every changed English string old -> new (group repeats), the duration rule with examples, check results.
