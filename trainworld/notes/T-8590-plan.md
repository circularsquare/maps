# T-8590 plan: the last texts of 0.6 in 15 languages, round two

Made January 1, 01:05. Round one is on master (notes/T-8590.md: what was chosen, the glossary, what was least sure). This round does everything settled by now, so that the last one, after the cut, is a handful of keys and the changelog.

1. **English first** (texts already agreed, from Neon's pass): a period on `blueprint.someTracksTip`, `blueprint.wholeTypeTip`, `cities.deactivatedHereTip`, `lineInspector.limitSavingTip`; `marketTrip.mixedRepTip` "Holiday and long trips between the two ends in the {period}"; `marketTrip.trainOthersTip` "Transit trips of every kind between the two ends in the {period}".
2. **Find the work with the tool, not by hand:** checks/l10n.mjs and i18n.mjs name what is missing, stale or has a lost placeholder. Known: trackSheet.*, effectiveTime.*, helpTopic.timeTitle, demandSheet.*, modesSheet.breakEvenTip (three placeholders), schedulePanel.endStop*, travel.byOther, troubleList.below, blueprint.wholeTypeTip, blueprint.someTracksTip, lineInspector.limitSavingTip, the riders' phrases, the keys of T-8615 and T-8618. Not: the mod picker's strings (newGame.*mod*), off in 0.6.
3. **Translate** by docs/localization.md and the glossary, in each language's own voice; the riders' phrases are jokes: write what such a rider would say, short enough for the bubble.
4. **Second look:** another model reads each language against the English (round one's way), and its findings are judged, not copied.
5. **Not now:** the changelog, which is still growing.

Done when: l10n.mjs and i18n.mjs name nothing but the mod strings, in all 15 languages; screenshots of the Track, Navigation, Demand and Modes windows in de, ja and ar without cut or overlapping text.

## Production files
- trainworld/app/src/i18n/context.json: small
- trainworld/app/src/i18n/messages/ar.json: small
- trainworld/app/src/i18n/messages/ca.json: small
- trainworld/app/src/i18n/messages/de.json: small
- trainworld/app/src/i18n/messages/en.json: small
- trainworld/app/src/i18n/messages/es.json: small
- trainworld/app/src/i18n/messages/fr.json: small
- trainworld/app/src/i18n/messages/id.json: small
- trainworld/app/src/i18n/messages/it.json: small
- trainworld/app/src/i18n/messages/ja.json: small
- trainworld/app/src/i18n/messages/ko.json: small
- trainworld/app/src/i18n/messages/pl.json: small
- trainworld/app/src/i18n/messages/pt.json: small
- trainworld/app/src/i18n/messages/ru.json: small
- trainworld/app/src/i18n/messages/tr.json: small
- trainworld/app/src/i18n/messages/zh-Hans.json: small
- trainworld/app/src/i18n/messages/zh-TW.json: small
