# T-7826: a price you can't pay is red on every Construct button

**Call made mid-build, 12-25 13:17 (orchestrator, answering t7826's question 1):** Compare the combined cost: red means this click can't be paid, so it must agree with the check the click makes. Take the same sum that check uses, not a second one; the number shown stays the platform price. For Construct the shown price and the click's price are the same, so nothing differs there. Screenshots in scratch are fine. Question: "Platform expansion shows just its platform price on the button, with extra cars only in the hover. I would compare the displayed platform price alone per the draft, leaving its combined click check unchanged. Agree or compare the combined cost? Screenshots must go to scratch per worker rules, please copy them to review on landing."

**Call made mid-build, 12-25 13:19 (orchestrator, to t7826):** The plan names a changelog area that doesn't exist (lines). Use track for the red price, without --fix.

Anita, 12-25, on the line panel's small wrench button with its price: "oh also this number in the little construct button should be red if u dont have enough money." Picture: artifacts/trainworld/scratch/orchestrator/her-shots-2026-12-25/construct-price-red.png.

## Rules

- The number (not the wrench or the button) is red when the price is more than the cash on hand, the same colour and comparison the Build tab's blueprint total already uses (T-527, docs/ui-building.md, Blueprint).
- One owner: one small shared piece decides and colors a price against the cash. The blueprint total and constructButton (the line panel's, and every place that shares it) both use it. If other buttons that spend money show a price on the button itself (Rebuild, the crowding upgrades), they use it too; list them in the report. Prices only in a hover stay as they are.
- It changes when the cash does, without a new quote. In sandbox or with unlimited money it is never red.
- No new text. The button works as today: clicking says why it can't be paid.
- T-6172's Construct button for a selection has its price in the hover only, so it isn't touched.

## Check

Typecheck and one screenshot, light and dark, of a line panel with too little cash. Changelog item, area lines.
