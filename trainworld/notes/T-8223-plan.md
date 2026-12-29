# T-8223 plan

**Call made mid-build, 12-28 23:21 (orchestrator, answering t8223's question 1):** Yes, scratch/t8223 is right; I copy it over. Question: "The requested artifacts/trainworld/review/mode-icons.png is outside my writable roots. Can I leave the finished mode-icons.png in artifacts/trainworld/scratch/t8223 for you to place in review on landing, or do you prefer another destination? I recommend scratch for the handoff."

**Call made mid-build, 12-28 23:34 (orchestrator, to t8223):** The icons look good; Anita has the picture. Neon found one thing (artifacts/trainworld/review/t8223-T-8223-final-20261228233211068626-neon.md): the 20 px size only applies inside .tool-bar, so the same icons are drawn at 19 px in the selection bar (Blueprint, .bp-type) and at 16 px in the phone's mode pickers (.tool-bar-pop). Best is one rule for svg.mode wherever it stands in a button, in place of the 19 px rule, not two more selectors. grep for every other place that draws a mode icon (line lists, panels, stats) and say what size each gets. One screenshot with the selection bar and the phone picker. Typecheck, gates, five lines, Fate: done.

