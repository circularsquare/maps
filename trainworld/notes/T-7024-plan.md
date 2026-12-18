# T-7024 plan

**Call made mid-build, 12-18 17:23 (orchestrator, to t7024):** Orchestrator, her correction (12-18): 'i dont think wires will be truly invisible, we can totally show strokes that are less than 1px wide, they just show fainter. i can see this if i zoom out a lot and look at a high speed line. so yeah dont worry about that.' So at 0.75 width keep the two wires at their true width even below 1 px (drawn fainter, as high speed's white is), never hidden by a minimum-width cut-off. If WIRE_MIN_PX hides wires below a width, make it fade them instead (one rule, the same as high speed's white). Note the rule in docs/ui-map.md where thin strokes are described: a stroke thinner than a pixel draws fainter, never disappears.

