# T-8455 plan

**Call made mid-build, 12-30 11:06 (orchestrator, answering t8455's question 1):** Yes, the emitted moduleIds, of both builds together; no change of bundler. My 'esbuild' was a wrong guess. Question: "T-8455: bundleWorker actually uses Vite build in memory with configFile false, not esbuild. Use its emitted chunk moduleIds for both builds (includes each module in the output), or all resolved modules via getModuleIds (includes fully tree-shaken code), or switch bundlers? I recommend emitted moduleIds for actual child inputs, preserving the child and no Vite server."

