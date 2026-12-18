# T-6947 plan

**Call made mid-build, 12-17 23:42 (orchestrator, to t6947):** Neon review FIX (notes/T-6947-review.md in the main tree): clockFares.ts loadFares uses cityById(HOME_CITY).country (CITIES[0]) for pre-T-1521 save fare migration; use the legacy save key (LEGACY_SAVE_CITY, nyc) there so old saves don't rescale to Canada when Toronto is first. Check for any other HOME_CITY / cities[0] reader on a save or load path while you're there and fix the same way, listing them. Then typecheck, your unit check, gates, and report.

