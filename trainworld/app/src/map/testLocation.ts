// cities and perfFlags read the page URL during module evaluation.
(globalThis as Record<string, unknown>).location ??= { search: "", hash: "" };
