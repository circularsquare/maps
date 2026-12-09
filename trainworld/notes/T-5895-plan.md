# T-5895 plan: demand client state to its owners
Measured now: 1,360 `this.h.` uses (986 lines) of 112 client members, in 9 files. Three kinds:
(a) ~330 already ask an owner (`this.h.packs.`, `.asides.`, `.levels.`, `.memCtrl.`, `.pub.`, ...): stay.
(b) ~560 read pool-wide state the checks and demandTrace also read off `twDemand.client` (computeN, cur, workers, holding, log, failed, hold, waiting, latest, fetching, opened, auxOpen, auxFetching, auxShared, auxAt, ready, job, start, status, version, shownSnap, cacheSolve, lastKey): stay on the client, since no check may change and a getter left behind would be a forwarder.
(c) ~250 are state one module mostly uses and nothing outside the ten files reads (grepped checks/, tools/, app/src): these move.
Moves (field or method goes to the owner; the owner drops `this.h.`; others say `this.h.<owner>.x`; no getter left behind):
- DemandClientPacks: fetchingBare, fetchingUndecided, bareOpen, bareKept, unreadable, bytes, downloads, onOpen, onAuxOpen, acks, ackedBy, packAcks, mktOpenMs, mktMem, estUnitMem, guessTrips (~90 fewer).
- DemandClientMemory (worker lifecycle): isReady, pendingCloses, picked, refreshing, lastTrouble, planRoom, spawn + stallSent, dealPeriods, marketsMsg, auxGroups, periodsOf, marketsOf (~55 fewer).
- DemandClientPublish: days/mainDays, cityVersion, pushed, unsettled, uncovered, editAt, netWorld (~45 fewer).
- DemandClientSolve (it writes them in `receive`): doneBy, inUnit, heard, unitMsMax, unitTimedIn, unitQuietMs, boxes, kinds, periodTable, dayTable, airportVisitors (~20 fewer).
- DemandQueries: nextQuery, pendingQueries, qlog, focusEpoch, focusCity, focusFrame, syncFocus, endQueries (~15 fewer).
- DemandAside: netSeq + netCount (6 fewer).
Deleted:
- `holdersOf` (an alias of `solvingHolders`; 4 callers call that).
- Client forwarders only its own module functions or siblings call: flush, autoCores, coresEstimate, restartStuck, restartForSave, retryBroken, oldestDownload, legsKey, stationsAhead; callers name the owner.
- Any client member the compiler and a grep show nothing reads (checked one by one at build; listed in the note).
Stays, and why:
- Everything in (b); the getters under "read by checks / debug / trace" that a check or demandTrace reads.
- submitNetwork, checkHold, holdDone, cacheDone, fail, idle, settleIdle, newJob, jobNeedsSolve, the holder lookups: they join several owners; moving them only moves the `this.h.` to the other side.
- DemandLod's 9-callback hooks: already the owned shape (9 uses).
- No method bodies change beyond the receiver; no worker message, order of work, or save byte changes. Exports of all ten files keep names and signatures.
Order (each step typechecks, so 90 minutes can stop after any): Packs, Publish, Memory, Solve, Queries, Aside, deletions.
Expected: `this.h.` about 1,360 -> 1,130 uses (17% fewer); lines down by roughly 20-40 (moves are line-neutral, only the deletions cut).
VERDICT: simplest under the brief's rules. A simpler end state exists outside them: let the ~15 checks and demandTrace read moved fields from their owner (`client.packs.opened`), which frees fetching, opened, the aux sets, ready and job as well (about 150 more), and leaves the client holding only the pool (workers, computeN, holding), the solve in hand (cur, waiting, log, hold) and its wiring.
