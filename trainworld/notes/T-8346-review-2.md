**T-8346 second review: all three faults are mended, and I found nothing new that needs fixing.** I read the code only and ran nothing.

**1. The three faults and the smaller waste**
- **Reading the front: mended** (`app/src/workers/saveCodec.ts:12-40`).
  - Unpacking stops after the header plus 4 track bytes. The `finally` frees the stream on success and on error. The packed record is still read whole from storage.
  - A save cut or damaged within the front throws, and so does one without gzip or without the TWG1 header. The old reader refused those two formats as well. A corrupt header length can't cause a huge allocation, because the buffer grows only as bytes arrive.
  - Damage after the front goes unseen, so that save can still give medals. That is harmless: opening it still does the full check.
  - `isNewerSave` is still asked, through `decodeRaw` (`saveFile.ts:689`), and the 4 track bytes are enough for it.
- **Stopped simulation: mended.** `clock.worker.ts:446` handles "earned" before the branch at 469, so no notice repeats and the pass still runs.
- **Hover: mended** (`style-main.css:603`). `.ui-tag` is `width: max-content`, so ordinary hovers keep their width.
- **Message only when needed: mended for normal saves** (`otherGames.ts:6`). Once every slot is filled, it stops.
  - It never stops for a save that can't be read but isn't marked damaged, such as one from a newer version. Each opening of Achievements then sends the message, and `listSlots()` reads all the packed saves again (`saveFile.ts:1273`). `failedEarned` prevents a second unpack until the page reloads. The player sees no error, at most a short wait on edits with many big saves. I would leave it.

**2. Other callers: no harmful change**
- `decodeSaveHeader` has two callers: the medal pass and `saveRefusal` (`memoryCheck.ts:101`), which uses it only when a slot lists no cities.
- `saveRefusal` serves opening a slot, a backup, a shared network and "calculate trips". One difference: a save damaged after its header and too big for the device now gets the memory message before the damaged one. Nothing is written either way.
- File import, `checkSave`, game loads and shared copies still unpack everything. `sharedSave.ts:104` makes the same checks as before. Listing only gains the `earned` field, and sync doesn't use the new reader.

**3. Nothing new wrong**
- The codec table keeps the size cap for `decompressGzip`, and the page's codec worker handles the new operation.
- The slot list is published before the save loads (`clock.worker.ts:348`), so opening Achievements early doesn't miss the request.

VERDICT: PASS
