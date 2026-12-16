// On a fresh game: node trainworld/checks/play.mjs do --file trainworld/checks/t6713-crossover-undo.mjs
// Queue all three together so finalization needs the first edit's state while undo is already waiting.
await page.evaluate(async () => {
  const c = window.tw.client;
  const add = (name, early = false) => c.edit({ op: 'addLine', stops: [], name, colour: '#336699' }, early);
  const base = await add('Base');
  if (!base.ok || base.line === undefined) throw new Error('Could not create the line to finalize');
  const [added, finalized, undone] = await Promise.all([
    add('Temporary', true),
    c.edit({ op: 'finalizeLineCrossovers', line: base.line }),
    c.edit({ op: 'undo' }),
  ]);
  if (!added.ok || added.line === undefined || !finalized.ok || !undone.ok)
    throw new Error(JSON.stringify({ added, finalized, undone }));
  const lines = window.tw.world.value.save.lines;
  if (!lines.some(l => l.num === base.line) || lines.some(l => l.num === added.line))
    throw new Error('Undo did not remove just the temporary line');
})
