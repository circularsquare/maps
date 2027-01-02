// The local account server the checks run. Its address is fixed (the page's `?acct=local`) and a run may stop and
// restart it, so one account check at a time holds it for its whole length, across all trees.
import { mkdirSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MACHINE_EXIT } from '../cores.mjs';
import { maps } from '../twpaths.mjs';
import { waitRun } from './run-lock.mjs';

export const ACCOUNT_SERVER = 'http://127.0.0.1:8083/';

/** Waits for this run's turn; call it before claiming cores, so a waiting run holds none. With `own` (the check starts
 * the server itself) nothing else may be answering there. Returns the milliseconds waited. */
export async function takeAccountServer({ own = true } = {}) {
  const lock = join(maps(), 'trainworld/data/work/account-check.lock');
  mkdirSync(dirname(lock), { recursive: true });
  const who = `${basename(process.argv[1])} in ${basename(fileURLToPath(new URL('../../../', import.meta.url)))}`;
  const start = Date.now();
  if (!await waitRun(lock, who)) process.exit(MACHINE_EXIT);
  const waited = Date.now() - start;
  if (own && await fetch(ACCOUNT_SERVER + 'noritetsu/config').then(() => true, () => false)) throw new Error(`a server already answers on ${ACCOUNT_SERVER}: stop it first`);
  return waited;
}
