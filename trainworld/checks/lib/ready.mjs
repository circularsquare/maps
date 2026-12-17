// The game loader reads TW_READY_MS at import time.
export function setReadyWait(env, seconds) {
  const ms = Number(seconds) * 1000;
  if (typeof seconds !== 'string' || !(ms > 0 && ms <= 2 ** 31 - 1)) {
    throw new Error('--ready wants positive seconds within the Node timer range');
  }
  env.TW_READY_MS = String(ms);
}
