// T-5425: the output-name and output-path guards behind screenshot's kept PNGs and export_save.
// Run: node --test trainworld/mcp/guards.test.mjs

import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { assertSafeName, assertSafeControl, safeOutputPath, writeSafeOutput } from './guards.mjs';

const BAD = ['', '..', '.', '../x', 'a/b', 'a\\b', '/abs', 'C:', 'C:x', 'with space', 'dot.png', 'x.save', 'tab\t',
  'nul', 'CON', 'com1', 'lpt9', 'é', 'a*b', 'a?b', 'a%2e', '~', 'x'.repeat(65), null, undefined, 5, ['a']];

test('assertSafeName accepts plain single segments', () => {
  for (const n of ['a', 't5425-shot-03', 'Final_save', '0', 'x'.repeat(64)]) assert.equal(assertSafeName(n), n);
});

test('assertSafeName rejects traversal, separators, spaces, dots, devices and odd chars', () => {
  for (const n of BAD) assert.throws(() => assertSafeName(n), /name must match/, JSON.stringify(n));
});

test('safeOutputPath keeps files directly in their kind folder', () => {
  const root = join(tmpdir(), 'tw-mcp-guard-root');
  assert.equal(safeOutputPath(root, 'shots', 'a').file, join(root, 'shots', 'a.png'));
  assert.equal(safeOutputPath(root, 'saves', 'b').file, join(root, 'saves', 'b.save'));
  for (const n of BAD) assert.throws(() => safeOutputPath(root, 'shots', n));
  for (const k of ['..', 'logs', '__proto__', 'constructor', 'shots/..']) assert.throws(() => safeOutputPath(root, k, 'a'), /unknown output kind/);
});

test('writeSafeOutput writes once, never overwrites, and refuses a linked-away folder', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'tw-mcp-guard-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = writeSafeOutput(root, 'saves', 'one', Buffer.from('abc'));
  assert.equal(file, join(root, 'saves', 'one.save'));
  assert.equal(readFileSync(file, 'utf8'), 'abc');
  assert.throws(() => writeSafeOutput(root, 'saves', 'one', Buffer.from('zzz')), /already exists/);
  assert.equal(readFileSync(file, 'utf8'), 'abc');

  const elsewhere = mkdtempSync(join(tmpdir(), 'tw-mcp-guard-away-'));
  t.after(() => rmSync(elsewhere, { recursive: true, force: true }));
  try { symlinkSync(elsewhere, join(root, 'shots'), 'junction'); } catch { return t.skip('cannot create a link here'); }
  assert.throws(() => writeSafeOutput(root, 'shots', 'x', Buffer.from('p')), /outside the claude-play folder/);
});

test('save export stays blocked as a clickable control', () => {
  assert.throws(() => assertSafeControl('Export save'));
  assert.throws(() => assertSafeControl('Saved games'));
});
