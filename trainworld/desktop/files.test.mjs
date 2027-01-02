// node --test trainworld/desktop/files.test.mjs
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, beforeEach, test } from 'node:test';
import files from './files.cjs';

const { INNER, PAGE, answers, isPage, mayAsk, opensOutside } = files;
test('the exact release address is allowed directly and refused by the file proxy', async () => {
  assert.ok(mayAsk(files.DESKTOP));
  assert.ok(!mayAsk(files.DESKTOP + '?version=1'));
  assert.equal((await get(INNER + files.DESKTOP.slice(8))).status, 404);
});

test('only a complete release list can announce an update', () => {
  const d = { version: '0.10', dataVersion: 'v0.6', files: [{ url: 'https://example.org/a.zip', size: 1, sha256: 'a'.repeat(64) }] };
  assert.ok(files.isNewer(files.latest({ downloads: [d] }), '0.9'));
  for (const v of ['0.9', '0.9.0', '0.8', 'broken', undefined]) assert.ok(!files.isNewer(v, '0.9'));
  for (const bad of [null, {}, { downloads: [d, {}] }, { downloads: [{ ...d, files: [] }] }]) assert.equal(files.latest(bad), undefined);
});

const root = mkdtempSync(join(tmpdir(), 'tw-desktop-'));
after(() => rmSync(root, { recursive: true, force: true }));
const put = (at, text) => { mkdirSync(join(root, at, '..'), { recursive: true }); writeFileSync(join(root, at), text); };
put('secret.txt', 'secret');
put('dist/index.html', '<!doctype html>\n<html>\n  <head>\n    <title>t</title>\n  </head></html>');
put('dist/assets/a b.js', '0123456789');
put('dist/empty.json', '');
put('files/data.anita.garden/terrain/1.bin', 'kept on disk');
put('files/secret.bin', 'beside the hosts');

let asked, web;
beforeEach(() => { asked = []; web = () => new Response('from the web'); });
const answer = answers({ dist: join(root, 'dist'), files: join(root, 'files'), fetchWeb: async (url, init) => { asked.push([url, init]); return web(url, init); } });
const get = (address, headers = {}, method = 'GET') => answer(new Request(address, { headers, method }));

test('the page comes with the setting for its files, at / and with a query', async () => {
  for (const at of [PAGE, PAGE + 'index.html', PAGE + '?continue=1']) {
    const r = await get(at);
    assert.equal(r.headers.get('content-type'), 'text/html; charset=utf-8');
    assert.match(await r.text(), /<head>\n {4}<meta name="tw-files" content="app:\/\/trainsworld\/net\/">\n/);
  }
});

test('its own files, whole and in part', async () => {
  const whole = await get(PAGE + 'assets/a%20b.js');
  assert.deepEqual([whole.status, whole.headers.get('content-type'), whole.headers.get('content-length'), await whole.text()], [200, 'text/javascript', '10', '0123456789']);
  for (const [range, text, said] of [['bytes=2-4', '234', 'bytes 2-4/10'], ['bytes=7-', '789', 'bytes 7-9/10'], ['bytes=8-99', '89', 'bytes 8-9/10'], ['bytes=-3', '789', 'bytes 7-9/10']]) {
    const r = await get(PAGE + 'assets/a%20b.js', { range });
    assert.deepEqual([r.status, r.headers.get('content-range'), await r.text()], [206, said, text], range);
  }
  assert.equal((await get(PAGE + 'assets/a%20b.js', { range: 'bytes=10-' })).status, 416);
  const empty = await get(PAGE + 'empty.json');
  assert.deepEqual([empty.status, await empty.text()], [200, '']);
  const head = await get(PAGE + 'assets/a%20b.js', {}, 'HEAD');
  assert.deepEqual([head.headers.get('content-length'), await head.text()], ['10', '']);
});

test('a missing file, a folder, a path that climbs out and another address are not found', async () => {
  for (const at of [PAGE + 'nope.js', PAGE + 'assets', PAGE + '..%2Fsecret.txt', PAGE + '..%5Csecret.txt', PAGE + 'assets/%2e%2e/%2e%2e/secret.txt', PAGE + '%E0%A4%A', PAGE + 'a%00',
    INNER + 'data.anita.garden/..%2Fsecret.bin', INNER + 'data.anita.garden/..%2F..%2Fsecret.txt', 'app://other/index.html']) {
    assert.equal((await get(at)).status, 404, at);
  }
  assert.equal((await get(PAGE, {}, 'POST')).status, 404);
  assert.deepEqual(asked, []);
});

test('a web file comes from disk if it is there, else from the web', async () => {
  const kept = await get(INNER + 'data.anita.garden/terrain/1.bin', { range: 'bytes=0-3' });
  assert.deepEqual([kept.status, await kept.text(), asked.length], [206, 'kept', 0]);
  const far = await get(INNER + 'data.anita.garden/terrain/2.bin?v=3', { range: 'bytes=0-3' });
  assert.equal(await far.text(), 'from the web');
  assert.equal(asked[0][0], 'https://data.anita.garden/terrain/2.bin?v=3');
  assert.deepEqual(asked[0][1].headers, { range: 'bytes=0-3' });
  assert.equal(asked[0][1].redirect, 'error');
});

test('every layer has its address, and no other host is fetched', async () => {
  for (const at of ['tiles.openfreemap.org/planet', 's3.amazonaws.com/elevation-tiles-prod/terrarium/1/0/0.png', 'data.anita.garden/noritetsu/regions.json',
    'tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/g/1/0/0.jpg', 'cyberjapandata.gsi.go.jp/xyz/seamlessphoto/2/3/1.jpg', 'basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/1/0/0']) {
    assert.equal(await (await get(INNER + at)).text(), 'from the web', at);
    assert.equal(asked.pop()[0], 'https://' + at);
  }
  for (const at of ['example.org/a', 's3.amazonaws.com/another-bucket/a.js', 'data.anita.garden.example.org/a', 'data.anita.garden:81/a', 'me@data.anita.garden/a', '']) {
    assert.equal((await get(INNER + at)).status, 404, at);
  }
  assert.deepEqual(asked, []);
});

test('a web answer keeps its status and loses what described its packed body; a failed one fails', async () => {
  web = () => new Response('unpacked', { status: 206, headers: { 'content-encoding': 'gzip', 'content-length': '3', 'content-range': 'bytes 0-7/9', 'content-type': 'image/png' } });
  const r = await get(INNER + 'data.anita.garden/x');
  assert.deepEqual([r.status, Object.fromEntries(r.headers), await r.text()], [206, { 'content-range': 'bytes 0-7/9', 'content-type': 'image/png' }, 'unpacked']);
  web = () => new Response(null, { status: 204 });
  assert.equal((await get(INNER + 'data.anita.garden/x')).status, 204);
  web = () => { throw new TypeError('no connection'); };
  assert.equal((await get(INNER + 'data.anita.garden/x')).type, 'error');
});

test('what the page may ask for, where the window may go, and which links go out', () => {
  for (const at of [PAGE, INNER + 'x', 'blob:app://trainsworld/1', 'data:,x', 'https://tiles.openfreemap.org/planet', 'https://data.anita.garden/a']) assert.ok(mayAsk(at), at);
  for (const at of ['file:///C:/x', 'app://other/', 'https://market.anita.garden/x', 'http://data.anita.garden/a', 'https://accounts.google.com/gsi/client', 'wss://data.anita.garden/', 'x']) assert.ok(!mayAsk(at), at);
  for (const [at, yes] of [[PAGE + '?slot=1', true], [PAGE + 'privacy.html', true], [INNER + 'data.anita.garden/a.html', false], ['https://anita.garden/', false], ['file:///C:/x', false]]) assert.equal(isPage(at), yes, at);
  for (const [at, yes] of [['https://ko-fi.com/anitamaps', true], ['http://example.org/', true], ['file:///C:/x', false], ['ms-settings:', false], ['javascript:1', false], [PAGE, false]]) assert.equal(opensOutside(at), yes, at);
});
