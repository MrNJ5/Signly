import test from 'node:test';
import assert from 'node:assert/strict';
import { validateSample, isAdmin, validId, createSessionToken, verifySessionToken, hashPassword, verifyPassword, SESSION_COOKIE } from '../functions/api/_lib.js';
import { onRequestPost as loginPost, onRequestGet as loginGet } from '../functions/api/login.js';
import { onRequestPost as logoutPost } from '../functions/api/logout.js';
import { onRequestPost as registerPost } from '../functions/api/register.js';
import { onRequestGet as googleAuthGet } from '../functions/api/auth/google.js';
import { onRequestGet as appleAuthGet } from '../functions/api/auth/apple.js';
import { onRequestGet as googleCallbackGet } from '../functions/api/auth/google/callback.js';
import { onRequestPost as appleCallbackPost } from '../functions/api/auth/apple/callback.js';

const frame = new Array(126).fill(0.1);
const good = { id: 'abc-12345-xyz', label: 'Hello', frames: [frame], updatedAt: 1 };
const withFrames = (n) => ({ ...good, frames: Array.from({ length: n }, () => frame) });

test('accepts a well formed sample', () => {
  const { sample, error } = validateSample(withFrames(10));
  assert.equal(error, undefined);
  assert.equal(sample.label, 'Hello');
  assert.equal(sample.frames.length, 10);
});

test('rejects bad ids and labels', () => {
  assert.ok(validateSample({ ...withFrames(10), id: 'short' }).error);
  assert.ok(validateSample({ ...withFrames(10), id: 'bad id with spaces' }).error);
  assert.ok(validateSample({ ...withFrames(10), label: '   ' }).error);
  assert.equal(validId(42), false);
});

test('enforces frame count and frame size', () => {
  assert.ok(validateSample(withFrames(7)).error);
  assert.ok(validateSample(withFrames(3001)).error);
  assert.ok(validateSample({ ...withFrames(10), frames: [[1, 2, 3]] }).error);
  assert.ok(validateSample({ ...withFrames(10), frames: [new Array(126).fill('x')] }).error);
  assert.ok(validateSample({ ...withFrames(10), frames: [new Array(126).fill(NaN)] }).error);
});

test('rejects oversized samples', () => {
  const { error } = validateSample(withFrames(3000));
  assert.match(error, /too large/i);
});

test('trims labels to 40 characters', () => {
  const { sample } = validateSample({ ...withFrames(8), label: 'x'.repeat(80) });
  assert.equal(sample.label.length, 40);
});

test('admin check requires both username and password', async () => {
  const env = { ADMIN_USER: 'Signbridge', ADMIN_PASS: '12345678' };
  const request = (user, pass) => new Request('https://example.com/api/login', {
    method: 'POST', headers: user ? { 'x-admin-user': user, 'x-admin-pass': pass } : {}
  });
  assert.equal(await isAdmin(request('Signbridge', '12345678'), env), true);
  assert.equal(await isAdmin(request('Signbridge', 'wrong'), env), false);
  assert.equal(await isAdmin(request('wrong', '12345678'), env), false);
  assert.equal(await isAdmin(request('', ''), env), false);
  assert.equal(await isAdmin(request('Signbridge', '12345678'), {}), false);
});

test('signed session cookie authenticates and expires properly', async () => {
  const env = { ADMIN_USER: 'Signbridge', ADMIN_PASS: '12345678' };
  const token = await createSessionToken(env);
  assert.equal(await verifySessionToken(token, env), true);
  assert.equal(await verifySessionToken('tampered.token', env), false);
  assert.equal(await verifySessionToken(token, env, Date.now() + 25 * 60 * 60 * 1000), false);

  const req = new Request('https://example.com/api/samples', {
    headers: { cookie: `${SESSION_COOKIE}=${token}` }
  });
  assert.equal(await isAdmin(req, env), true);
});

test('login sets HttpOnly cookie and logout clears it', async () => {
  const env = { ADMIN_USER: 'Signbridge', ADMIN_PASS: '12345678' };
  const res = await loginPost({
    request: new Request('https://example.com/api/login', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ user: 'Signbridge', pass: '12345678' })
    }),
    env
  });
  assert.equal(res.status, 200);
  const setCookie = res.headers.get('set-cookie') || '';
  assert.match(setCookie, /sb_session=/);
  assert.match(setCookie, /HttpOnly/);
  assert.match(setCookie, /SameSite=Strict/);
  assert.match(setCookie, /Secure/);

  const cookiePair = setCookie.split(';')[0];
  const sessionCheck = await loginGet({
    request: new Request('https://example.com/api/login', { headers: { cookie: cookiePair } }),
    env
  });
  assert.deepEqual(await sessionCheck.json(), {
    ok: true,
    role: 'Admin',
    user: { name: 'Admin', email: '', role: 'Admin' },
    providers: { google: false, apple: false }
  });

  const out = await logoutPost({ request: new Request('https://example.com/api/logout', { method: 'POST' }) });
  assert.match(out.headers.get('set-cookie') || '', /Max-Age=0/);
});

test('PBKDF2 password hashing verifies matching password and rejects wrong password', async () => {
  const hash = await hashPassword('StrongPass123!');
  assert.match(hash, /^pbkdf2\$/);
  assert.equal(await verifyPassword('StrongPass123!', hash), true);
  assert.equal(await verifyPassword('WrongPass', hash), false);
});

test('register validates input and rejects unconfigured DB cleanly', async () => {
  const noDb = await registerPost({
    request: new Request('https://example.com/api/register', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ name: 'Asha', email: 'asha@example.com', password: 'password123' })
    }),
    env: {}
  });
  assert.equal(noDb.status, 503);
});

test('oauth endpoints return 501 when unconfigured and 302 when configured', async () => {
  const unconfG = await googleAuthGet({ request: new Request('https://example.com/api/auth/google'), env: {} });
  assert.equal(unconfG.status, 501);
  const unconfA = await appleAuthGet({ request: new Request('https://example.com/api/auth/apple'), env: {} });
  assert.equal(unconfA.status, 501);

  const confG = await googleAuthGet({
    request: new Request('https://example.com/api/auth/google'),
    env: { GOOGLE_CLIENT_ID: 'gid-123' }
  });
  assert.equal(confG.status, 302);
  assert.match(confG.headers.get('location') || '', /accounts\.google\.com/);

  const cbNoSecret = await googleCallbackGet({
    request: new Request('https://example.com/api/auth/google/callback?code=abc&state=123'),
    env: {}
  });
  assert.equal(cbNoSecret.status, 501);

  const cbBadState = await googleCallbackGet({
    request: new Request('https://example.com/api/auth/google/callback?code=abc&state=bad', {
      headers: { cookie: 'sb_oauth_state=expected' }
    }),
    env: { GOOGLE_CLIENT_ID: 'gid', GOOGLE_CLIENT_SECRET: 'gsec' }
  });
  assert.equal(cbBadState.status, 400);

  const appleCbNoSecret = await appleCallbackPost({
    request: new Request('https://example.com/api/auth/apple/callback', { method: 'POST' }),
    env: {}
  });
  assert.equal(appleCbNoSecret.status, 501);
});
