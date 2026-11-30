import { json, hashPassword, createSessionToken, sessionCookieHeader } from './_lib.js';

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

// POST /api/register - creates a new user account in D1 with PBKDF2-SHA256 password hashing.
export async function onRequestPost({ request, env }) {
  if (!env.DB) {
    return json({ ok: false, error: 'Database is not configured on this server.' }, 503);
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return json({ ok: false, error: 'Invalid request' }, 400);
  }

  const name = String(body?.name || '').trim().slice(0, 50);
  const email = String(body?.email || '').trim().toLowerCase().slice(0, 120);
  const password = String(body?.password || '');

  if (name.length < 2) return json({ ok: false, error: 'Enter your name (at least 2 characters).' }, 400);
  if (!EMAIL_RE.test(email)) return json({ ok: false, error: 'Enter a valid email address.' }, 400);
  if (password.length < 8 || password.length > 128) {
    return json({ ok: false, error: 'Password must be 8 to 128 characters.' }, 400);
  }

  const existing = await env.DB.prepare('select id from users where email = ?').bind(email).first();
  if (existing) {
    return json({ ok: false, error: 'An account with this email already exists.' }, 409);
  }

  const id = crypto.randomUUID();
  const passwordHash = await hashPassword(password);
  await env.DB.prepare(
    'insert into users (id, name, email, password_hash, role, provider, created_at) values (?, ?, ?, ?, ?, ?, ?)'
  )
    .bind(id, name, email, passwordHash, 'User', 'local', Date.now())
    .run();

  const claims = { uid: id, name, email, role: 'User' };
  const token = await createSessionToken(env, claims);
  return json({ ok: true, user: { name, email, role: 'User' } }, 201, {
    'set-cookie': sessionCookieHeader(token, request)
  });
}
