import { json, getSession, verifyCredentials, verifyPassword, createSessionToken, sessionCookieHeader } from './_lib.js';

const attempts = new Map();
const MAX_ATTEMPTS = 5;
const WINDOW_MS = 15 * 60 * 1000;

function clientKey(request) {
  return request.headers.get('cf-connecting-ip') || request.headers.get('x-forwarded-for') || 'local';
}

function isRateLimited(key, now = Date.now()) {
  const entry = attempts.get(key);
  if (!entry || now > entry.resetAt) return false;
  return entry.count >= MAX_ATTEMPTS;
}

function recordFailure(key, now = Date.now()) {
  const entry = attempts.get(key);
  if (!entry || now > entry.resetAt) {
    attempts.set(key, { count: 1, resetAt: now + WINDOW_MS });
  } else {
    entry.count++;
  }
}

// GET /api/login - returns active session metadata without leaking credentials or hashes.
export async function onRequestGet({ request, env }) {
  const session = await getSession(request, env);
  return json({
    ok: Boolean(session),
    role: session?.role || 'Guest',
    user: session ? { name: session.name, email: session.email || '', role: session.role } : null,
    providers: {
      google: Boolean(env.GOOGLE_CLIENT_ID),
      apple: Boolean(env.APPLE_CLIENT_ID)
    }
  });
}

// POST /api/login - authenticates admin or registered D1 user and sets signed HttpOnly cookie.
export async function onRequestPost({ request, env }) {
  const key = clientKey(request);
  if (isRateLimited(key)) {
    return json({ ok: false, error: 'Too many login attempts. Try again in 15 minutes.' }, 429);
  }

  let identifier = request.headers.get('x-admin-user') || '';
  let pass = request.headers.get('x-admin-pass') || '';
  if (!identifier && !pass) {
    try {
      const body = await request.json();
      identifier = String(body?.user || body?.email || '').trim();
      pass = String(body?.pass || body?.password || '');
    } catch {
      return json({ ok: false, error: 'Invalid request' }, 400);
    }
  }

  // 1. Check Admin credentials first
  if (await verifyCredentials(identifier, pass, env)) {
    attempts.delete(key);
    const claims = { role: 'Admin', name: 'Admin' };
    const token = await createSessionToken(env, claims);
    return json({ ok: true, user: claims }, 200, { 'set-cookie': sessionCookieHeader(token, request) });
  }

  // 2. Check registered D1 user by email
  if (env.DB && identifier.includes('@')) {
    try {
      const row = await env.DB.prepare('select id, name, email, password_hash, role from users where email = ?')
        .bind(identifier.toLowerCase())
        .first();
      if (row && (await verifyPassword(pass, row.password_hash))) {
        attempts.delete(key);
        const claims = { uid: row.id, name: row.name, email: row.email, role: row.role || 'User' };
        const token = await createSessionToken(env, claims);
        return json({ ok: true, user: { name: claims.name, email: claims.email, role: claims.role } }, 200, {
          'set-cookie': sessionCookieHeader(token, request)
        });
      }
    } catch {
      // Fall through to 401 if users table is not migrated yet
    }
  }

  recordFailure(key);
  return json({ ok: false, error: 'Invalid credentials' }, 401);
}
