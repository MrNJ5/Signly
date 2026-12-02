// Shared helpers for Pages Functions. Files starting with "_" are not routed.

const MAX_FRAMES = 3000;
const MAX_BODY_BYTES = 600 * 1024;
const ID_PATTERN = /^[A-Za-z0-9_-]{8,64}$/;
export const SESSION_COOKIE = 'sb_session';
const SESSION_TTL_MS = 24 * 60 * 60 * 1000;

export function json(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
      ...extraHeaders
    }
  });
}

async function digest(value) {
  return new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value)));
}

function constantTimeEqual(a, b) {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

function toBase64Url(bytes) {
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(str) {
  const pad = str.length % 4 === 0 ? '' : '='.repeat(4 - (str.length % 4));
  const bin = atob(str.replace(/-/g, '+').replace(/_/g, '/') + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function getHmacKey(env) {
  const secret = env.SESSION_SECRET || `${env.ADMIN_USER || ''}:${env.ADMIN_PASS || ''}`;
  const raw = await digest(`signbridge-session-v1:${secret}`);
  return crypto.subtle.importKey('raw', raw, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign', 'verify']);
}

function toHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

function fromHex(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

export async function hashPassword(password) {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(password), 'PBKDF2', false, ['deriveBits']);
  const bits = new Uint8Array(await crypto.subtle.deriveBits({ name: 'PBKDF2', salt, iterations: 100000, hash: 'SHA-256' }, key, 256));
  return `pbkdf2$${toHex(salt)}$${toHex(bits)}`;
}

export async function verifyPassword(password, stored) {
  if (typeof stored !== 'string' || !stored.startsWith('pbkdf2$')) return false;
  const parts = stored.split('$');
  if (parts.length !== 3) return false;
  try {
    const salt = fromHex(parts[1]);
    const expected = fromHex(parts[2]);
    const key = await crypto.subtle.importKey('raw', new TextEncoder().encode(password), 'PBKDF2', false, ['deriveBits']);
    const actual = new Uint8Array(await crypto.subtle.deriveBits({ name: 'PBKDF2', salt, iterations: 100000, hash: 'SHA-256' }, key, 256));
    return constantTimeEqual(actual, expected);
  } catch {
    return false;
  }
}

export async function verifyCredentials(user, pass, env) {
  if (!user || !pass || !env.ADMIN_USER || !env.ADMIN_PASS) return false;
  const [u1, u2, p1, p2] = await Promise.all([
    digest(user), digest(env.ADMIN_USER), digest(pass), digest(env.ADMIN_PASS)
  ]);
  return constantTimeEqual(u1, u2) && constantTimeEqual(p1, p2);
}

export async function createSessionToken(env, claims = { role: 'Admin', name: 'Admin' }, now = Date.now()) {
  const data = { ...claims, exp: now + SESSION_TTL_MS };
  const payload = toBase64Url(new TextEncoder().encode(JSON.stringify(data)));
  const key = await getHmacKey(env);
  const sig = new Uint8Array(await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(payload)));
  return `${payload}.${toBase64Url(sig)}`;
}

export async function readSessionToken(token, env, now = Date.now()) {
  if (typeof token !== 'string' || (!env.ADMIN_PASS && !env.SESSION_SECRET)) return null;
  const dot = token.indexOf('.');
  if (dot <= 0) return null;
  const payload = token.slice(0, dot);
  const sigPart = token.slice(dot + 1);
  try {
    const key = await getHmacKey(env);
    const sig = fromBase64Url(sigPart);
    const valid = await crypto.subtle.verify('HMAC', key, sig, new TextEncoder().encode(payload));
    if (!valid) return null;
    const raw = new TextDecoder().decode(fromBase64Url(payload));
    // Backward-compatible with numeric-only expiry payloads
    if (/^\d+$/.test(raw)) {
      return Number(raw) > now ? { role: 'Admin', name: 'Admin', exp: Number(raw) } : null;
    }
    const claims = JSON.parse(raw);
    if (!claims || !Number.isFinite(claims.exp) || claims.exp <= now) return null;
    return claims;
  } catch {
    return null;
  }
}

export async function verifySessionToken(token, env, now = Date.now()) {
  return Boolean(await readSessionToken(token, env, now));
}

export async function getSession(request, env) {
  const cookieToken = getCookie(request, SESSION_COOKIE);
  if (cookieToken) {
    const claims = await readSessionToken(cookieToken, env);
    if (claims) return claims;
  }
  const user = request.headers.get('x-admin-user') || '';
  const pass = request.headers.get('x-admin-pass') || '';
  if (await verifyCredentials(user, pass, env)) {
    return { role: 'Admin', name: 'Admin' };
  }
  return null;
}

export function getCookie(request, name) {
  const header = request.headers.get('cookie') || '';
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx < 0) continue;
    if (part.slice(0, idx).trim() === name) return part.slice(idx + 1).trim();
  }
  return '';
}

export function sessionCookieHeader(token, request, maxAge = Math.floor(SESSION_TTL_MS / 1000)) {
  const isHttps = new URL(request.url).protocol === 'https:';
  return `${SESSION_COOKIE}=${token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=${maxAge}${isHttps ? '; Secure' : ''}`;
}

// Check signed HttpOnly session cookie (Admin role required for admin endpoints).
export async function isAdmin(request, env) {
  const session = await getSession(request, env);
  return session?.role === 'Admin';
}

export function validId(id) {
  return typeof id === 'string' && ID_PATTERN.test(id);
}

// Every sample uploaded from the browser is untrusted input.
export function validateSample(body) {
  if (!body || typeof body !== 'object') return { error: 'Invalid sample' };
  if (!validId(body.id)) return { error: 'Invalid sample id' };
  const label = String(body.label || '').trim().slice(0, 40);
  if (!label) return { error: 'A label is required' };

  const frames = body.frames;
  if (!Array.isArray(frames) || frames.length < 8) return { error: 'A sample needs at least 8 frames' };
  if (frames.length > MAX_FRAMES) return { error: 'Too many frames; record a shorter sign' };

  for (const frame of frames) {
    // 196 = holistic calibration frames; 63/126 = older hand-only samples kept for compatibility.
    if (!Array.isArray(frame) || (frame.length !== 63 && frame.length !== 126 && frame.length !== 196)) {
      return { error: 'Each frame must have 63, 126 or 196 values' };
    }
    if (frame.length !== frames[0].length) return { error: 'All frames must have the same size' };
    for (const value of frame) {
      if (typeof value !== 'number' || !Number.isFinite(value)) return { error: 'Invalid landmark value' };
    }
  }

  if (JSON.stringify(frames).length > MAX_BODY_BYTES) {
    return { error: 'Sample is too large; record a shorter sign' };
  }

  return {
    sample: {
      id: body.id,
      label,
      frames,
      updatedAt: Number(body.updatedAt) || Date.now()
    }
  };
}
