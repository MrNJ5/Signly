import { json, getCookie, createSessionToken, sessionCookieHeader } from '../../_lib.js';

function base64UrlEncode(input) {
  const bytes = typeof input === 'string' ? new TextEncoder().encode(input) : input;
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function decodeJwtPayload(jwt) {
  const part = String(jwt || '').split('.')[1];
  if (!part) return null;
  const pad = part.length % 4 === 0 ? '' : '='.repeat(4 - (part.length % 4));
  const jsonStr = atob(part.replace(/-/g, '+').replace(/_/g, '/') + pad);
  return JSON.parse(jsonStr);
}

async function createAppleClientSecret(env) {
  const pem = String(env.APPLE_PRIVATE_KEY || '')
    .replace(/-----BEGIN PRIVATE KEY-----/g, '')
    .replace(/-----END PRIVATE KEY-----/g, '')
    .replace(/\s+/g, '');
  const der = Uint8Array.from(atob(pem), (c) => c.charCodeAt(0));
  const key = await crypto.subtle.importKey('pkcs8', der, { name: 'ECDSA', namedCurve: 'P-256' }, false, ['sign']);
  const now = Math.floor(Date.now() / 1000);
  const header = base64UrlEncode(JSON.stringify({ alg: 'ES256', kid: env.APPLE_KEY_ID }));
  const payload = base64UrlEncode(
    JSON.stringify({
      iss: env.APPLE_TEAM_ID,
      iat: now,
      exp: now + 300,
      aud: 'https://appleid.apple.com',
      sub: env.APPLE_CLIENT_ID
    })
  );
  const sig = new Uint8Array(await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, key, new TextEncoder().encode(`${header}.${payload}`)));
  return `${header}.${payload}.${base64UrlEncode(sig)}`;
}

// POST /api/auth/apple/callback - handles Apple's form_post callback, verifies state, upserts D1 user, sets HttpOnly cookie.
export async function onRequestPost({ request, env }) {
  if (!env.APPLE_CLIENT_ID || !env.APPLE_TEAM_ID || !env.APPLE_KEY_ID || !env.APPLE_PRIVATE_KEY) {
    return json({ ok: false, error: 'Apple ID OAuth is not configured on this server.' }, 501);
  }

  const form = await request.formData();
  const code = String(form.get('code') || '');
  const state = String(form.get('state') || '');
  const expectedState = getCookie(request, 'sb_oauth_state');

  if (!code || !state || !expectedState || state !== expectedState) {
    return json({ ok: false, error: 'Invalid or expired OAuth state.' }, 400);
  }

  const url = new URL(request.url);
  const clientSecret = await createAppleClientSecret(env);
  const tokenRes = await fetch('https://appleid.apple.com/auth/token', {
    method: 'POST',
    headers: { 'content-type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      client_id: env.APPLE_CLIENT_ID,
      client_secret: clientSecret,
      code,
      grant_type: 'authorization_code',
      redirect_uri: `${url.origin}/api/auth/apple/callback`
    })
  });
  if (!tokenRes.ok) {
    return json({ ok: false, error: 'Apple token exchange failed.' }, 502);
  }

  const tokens = await tokenRes.json();
  const idClaims = decodeJwtPayload(tokens.id_token);
  const email = String(idClaims?.email || '').trim().toLowerCase();
  if (!email) return json({ ok: false, error: 'Apple ID did not return an email address.' }, 400);

  let name = email.split('@')[0];
  try {
    const userObj = JSON.parse(String(form.get('user') || '{}'));
    const full = [userObj?.name?.firstName, userObj?.name?.lastName].filter(Boolean).join(' ').trim();
    if (full) name = full.slice(0, 50);
  } catch {}

  let uid = crypto.randomUUID();
  let role = 'User';
  if (env.DB) {
    const existing = await env.DB.prepare('select id, name, role from users where email = ?').bind(email).first();
    if (existing) {
      uid = existing.id;
      name = existing.name || name;
      role = existing.role || 'User';
    } else {
      await env.DB.prepare(
        'insert into users (id, name, email, password_hash, role, provider, created_at) values (?, ?, ?, ?, ?, ?, ?)'
      )
        .bind(uid, name, email, '', role, 'apple', Date.now())
        .run();
    }
  }

  const sessionToken = await createSessionToken(env, { uid, name, email, role });
  const headers = new Headers({ location: `${url.origin}/`, 'cache-control': 'no-store' });
  headers.append('set-cookie', sessionCookieHeader(sessionToken, request));
  headers.append('set-cookie', 'sb_oauth_state=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0');
  return new Response(null, { status: 302, headers });
}
