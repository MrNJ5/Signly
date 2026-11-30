import { json, getCookie, createSessionToken, sessionCookieHeader } from '../../_lib.js';

// GET /api/auth/google/callback - verifies state, exchanges auth code, upserts D1 user, sets HttpOnly session cookie.
export async function onRequestGet({ request, env }) {
  if (!env.GOOGLE_CLIENT_ID || !env.GOOGLE_CLIENT_SECRET) {
    return json({ ok: false, error: 'Google OAuth is not configured on this server.' }, 501);
  }

  const url = new URL(request.url);
  const code = url.searchParams.get('code') || '';
  const state = url.searchParams.get('state') || '';
  const expectedState = getCookie(request, 'sb_oauth_state');

  if (!code || !state || !expectedState || state !== expectedState) {
    return json({ ok: false, error: 'Invalid or expired OAuth state.' }, 400);
  }

  const redirectUri = `${url.origin}/api/auth/google/callback`;
  const tokenRes = await fetch('https://oauth2.googleapis.com/token', {
    method: 'POST',
    headers: { 'content-type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({
      code,
      client_id: env.GOOGLE_CLIENT_ID,
      client_secret: env.GOOGLE_CLIENT_SECRET,
      redirect_uri: redirectUri,
      grant_type: 'authorization_code'
    })
  });
  if (!tokenRes.ok) {
    return json({ ok: false, error: 'Google token exchange failed.' }, 502);
  }
  const tokens = await tokenRes.json();
  const userRes = await fetch('https://openidconnect.googleapis.com/v1/userinfo', {
    headers: { authorization: `Bearer ${tokens.access_token}` }
  });
  if (!userRes.ok) {
    return json({ ok: false, error: 'Failed to load Google profile.' }, 502);
  }
  const profile = await userRes.json();
  const email = String(profile.email || '').trim().toLowerCase();
  const name = String(profile.name || email.split('@')[0] || 'User').trim().slice(0, 50);
  if (!email) return json({ ok: false, error: 'Google account has no email.' }, 400);

  let uid = crypto.randomUUID();
  let role = 'User';
  if (env.DB) {
    const existing = await env.DB.prepare('select id, role from users where email = ?').bind(email).first();
    if (existing) {
      uid = existing.id;
      role = existing.role || 'User';
    } else {
      await env.DB.prepare(
        'insert into users (id, name, email, password_hash, role, provider, created_at) values (?, ?, ?, ?, ?, ?, ?)'
      )
        .bind(uid, name, email, '', role, 'google', Date.now())
        .run();
    }
  }

  const sessionToken = await createSessionToken(env, { uid, name, email, role });
  const headers = new Headers({ location: `${url.origin}/`, 'cache-control': 'no-store' });
  headers.append('set-cookie', sessionCookieHeader(sessionToken, request));
  headers.append('set-cookie', 'sb_oauth_state=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0');
  return new Response(null, { status: 302, headers });
}
