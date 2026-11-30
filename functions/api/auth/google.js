import { json } from '../_lib.js';

// GET /api/auth/google - redirects to Google OAuth 2.0 when GOOGLE_CLIENT_ID is configured.
export async function onRequestGet({ request, env }) {
  if (!env.GOOGLE_CLIENT_ID) {
    return json(
      { ok: false, error: 'Google sign-in is not configured on this server (missing GOOGLE_CLIENT_ID).' },
      501
    );
  }
  const origin = new URL(request.url).origin;
  const redirectUri = `${origin}/api/auth/google/callback`;
  const state = crypto.randomUUID();
  const params = new URLSearchParams({
    client_id: env.GOOGLE_CLIENT_ID,
    redirect_uri: redirectUri,
    response_type: 'code',
    scope: 'openid email profile',
    prompt: 'select_account',
    state
  });
  const secure = origin.startsWith('https://') ? '; Secure' : '';
  return new Response(null, {
    status: 302,
    headers: {
      location: `https://accounts.google.com/o/oauth2/v2/auth?${params.toString()}`,
      'set-cookie': `sb_oauth_state=${state}; Path=/; HttpOnly; SameSite=Lax; Max-Age=600${secure}`,
      'cache-control': 'no-store'
    }
  });
}
