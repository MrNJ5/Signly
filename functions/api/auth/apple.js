import { json } from '../_lib.js';

// GET /api/auth/apple - redirects to Sign in with Apple when APPLE_CLIENT_ID is configured.
export async function onRequestGet({ request, env }) {
  if (!env.APPLE_CLIENT_ID) {
    return json(
      { ok: false, error: 'Apple ID sign-in is not configured on this server (missing APPLE_CLIENT_ID).' },
      501
    );
  }
  const origin = new URL(request.url).origin;
  const redirectUri = `${origin}/api/auth/apple/callback`;
  const state = crypto.randomUUID();
  const params = new URLSearchParams({
    client_id: env.APPLE_CLIENT_ID,
    redirect_uri: redirectUri,
    response_type: 'code',
    response_mode: 'form_post',
    scope: 'name email',
    state
  });
  const secure = origin.startsWith('https://') ? '; Secure' : '';
  return new Response(null, {
    status: 302,
    headers: {
      location: `https://appleid.apple.com/auth/authorize?${params.toString()}`,
      'set-cookie': `sb_oauth_state=${state}; Path=/; HttpOnly; SameSite=Lax; Max-Age=600${secure}`,
      'cache-control': 'no-store'
    }
  });
}
