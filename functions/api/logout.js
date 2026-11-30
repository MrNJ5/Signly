import { json, sessionCookieHeader } from './_lib.js';

// POST /api/logout - clears the HttpOnly session cookie.
export async function onRequestPost({ request }) {
  return json({ ok: true }, 200, { 'set-cookie': sessionCookieHeader('', request, 0) });
}
