import { json, isAdmin, validId, validateSample } from './_lib.js';

// GET /api/samples  - public read of the shared sign library
export async function onRequestGet({ env }) {
  const { results } = await env.DB.prepare(
    'select id, label, frames, updated_at from samples order by updated_at desc limit 1000'
  ).all();

  const samples = (results || []).flatMap((row) => {
    try {
      return [{ id: row.id, label: row.label, frames: JSON.parse(row.frames), updatedAt: row.updated_at }];
    } catch {
      return [];
    }
  });
  return json({ samples });
}

// POST /api/samples - admin only, upsert one sample
export async function onRequestPost({ request, env }) {
  if (!(await isAdmin(request, env))) return json({ error: 'Admin credentials required' }, 401);

  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'Invalid JSON' }, 400);
  }

  const { sample, error } = validateSample(body);
  if (error) return json({ error }, 400);

  await env.DB.prepare(
    `insert into samples (id, label, frames, frame_count, updated_at, created_at)
     values (?, ?, ?, ?, ?, ?)
     on conflict(id) do update set
       label = excluded.label,
       frames = excluded.frames,
       frame_count = excluded.frame_count,
       updated_at = excluded.updated_at`
  )
    .bind(sample.id, sample.label, JSON.stringify(sample.frames), sample.frames.length, sample.updatedAt, Date.now())
    .run();

  return json({ ok: true, id: sample.id });
}

// DELETE /api/samples?id=... - admin only
export async function onRequestDelete({ request, env }) {
  if (!(await isAdmin(request, env))) return json({ error: 'Admin credentials required' }, 401);

  const id = new URL(request.url).searchParams.get('id');
  if (!validId(id)) return json({ error: 'Invalid sample id' }, 400);

  await env.DB.prepare('delete from samples where id = ?').bind(id).run();
  return json({ ok: true });
}
