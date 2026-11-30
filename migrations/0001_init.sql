-- SignBridge shared sample library. D1 (SQLite).
-- Frames are stored as a JSON array of 63- or 126-number frames.
create table if not exists samples (
  id text primary key,
  label text not null,
  frames text not null,
  frame_count integer not null,
  updated_at integer not null,
  created_at integer not null
);

create index if not exists samples_updated_at on samples (updated_at desc);
