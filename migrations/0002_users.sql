-- SignBridge registered user accounts. D1 (SQLite).
create table if not exists users (
  id text primary key,
  name text not null,
  email text not null unique,
  password_hash text not null,
  role text not null default 'User',
  provider text not null default 'local',
  created_at integer not null
);

create index if not exists users_email_idx on users (email);
