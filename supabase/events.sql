-- Supabase > SQL Editor'a yapıştırıp çalıştır.
create table if not exists public.events (
  event_id     uuid primary key,          -- çift kayıt engellenir
  player_id    uuid   not null,
  session_id   uuid   not null,
  attempt_id   uuid   not null,           -- her bölüm denemesi
  timestamp    bigint not null,           -- milisaniye
  event        text   not null check (event in
                 ('level_start','death','jump','powerup','level_complete','game_complete')),
  level        int    not null,
  x            int,
  y            int,
  difficulty   real   not null,
  reaction_ms  int,
  experience   text   check (experience in ('hic','biraz','cok')),
  device       text   check (device in ('klavye','dokunmatik')),
  ab_group     text   check (ab_group in ('acik','kapali')),
  game_version text   not null
);

-- Oyun (anon anahtar) yalnızca satır ekleyebilir; okuyamaz, değiştiremez, silemez.
alter table public.events enable row level security;
revoke all on public.events from anon;
grant insert on public.events to anon;

drop policy if exists "oyun ekleyebilir" on public.events;
create policy "oyun ekleyebilir" on public.events for insert to anon with check (true);
