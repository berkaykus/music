-- Abonelikler ve günlük kullanım. Kullanıcı yalnızca kendi satırını okur, hiçbirini yazamaz;
-- yazma işleri sitenin sunucu tarafındaki hizmet anahtarıyla (service_role) yapılır.

create table public.subscriptions (
  user_id uuid primary key references auth.users (id) on delete cascade,
  plan text not null default 'free',
  status text not null check (status in ('active', 'trialing', 'past_due', 'canceled')),
  current_period_end timestamptz,
  event_at timestamptz not null default now()
);

create table public.usage (
  user_id uuid not null references auth.users (id) on delete cascade,
  counter text not null,
  day date not null,
  used integer not null default 0 check (used >= 0),
  primary key (user_id, counter, day)
);

alter table public.subscriptions enable row level security;
alter table public.usage enable row level security;

create policy "kendi aboneligini okur" on public.subscriptions
  for select to authenticated using ((select auth.uid()) = user_id);
create policy "kendi kullanimini okur" on public.usage
  for select to authenticated using ((select auth.uid()) = user_id);

-- Yazma ilkesi bilerek yok. Supabase yeni tablolara geniş yetki verebildiği için ayrıca geri alınır.
revoke all on public.subscriptions, public.usage from anon, authenticated;
grant select on public.subscriptions, public.usage to authenticated;
grant select, insert, update, delete on public.subscriptions, public.usage to service_role;

-- Haktan bir tane düşer; hak kalmadıysa false. Tek komut olduğu için eşzamanlı istekler sınırı aşamaz.
create function public.consume_usage(p_user uuid, p_counter text, p_day date, p_limit integer)
returns boolean language sql set search_path = '' as $$
  with counted as (
    insert into public.usage as u (user_id, counter, day, used)
    select p_user, p_counter, p_day, 1 where p_limit > 0
    on conflict (user_id, counter, day) do update set used = u.used + 1 where u.used < p_limit
    returning 1
  )
  select exists (select 1 from counted);
$$;

-- Ödeme bildirimi. Sırası karışıp sonradan gelen eski olay yeni durumu değiştirmez.
create function public.save_subscription(
  p_user uuid, p_plan text, p_status text, p_period_end timestamptz, p_event_at timestamptz
) returns void language sql set search_path = '' as $$
  insert into public.subscriptions as s (user_id, plan, status, current_period_end, event_at)
  values (p_user, p_plan, p_status, p_period_end, p_event_at)
  on conflict (user_id) do update
    set plan = excluded.plan, status = excluded.status,
        current_period_end = excluded.current_period_end, event_at = excluded.event_at
    where s.event_at <= excluded.event_at;
$$;

revoke execute on function public.consume_usage(uuid, text, date, integer) from public, anon, authenticated;
revoke execute on function public.save_subscription(uuid, text, text, timestamptz, timestamptz)
  from public, anon, authenticated;
grant execute on function public.consume_usage(uuid, text, date, integer) to service_role;
grant execute on function public.save_subscription(uuid, text, text, timestamptz, timestamptz) to service_role;
