// Daily rivals refresh: the league feed, every manager's squad (clause ticks,
// points per gameweek) and the user's own balance, POSTed to receiver.py in one
// go. ~30 light requests + one per manager per gameweek for lineups (~130, ~2 min). Imported by `uv run flive-rivals-import <path>`.
//
// With the user's OK (it reads THEIR logged-in Mister account):
//   1. python3 -I scripts/mister/receiver.py data/imports/feed/daily_<YYYY-MM-DD_HHMM>.json
//   2. On any mister.mundodeportivo.com tab, run this file (it returns when done).
//   3. uv run flive-rivals-import data/imports/feed/daily_<...>.json
//
// The feed only keeps ~a month, so a daily run is what makes payments, rankings
// and clause drops permanent; two squad snapshots in a row turn a clause raise
// into an exact cost (ticks up x purchase price / 5).

const sleep = ms => new Promise(r => setTimeout(r, ms));
const post = (url, data) => new Promise(res => $.ajax({url, type: 'POST', data, timeout: 20000,
  success: x => { try { res(typeof x === 'string' ? JSON.parse(x) : x); } catch (e) { res({err: 'parse'}); } },
  error: (x, s) => res({err: s})}));

// 1. Feed: every page until empty.
const feed = [];
for (let off = 0; off < 2000; off += 20) {
  const r = await post('ajax/feed', {end: 'false', loading: 'true', offset: off, cardsPerPage: 20});
  const d = r && r.data ? Object.values(r.data) : [];
  if (!d.length) break;
  feed.push(...d.map(c => ({id: c.id, created: c.created, category: c.category, data: c.data, text: c.text})));
  await sleep(600);
}

// 2. Managers: every id in the feed's rankings and transfers (the page's own
//    links miss anyone not on its first screen), then each squad.
const idSet = new Set();
for (const c of feed) {
  if (c.category === 'gameweek_end') c.data.ranking.ranking.positions.forEach(p => idSet.add(String(p.idUc)));
  if (c.category === 'transfer') (Array.isArray(c.data) ? c.data : [c.data]).forEach(t => {
    [t.id_uc_from, t.id_uc_to].forEach(u => { if (u) idSet.add(String(u)); }); });
}
const ids = [...idSet];
const users = {};
for (const id of ids) {
  const r = await post('/ajax/sw/users', {post: 'users', id});
  if (r.data) users[id] = {name: r.data.userInfo?.name, gws: r.data.userGameWeeks,
    team_now: (r.data.team_now || []).map(t => ({id: t.id, name: t.name, value: t.value, clause: t.clause,
      created: t.created, transfer_origin: t.transfer_origin})),
    value: r.data.value, season: r.data.season};
  await sleep(800);
}

// 2b. Every manager's XI per gameweek (what the Table → Gameweek → manager view
//     shows): the lost-transfer estimator uses it to find stints the 5-transfer
//     cap hid. Only `xi` is history; Mister's bench there is today's squad.
const lineups = {};
const gwIds = Object.keys(Object.values(users)[0]?.gws || {}).map(Number).sort((a, b) => a - b);
for (const id of ids) {
  lineups[id] = {};
  for (const gw of gwIds) {
    // Same request the page makes; slug as in the profile URL (users/<id>/<slug>).
    const slug = (users[id]?.name || '').normalize('NFD').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+/, '');
    const r = await post('/ajax/sw/users', {post: 'users', id, slug, qs: 'gw=' + gw, comments: 0});
    const xi = [];
    for (const row of Object.values(r.data?.lineup?.positions || {})) for (const p of Object.values(row))
      xi.push({id: p.id, name: p.name, position: p.position, id_team: p.id_team, points: p.points, captain: p.captain});
    lineups[id][gw] = {name: r.data?.userInfo?.name, xi};
    await sleep(700);
  }
}

// 3. The user's own balance, off /team ("Current balance 17,930,331").
const team = new DOMParser().parseFromString(await (await fetch('/team')).text(), 'text/html');
const balItem = [...team.querySelectorAll('.item')].find(e => /current balance/i.test(e.textContent));
const balance = balItem ? +balItem.textContent.replace(/current balance/i, '').replace(/[^\d-]/g, '') : null;

const body = JSON.stringify({captured_at: new Date().toISOString(), feed, users, lineups, balance});
const resp = await fetch('http://127.0.0.1:8765/', {method: 'POST', headers: {'Content-Type': 'text/plain'},
  body, targetAddressSpace: 'loopback'});
(await resp.text()) + ` feed=${feed.length} managers=${Object.keys(users).length} balance=${balance}`;
