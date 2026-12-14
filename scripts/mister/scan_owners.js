// Rivals scan: every player's ownership history + every manager's gameweek
// points, POSTed to scripts/mister/receiver.py. Feeds src/flive/rivals.py.
//
// ONLY with the user's explicit OK each time: ~530 requests on THEIR account
// (one per 0.7 s, ~15-20 min). Needs localStorage.__mister_players (saved by the
// values capture, see capture_values.js / CLAUDE.md).
//   1. python3 -I scripts/mister/receiver.py data/imports/feed/owners_<YYYY-MM-DD>.json
//   2. On any mister.mundodeportivo.com tab, run this file. Poll window.__own.
//   3. Export the feed too (bonuses + Mister's own gameweek ranks):
//      receiver -> data/imports/feed/feed_json_<YYYY-MM-DD>.json, then page
//      POST ajax/feed {offset, cardsPerPage: 20} until empty and post
//      [{id, created, category, data, text}].
//   4. Save the user's real balance (read off /team) with
//      rivals.save_my_balance(cash_m, read_at): it calibrates hidden clause raises.

window.__own = {done: 0, err: 0, running: true};
(async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const post = (url, data) => new Promise(res => $.ajax({url, type: 'POST', data, timeout: 20000,
    success: x => { try { res(typeof x === 'string' ? JSON.parse(x) : x); } catch (e) { res({err: 'parse'}); } },
    error: (x, s) => res({err: s})}));
  const players = JSON.parse(localStorage.getItem('__mister_players') || '[]');
  const owners = [];
  for (const p of players) {
    const r = await post('/ajax/sw/players', {post: 'players', id: p.id, slug: p.slug});
    if (r.err || !r.data) { window.__own.err++; await sleep(3000); }
    else owners.push({id: p.id, slug: p.slug, owners: r.data.owners || []});
    window.__own.done++;
    await sleep(700);
  }
  // Manager ids: from the league feed page's user links.
  const html = await (await fetch('/feed')).text();
  const ids = [...new Set([...html.matchAll(/users\/(\d+)\//g)].map(m => m[1]))];
  const users = {};
  for (const id of ids) {
    const r = await post('/ajax/sw/users', {post: 'users', id});
    if (r.data) users[id] = {name: r.data.userInfo?.name, gws: r.data.userGameWeeks,
      team_now: (r.data.team_now || []).map(t => ({id: t.id, name: t.name, value: t.value, clause: t.clause,
        created: t.created, transfer_origin: t.transfer_origin})), value: r.data.value, season: r.data.season};
    await sleep(800);
  }
  const resp = await fetch('http://127.0.0.1:8765/', {method: 'POST', headers: {'Content-Type': 'text/plain'},
    body: JSON.stringify({owners, users}), targetAddressSpace: 'loopback'});
  window.__own.saved = await resp.text(); window.__own.running = false;
})();
'started';
