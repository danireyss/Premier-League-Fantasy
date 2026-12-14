// Collect Sofascore ratings + per-match stats from the user's Mister league.
//
// ONLY run with the user's explicit OK: it is automated load on THEIR logged-in
// Mister account (~1 request/second, ~5,000 requests for a full season,
// ~1.5-2 h). Paste into the javascript tool on a mister.mundodeportivo.com tab.
//
// Step 1 (on /search): load the full player list into localStorage — click
//   "View more" (button.search-players-more) until it disappears, then save
//   [{id, slug}] from a[href*="players/"] as localStorage.__mister_players.
//   See CLAUDE.md "Mister data" for the snippet.
// Step 2: run this file. It runs in the background, resumable: rows go to
//   IndexedDB "mister_scrape" (stores: rows keyed "mister_id:gw", done keyed by
//   player id); players already in `done` are skipped. Poll window.__mx.progress.
// Step 3: export (see CLAUDE.md) and import with `uv run flive-mister-import`.
//
// For one new gameweek only, set ONLY_GW below — it then skips players'
// other gameweeks and does not mark players done.

const ONLY_GW = null; // e.g. 13

window.__mx = {};
const MX = window.__mx;
MX.sleep = ms => new Promise(r => setTimeout(r, ms));
MX.post = (url, data) => new Promise(res => $.ajax({url, type: 'POST', data, timeout: 20000,
  success: x => { try { res(typeof x === 'string' ? JSON.parse(x) : x); } catch (e) { res({__err: 'parse'}); } },
  error: (x, s) => res({__err: s + ' ' + x.status})}));
MX.db = () => new Promise((res, rej) => { const q = indexedDB.open('mister_scrape', 1); q.onupgradeneeded = () => { q.result.createObjectStore('rows', {keyPath: 'key'}); q.result.createObjectStore('done', {keyPath: 'id'}); }; q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); });
MX.put = async (store, obj) => { const db = await MX.db(); await new Promise((res, rej) => { const t = db.transaction(store, 'readwrite'); t.objectStore(store).put(obj); t.oncomplete = res; t.onerror = () => rej(t.error); }); db.close(); };
MX.count = async store => { const db = await MX.db(); const n = await new Promise(res => { const q = db.transaction(store).objectStore(store).count(); q.onsuccess = () => res(q.result); }); db.close(); return n; };
MX.isDone = async id => { const db = await MX.db(); const v = await new Promise(res => { const q = db.transaction('done').objectStore('done').get(id); q.onsuccess = () => res(q.result); }); db.close(); return !!v; };
MX.row = (p, gw, d) => {
  let stats = d.stats; try { while (typeof stats === 'string') stats = JSON.parse(stats); } catch (e) { stats = null; }
  const mp = d.mainProvider || {};
  return {key: p.id + ':' + gw.number, mister_id: p.id, slug: p.slug, name: d.name, team_id: d.id_team, position: d.position,
    gw: gw.number, id_gameweek: gw.id, id_match: d.id_match, home: d.home, away: d.away, goals_home: d.goals_home, goals_away: d.goals_away,
    rating_ss: d.rating_ss, points: d.points, base_points: mp.base ?? null, provider: d.scoringProvider, stats};
};
MX.scrapePlayer = async p => {
  // Player page: per-gameweek list with Mister's gameweek ids and points.
  const pl = await MX.post('/ajax/sw/players', {post: 'players', id: p.id, slug: p.slug});
  if (pl.__err) return {err: pl.__err};
  await MX.sleep(700);
  const gws = (pl.data?.points || []).filter(g => g.teamPlayed && g.points && g.points.points !== null
    && g.points.points !== undefined && !g.points.isLive && (ONLY_GW === null || g.number === ONLY_GW));
  let n = 0;
  for (const g of gws) {
    // One gameweek: rating_ss (Sofascore rating), points, mainProvider.base
    // (band points), and `stats` — Sofascore's 55-key stat line as a JSON string.
    const r = await MX.post('/ajax/player-gameweek', {id_gameweek: g.id, id_player: p.id});
    if (!r.__err && r.data) { await MX.put('rows', MX.row(p, g, r.data)); n++; }
    await MX.sleep(700);
  }
  if (ONLY_GW === null) await MX.put('done', {id: p.id, n});
  return {n, gws: gws.length};
};
const players = JSON.parse(localStorage.getItem('__mister_players') || '[]');
MX.progress = {total: players.length, done: 0, skipped: 0, rows: 0, errors: [], started: new Date().toISOString(), running: true, current: null};
MX.stop = false;
(async () => {
  for (const p of players) {
    if (MX.stop) break;
    MX.progress.current = p.slug;
    try {
      if (ONLY_GW === null && await MX.isDone(p.id)) { MX.progress.skipped++; MX.progress.done++; continue; }
      const r = await MX.scrapePlayer(p);
      if (r.err) { MX.progress.errors.push(p.slug + ': ' + r.err); await MX.sleep(5000); }
      else MX.progress.rows += r.n;
    } catch (e) { MX.progress.errors.push(p.slug + ': ' + e); }
    MX.progress.done++;
  }
  MX.progress.running = false; MX.progress.finished = new Date().toISOString();
})();
'started ' + players.length;
