// Capture every player's Mister market value, trend, owner and release clause
// from the Search list, and POST it to scripts/mister/receiver.py on localhost.
//
// ONLY with the user's OK (light: ~10 "View more" loads on their account).
//   1. Start the receiver:  python3 -I scripts/mister/receiver.py data/imports/mister_values_<date>.psv
//   2. Open https://mister.mundodeportivo.com/search and run this file in the
//      javascript tool.
//   3. Import:  uv run flive-mister-values data/imports/mister_values_<date>.psv
//
// Chrome blocks a site's second automatic download, which is why this posts to
// a localhost receiver instead of downloading.

const sleep = ms => new Promise(r => setTimeout(r, ms));
const count = () => document.querySelectorAll('a[href*="players/"]').length;
for (let i = 0; i < 40; i++) {
  const b = document.querySelector('button.search-players-more');
  if (!b || !b.offsetParent) break;
  const before = count(); b.scrollIntoView(); b.click();
  for (let w = 0; w < 12 && count() === before; w++) await sleep(600);
  if (count() === before) break;
  await sleep(1000);
}
const num = s => s ? +s.replace(/[^\d]/g, '') : '';
const rows = [...document.querySelectorAll('li')].filter(li => li.querySelector('a[href*="players/"]')).map(li => {
  const a = li.querySelector('a[href*="players/"]');
  const [, id, slug] = a.getAttribute('href').match(/players\/(\d+)\/([^/?#]+)/);
  // Owned players carry a header "<manager> · <clause> clause".
  const header = li.querySelector('.header')?.innerText.trim() || '';
  const hm = header.match(/^(.*?)\s*·\s*([\d,]+)\s*clause/i);
  const team = (li.querySelector('img.team-logo')?.src.match(/teams\/(\d+)\.png/) || [])[1] || '';
  const arrow = li.querySelector('.value-arrow');
  const tr = arrow ? (arrow.classList.contains('green') ? 1 : arrow.classList.contains('red') ? -1 : 0) : 0;
  return [id, slug, team, li.querySelector('.player-position')?.dataset.position || '',
    num(li.querySelector('.underName')?.innerText), tr, hm ? hm[1] : '', hm ? num(hm[2]) : ''].join('|');
});
const body = 'captured_at|' + new Date().toISOString()
  + '\nmister_id|slug|mister_team|position|value|trend|owner|clause\n' + [...new Set(rows)].join('\n');
const r = await fetch('http://127.0.0.1:8765/', {method: 'POST', headers: {'Content-Type': 'text/plain'}, body, targetAddressSpace: 'loopback'});
await r.text();
