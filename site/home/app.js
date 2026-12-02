(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // entrance animation: elements are visible without JS and under reduced motion
  requestAnimationFrame(() => document.documentElement.classList.add('is-in'));
  const rv = document.querySelectorAll('[data-rv]');
  if (reduced || !('IntersectionObserver' in window)) rv.forEach((el) => el.classList.add('is-in'));
  else {
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); }
    }, { rootMargin: '0px 0px -10% 0px', threshold: 0 });
    rv.forEach((el) => io.observe(el));
  }

  // copy buttons
  document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
    const text = document.getElementById(b.dataset.copy).innerText;
    try { await navigator.clipboard.writeText(text); } catch (err) { return; }
    const old = b.textContent; b.textContent = 'copied'; setTimeout(() => (b.textContent = old), 1200);
  }));

  const R = window.RESULTS;
  if (!R) return;
  const f = (v) => (v === null || v === undefined ? '—' : v.toFixed(3));
  const pair = (v) => (v ? `${f(v[0])} / ${f(v[1])}` : '—');

  // helper: a table with a caption-free head
  const table = (cols, rows) => {
    const t = document.createElement('table');
    t.innerHTML = `<thead><tr>${cols.map((c) => `<th scope="col">${c}</th>`).join('')}</tr></thead>` +
      `<tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i === 0 ? `<th scope="row">${c}</th>` : `<td>${c}</td>`)).join('')}</tr>`).join('')}</tbody>`;
    return t;
  };

  // failure 1: release at two seeds
  const rel = document.querySelector('[data-table="release"]');
  if (rel) rel.append(table(['Released WM-VLM-7B, Tetris-2D', 'K1 (ID / OOD)', 'K8 (ID / OOD)'],
    R.release.rows.map((r) => [r.row, pair(r.K1), pair(r.K8)])));

  // shared consumer table
  const sh = document.querySelector('[data-table="shared"]');
  if (sh) sh.append(table(['Shared, K1 at s0', ...R.shared_k1_s0.columns],
    R.shared_k1_s0.rows.map((r) => [r.task, ...r.values.map(pair)])));

  // 7B own consumers
  const sv = document.querySelector('[data-table="seven"]');
  if (sv) sv.append(table(['Producer (own consumer)', 'K1 (ID / OOD)'],
    R.seven_b.own_consumer_k1_s0.map((r) => [r.producer, pair(r.values)])));

  // chart: ID accuracy of the four producers per task, shared consumer, K1 s0
  const host = document.querySelector('[data-chart="shared"]');
  if (host) {
    const cols = R.shared_k1_s0.columns;
    const colours = ['#2a78d6', '#f2a57f', '#eb6834', '#8a8984'];
    const W = 760, H = 320, L = 52, B = 44, T = 16, Rt = 16;
    const plotW = W - L - Rt, plotH = H - T - B;
    const y = (v) => T + plotH * (1 - (v - 0.2) / 0.8);
    const groupW = plotW / R.shared_k1_s0.rows.length;
    const barW = (groupW * 0.8) / cols.length;
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-hidden="true" focusable="false">`;
    for (const v of [0.25, 0.5, 0.75, 1.0]) {
      svg += `<line x1="${L}" x2="${W - Rt}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" stroke-width="1"/>`;
      svg += `<text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" font-size="12" fill="var(--mid)">${v.toFixed(2)}</text>`;
    }
    svg += `<line x1="${L}" x2="${W - Rt}" y1="${y(0.25)}" y2="${y(0.25)}" stroke="var(--ink)" stroke-dasharray="4 4" stroke-width="1"/>`;
    R.shared_k1_s0.rows.forEach((row, g) => {
      const x0 = L + g * groupW + groupW * 0.1;
      row.values.forEach((pairV, i) => {
        const v = pairV[0];
        const x = x0 + i * barW;
        svg += `<rect x="${x + 2}" y="${y(v)}" width="${barW - 4}" height="${y(0.2) - y(v)}" rx="3" fill="${colours[i]}"/>`;
        svg += `<text x="${x + barW / 2}" y="${y(v) - 6}" text-anchor="middle" font-size="11" fill="var(--ink-2)">${v.toFixed(2)}</text>`;
      });
      svg += `<text x="${L + (g + 0.5) * groupW}" y="${H - 18}" text-anchor="middle" font-size="13" fill="var(--ink-2)">${row.task}</text>`;
    });
    svg += `</svg>`;
    const legend = cols.map((c, i) => `<span class="key"><i style="background:${colours[i]}"></i>${c}</span>`).join('');
    host.innerHTML = svg + `<div class="legend">${legend}</div>`;
  }

})();
