/* Values that no repository file holds as data. Empty: every number on the page comes from data/*.js. */
window.TYPED = {};

/* Fill every [data-v] element from FACTS before it is shown. Called inline right after the markup. */
window.fillV = () => {
  const F = { ...window.FACTS, ...window.TYPED };
  const three = (v) => Number(v).toFixed(3);
  const fmt = {
    failure1From: three, failure1To: three, repairFrom: three, repairTo: three, chance: (v) => Number(v).toFixed(2),
    failure2: (v) => Number(v).toFixed(1),
    openShare: (v) => String(Math.round(v)),
  };
  for (const e of document.querySelectorAll('[data-v]:not([data-vd])')) {
    const k = e.dataset.v;
    e.setAttribute('data-vd', '');
    if (!(k in F)) { console.error(`fillV: no value for ${k}`); continue; }
    e.textContent = fmt[k] ? fmt[k](F[k]) : String(F[k]);
  }
};
