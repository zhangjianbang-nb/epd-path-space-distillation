const puppeteer = require('/home/whu/workspace/servers/chatgpt-browser/node_modules/puppeteer-core');
const fs = require('fs');
(async () => {
  const b = await puppeteer.connect({ browserURL: 'http://127.0.0.1:9224', defaultViewport: null });
  const p = await b.newPage();
  const errs = [];
  p.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  p.on('pageerror', e => errs.push('PAGEERR ' + e.message));
  await p.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 1 });
  await p.goto('http://127.0.0.1:8765/', { waitUntil: 'networkidle0', timeout: 60000 });
  await new Promise(r => setTimeout(r, 2500));

  const info = await p.evaluate(() => {
    const secs = [...document.querySelectorAll('section')].map(s => ({ id: s.id, top: Math.round(s.offsetTop), h: Math.round(s.offsetHeight) }));
    const de = document.documentElement;
    return {
      title: document.title,
      h1: document.querySelector('h1').innerText.replace(/\n/g, ' | '),
      secs,
      katex: document.querySelectorAll('.katex').length,
      katexErr: document.querySelectorAll('.katex-error').length,
      displayMath: document.querySelectorAll('.katex-display').length,
      imgs: [...document.images].map(i => ({ src: i.getAttribute('src'), w: i.naturalWidth, h: i.naturalHeight })),
      bw: document.body.scrollWidth, iw: window.innerWidth, bh: document.body.scrollHeight,
      overflow: [...document.querySelectorAll('body *')].filter(e => {
        const r = e.getBoundingClientRect();
        return r.right > window.innerWidth + 2 && getComputedStyle(e).position !== 'fixed';
      }).slice(0, 12).map(e => e.tagName + '.' + (e.className || '').toString().slice(0, 40) + ' r=' + Math.round(e.getBoundingClientRect().right)),
      emptyCards: [...document.querySelectorAll('.card, .stat, .review-card')].filter(e => e.innerText.trim().length < 10).length,
      svgText: [...document.querySelectorAll('.arch svg text')].length
    };
  });
  console.log(JSON.stringify(info, null, 1));
  console.log('ERRORS', JSON.stringify(errs));

  await p.screenshot({ path: '/tmp/epd-hero.png' });

  for (const id of ['frontier', 'gap', 'math', 'arch', 'proto', 'design', 'review', 'limits', 'refs']) {
    const el = await p.$('#' + id);
    if (el) await el.screenshot({ path: `/tmp/epd-${id}.png` });
  }
  await p.screenshot({ path: '/tmp/epd-desktop-full.png', fullPage: true });

  // mobile
  await p.setViewport({ width: 390, height: 844, deviceScaleFactor: 1 });
  await p.goto('http://127.0.0.1:8765/', { waitUntil: 'networkidle0', timeout: 60000 });
  await new Promise(r => setTimeout(r, 2200));
  const minfo = await p.evaluate(() => {
    const de = document.documentElement;
    const over = [...document.querySelectorAll('body *')].filter(e => {
      const r = e.getBoundingClientRect();
      return r.right > window.innerWidth + 2 && getComputedStyle(e).position !== 'fixed';
    });
    const inScroller = e => { let n = e; while (n && n !== document.body) { const cs = getComputedStyle(n); if (cs.overflowX === 'auto' || cs.overflowX === 'scroll' || cs.overflowX === 'hidden') return true; n = n.parentElement; } return false; };
    return {
      bw: document.body.scrollWidth, iw: window.innerWidth, bh: document.body.scrollHeight,
      katex: document.querySelectorAll('.katex').length, kerr: document.querySelectorAll('.katex-error').length,
      docOverflow: de.scrollWidth - window.innerWidth,
      overflowUnscrolled: over.filter(e => !inScroller(e)).slice(0, 12).map(e => e.tagName + '.' + (e.className || '').toString().slice(0, 40) + ' r=' + Math.round(e.getBoundingClientRect().right)),
      scrollTables: [...document.querySelectorAll('.table-wrap')].map(e => ({ sw: e.scrollWidth, cw: e.clientWidth })),
      archScroll: (() => { const a = document.querySelector('.arch'); return a ? { sw: a.scrollWidth, cw: a.clientWidth } : null; })(),
      fontMin: Math.min(...[...document.querySelectorAll('p, li, td, .card p')].map(e => parseFloat(getComputedStyle(e).fontSize)))
    };
  });
  console.log('MOBILE', JSON.stringify(minfo, null, 1));
  await p.screenshot({ path: '/tmp/epd-mobile-full.png', fullPage: true });
  await p.screenshot({ path: '/tmp/epd-mobile-hero.png' });
  await b.disconnect();
})().catch(e => { console.error('ERR', e.message); process.exit(1); });
