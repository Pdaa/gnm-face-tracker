/* Donation line and download counter, the same file in every app.
   DONATE: paste the MobilePay Box link between the quotes. While it is empty, the donation line stays hidden.
   Counter: abacus.jasoncameron.dev (free, no account; the count is public). It counts files saved on pdaa.github.io only.
   If the service is down, the line stays empty and saving works as usual. */
(function () {
  const DONATE = '';
  const APP = document.currentScript.dataset.app, API = 'https://abacus.jasoncameron.dev/', LIVE = location.hostname === 'pdaa.github.io';
  const box = document.getElementById('support'), line = document.createElement('div');
  const show = n => { line.textContent = 'downloads: ' + n.toLocaleString('en-US'); };
  const ask = what => fetch(API + what + '/pdaa-free-tools/' + APP).then(r => r.status === 404 ? { value: 0 } : r.ok ? r.json() : null).then(j => { if (j && Number.isFinite(j.value)) show(j.value); }).catch(() => {});
  window.countDownload = () => { if (LIVE) ask('hit'); };
  if (!box) return;
  box.style.cssText = 'margin-top:16px;font-size:13px;line-height:1.7';
  box.append(line);
  if (/^https:\/\//.test(DONATE)) {
    const p = document.createElement('div'), a = document.createElement('a');
    p.textContent = 'If you enjoy these tools, please donate so I can keep making more free tools.';
    a.textContent = 'Donate with MobilePay'; a.href = DONATE; a.target = '_blank'; a.rel = 'noopener';
    a.style.cssText = 'display:inline-block;margin-top:6px;padding:8px 14px;border:1px solid currentColor;color:inherit;font-weight:700;text-decoration:none';
    box.append(p, a);
  }
  if (LIVE) ask('get');
})();
