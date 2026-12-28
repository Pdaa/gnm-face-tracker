// Version badge + "new version available" notice, shared by the GNM apps.
// The version comes from index.html (<script src="app.js?v=X.Y.Z">), so
// there is exactly one place to bump it; version.json on the server says
// what the newest version is.
export function setupVersion(appUrl, repo) {
  const version = new URL(appUrl).searchParams.get('v') || 'dev';
  const h1 = document.querySelector('header h1');
  if (h1 && !document.getElementById('appVersion')) {
    const a = document.createElement('a');
    a.id = 'appVersion';
    a.href = `https://github.com/Pdaa/${repo}/blob/main/CHANGELOG.md`;
    a.target = '_blank';
    a.rel = 'noopener';
    a.title = 'Version of this page — click for the list of changes';
    a.textContent = `v${version}`;
    a.style.cssText = 'margin-left:8px;font:600 11px ui-monospace,Menlo,monospace;color:#5b6b85;' +
      'text-decoration:none;border:1px solid #cdd8ea;border-radius:9px;padding:1px 6px;vertical-align:2px;';
    h1.appendChild(a);
  }
  const newer = (a, b) => {   // is a newer than b?
    const pa = a.split('.').map(Number), pb = b.split('.').map(Number);
    for (let i = 0; i < Math.max(pa.length, pb.length); i++) { const d = (pa[i] || 0) - (pb[i] || 0); if (d) return d > 0; }
    return false;
  };
  async function check() {
    try {
      const r = await fetch(`version.json?t=${Date.now()}`, {cache: 'no-store'});
      if (!r.ok) return;
      const info = await r.json();
      if (!info.version || version === 'dev' || !newer(info.version, version) || document.getElementById('updateBar')) return;
      const bar = document.createElement('div');
      bar.id = 'updateBar';
      bar.style.cssText = 'position:fixed;left:50%;top:10px;transform:translateX(-50%);z-index:9999;background:#2f5bd8;color:#fff;' +
        'font:13px system-ui,sans-serif;padding:8px 12px;border-radius:10px;box-shadow:0 4px 16px rgba(0,0,0,.2);display:flex;gap:10px;align-items:center';
      bar.innerHTML = `<span>Version ${info.version} is available${info.notes ? ': ' + String(info.notes).replace(/</g, '&lt;') : ''}</span>`;
      const btn = document.createElement('button');
      btn.textContent = 'Reload';
      btn.style.cssText = 'border:0;border-radius:7px;padding:4px 10px;font-weight:600;cursor:pointer';
      btn.onclick = async () => {   // fetch the new page past the browser cache, then reload
        try { await fetch(`index.html`, {cache: 'reload'}); await fetch(location.href, {cache: 'reload'}); } catch {}
        location.reload();
      };
      bar.appendChild(btn);
      document.body.appendChild(bar);
    } catch {}
  }
  check();
  setInterval(check, 5 * 60 * 1000);
  return version;
}
