// OSC in: other apps (Max/MSP, TouchOSC, Ableton, …) control this page through
// the relay, which listens for OSC and passes each message on over the
// WebSocket. Every parameter registers itself here with an address, a type and
// a range; the same list becomes the downloadable OSC map (JSON).
//
//   float    value in [min, max]; or 0..1 at <address>/norm
//   int      whole number in [min, max]
//   bool     1/0, true/false
//   enum     one of the options, by name ("add") or by index (1)
//   trigger  any message runs it (a Max bang, or a 1; a 0 is ignored)
//
// Shared by the GNM face, body and full trackers.

export function createOsc({app, title, version, port, wsPort, relayFile}) {
  const params = new Map();
  let lastMsg = null;
  const osc = {
    app, params,
    onMessage: null,           // (address, args, ok) for a little activity display
    add(p) {
      p.address = p.address.startsWith('/') ? p.address : `/${app}/${p.address}`;
      params.set(p.address, p);
      return p;
    },
    // a checkbox / range / select / number input in the page
    input(id, address, label, group, extra = {}) {
      const el = document.getElementById(id);
      if (!el) return null;
      const fire = () => { el.dispatchEvent(new Event('input', {bubbles: true})); el.dispatchEvent(new Event('change', {bubbles: true})); };
      if (el.type === 'checkbox') {
        return osc.add({address, label, group, type: 'bool', ...extra,
          get: () => el.checked, set: (v) => { if (el.checked !== v) { el.checked = v; fire(); } }});
      }
      if (el.tagName === 'SELECT') {
        const opts = [...el.options].map((o) => o.value);
        return osc.add({address, label, group, type: 'enum', options: opts, ...extra,
          get: () => el.value, set: (v) => { if (el.value !== v) { el.value = v; fire(); } }});
      }
      const min = Number(el.min), max = Number(el.max), step = Number(el.step) || 0;
      const isInt = step >= 1 && Number.isInteger(step);
      return osc.add({address, label, group, type: isInt ? 'int' : 'float',
        min: Number.isFinite(min) && el.min !== '' ? min : undefined, max: Number.isFinite(max) && el.max !== '' ? max : undefined, ...extra,
        get: () => Number(el.value), set: (v) => { el.value = v; fire(); }});
    },
    // a button in the page
    button(id, address, label, group, extra = {}) {
      const el = document.getElementById(id);
      if (!el) return null;
      return osc.add({address, label, group, type: 'trigger', ...extra, run: () => el.click()});
    },
    handle(address, args) {
      let p = params.get(address), norm = false;
      if (!p && address.endsWith('/norm')) { p = params.get(address.slice(0, -5)); norm = !!p && p.type === 'float'; }
      const ok = !!p && apply(p, args, norm);
      lastMsg = {address, args, ok, t: performance.now()};
      osc.onMessage?.(address, args, ok);
      return ok;
    },
    get last() { return lastMsg; },
    // the OSC map: every address with its type, range and current value
    map() {
      const groups = {};
      for (const p of params.values()) {
        const e = {address: p.address, type: p.type, label: p.label};
        if (p.min !== undefined) e.min = p.min;
        if (p.max !== undefined) e.max = p.max;
        if (p.type === 'float') e.normalized = `${p.address}/norm`;
        if (p.options) e.options = p.options;
        if (p.unit) e.unit = p.unit;
        if (p.note) e.note = p.note;
        if (p.get) { try { const v = p.get(); e.value = typeof v === 'number' ? Math.round(v * 1e4) / 1e4 : v; } catch { /* not ready */ } }
        (groups[p.group || 'Other'] = groups[p.group || 'Other'] || []).push(e);
      }
      return {
        name: `${title} — OSC map`, app, version, created: new Date().toISOString(),
        how: {
          relay: `Run ${relayFile} and tick "Send to apps" in the page. The relay listens for OSC on 127.0.0.1:${port} ` +
                 `(start it with --osc-in 0.0.0.0:${port} to accept OSC from other devices, e.g. a phone) and passes it to the page (WebSocket ${wsPort}).`,
          port, host: '127.0.0.1',
          types: {float: 'number in [min, max]; or 0..1 at the "normalized" address', int: 'whole number in [min, max]',
                  bool: '1/0 or true/false', enum: 'one of "options", by name or by index', trigger: 'any message (bang or 1) runs it; 0 is ignored'},
          max_example: `[udpsend 127.0.0.1 ${port}] <- [prepend ${[...params.keys()][0] || `/${app}/…`}] <- number`,
        },
        count: params.size,
        parameters: groups,
      };
    },
    download() {
      const blob = new Blob([JSON.stringify(osc.map(), null, 2)], {type: 'application/json'});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob); a.download = `gnm-${app}-osc-map.json`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    },
  };

  function num(x) {
    if (typeof x === 'boolean') return x ? 1 : 0;
    const v = Number(x);
    return Number.isFinite(v) ? v : null;
  }
  function apply(p, args, norm) {
    const a0 = args.length ? args[0] : undefined;
    switch (p.type) {
      case 'trigger':
        if (a0 !== undefined && a0 !== null && num(a0) === 0) return true;   // a toggle's "off": ignore
        p.run(args); return true;
      case 'bool': {
        let v = a0 === undefined ? !p.get() : (typeof a0 === 'string' ? !/^(0|false|off|no)$/i.test(a0) : num(a0) !== 0);
        p.set(v); return true;
      }
      case 'enum': {
        let v = a0;
        if (typeof v !== 'string') { const i = Math.round(num(v)); v = p.options[Math.max(0, Math.min(p.options.length - 1, i))]; }
        if (!p.options.includes(v)) return false;
        p.set(v); return true;
      }
      case 'int': case 'float': {
        let v = num(a0);
        if (v === null) return false;
        if (norm) v = p.min + Math.max(0, Math.min(1, v)) * (p.max - p.min);
        if (p.min !== undefined) v = Math.max(p.min, v);
        if (p.max !== undefined) v = Math.min(p.max, v);
        if (p.type === 'int') v = Math.round(v);
        p.set(v, args); return true;
      }
      case 'vector': {   // several floats at once
        const vs = args.map(num);
        if (vs.some((x) => x === null)) return false;
        p.set(vs); return true;
      }
    }
    return false;
  }
  return osc;
}
