# GNM Face Tracker

Live webcam face tracking in the browser with Google's
[GNM](https://github.com/google/gnm) head model.

**Open it:** https://pdaa.github.io/gnm-face-tracker/

- 729 face landmarks per frame from GNM's `edge_xxs` landmark model (LiteRT.js,
  on the GPU with WebGPU when available, otherwise multi-threaded CPU)
- 3D head pose and live eye/mouth expressions, fitted to the GNM Head model
- The fitted GNM head drawn in 3D next to the video, or on top of your face.
  Drag to rotate, scroll/pinch to zoom, right-drag or Shift-drag to pan,
  double-click to reset; keys: arrows, Shift+arrows, + / −, F front, S side,
  T turntable, 0 or R reset (click the 3D view first)
- Everything runs locally in your browser; no video is uploaded
- **Manipulate the face** panel (like GNM's parametric explorer): sliders for
  head shape, 22 named expressions (blinks, brows, jaw, smile, pucker, tongue,
  pupils…) and neck/head/eye rotations. Each tab can follow the tracking
  (**Tracked**), add the sliders on top of it (**Add**) or replace it
  (**Override**). Plus **Exaggerate tracked** (×0–3) and **Freeze tracked face**.
  The manipulated face is what's drawn and what's sent to other apps.
- **STL ▾ export for 3D printing:** the head exactly as shown (tracked +
  manipulated) as ONE closed solid (boolean union with
  [Manifold](https://github.com/elalish/manifold)), flat base, upright (Z up),
  scaled to the height you choose in mm. Bust or head-and-neck. Eyes: eyeballs
  merged into the head, or empty sockets. Mouth: filled (the inner mouth cavity
  is removed and the lips closed) or open with teeth and tongue. Tip: tick *Freeze face* first to capture a tracked
  expression.
- **Send to apps:** stream head pose and 68 OpenXR blendshapes to other
  programs as OSC (FaceOSC-compatible) or JSON over UDP, through the small
  relay in `relay/gnm_relay.py`

Click **Start webcam** and allow camera access, or pick a clip and press **Sample video**.
For the first couple of seconds, look straight at the camera with a neutral
face while it learns your head shape (or press **Recalibrate face**).

The first visit downloads about 60 MB of models; your browser caches them.

## Sending to other apps (OSC / UDP)

Browsers can't send OSC/UDP, so run the relay on your computer (Python 3, no
installs):

```
python3 relay/gnm_relay.py                 # OSC to 127.0.0.1:8338 (FaceOSC's port)
python3 relay/gnm_relay.py --udp 127.0.0.1:9000   # also JSON over UDP
python3 relay/gnm_relay.py --osc 192.168.1.50:8000   # OSC to another device
```

Then tick **Send to apps** on the page. Use the **Outputs ▾** menu to switch each
output on/off and set its host, port, Live Link subject, OSC address style and
rotation directions; the relay applies changes live and the page remembers them.

**Unreal Engine:** the relay sends Live Link Face packets (61 ARKit channels:
52 blendshapes + head yaw/pitch/roll + eye yaw/pitch/roll, rotations in
radians) at 30 fps to `127.0.0.1:11111` as subject `MaxRandomFace` —
byte-for-byte the same format as the Random Face Glitch Max patch
(`--livelink HOST:PORT`, `--subject NAME`, `--invert-yaw|pitch|roll`).

**Max/MSP:** `/feature <ARKitName> <value>` for all 61 channels to port 8339
(`[udpreceive 8339] → [route /feature] → [prepend feature]`).

OSC addresses: FaceOSC's
(`/found`, `/pose/position`, `/pose/scale`, `/pose/orientation`,
`/gesture/mouth/width`, `/gesture/mouth/height`, `/gesture/eyebrow/left|right`,
`/gesture/eye/left|right`, `/gesture/jaw`, `/gesture/nostrils`; gesture values
are approximations derived from the blendshapes), plus `/gnm/pose`
(yaw/pitch/roll °), `/gnm/position` (metres), `/gnm/blendshape/<name>` (0–1)
for each of the 68 blendshapes, `/gnm/blendshapes` (all 68) and `/gnm/names`.

## Files

| Path | What |
|---|---|
| `index.html`, `app.js` | The app |
| `coi-sw.js` | Service worker that enables multi-threading on GitHub Pages |
| `models/` | GNM landmark model and the GNM Head converted for the web |
| `lib/` | LiteRT.js runtime, Manifold (for the STL union) |
| `models/head_parts.bin` | Mesh parts (skin, eyes, teeth, tongue) for STL export |
| `models/openxr_to_pca.bin` | GNM's blendshape → expression matrix used by the panel |
| `relay/gnm_relay.py` | WebSocket → OSC / UDP relay for **Send to apps** |

GNM and LiteRT.js are © Google, Apache 2.0 — see `NOTICE.md` and `LICENSE`.

## Sample videos

- `samples/sample.mp4`: tongue and smiles.
- `samples/man_faces.mp4`: grimaces, tongue out towards the camera, a wide laugh. Video by
  [Alena Darmel on Pexels](https://www.pexels.com/video/elderly-man-doing-different-facial-expressions-7320151/).
- `samples/woman_faces.mp4`: surprise, frown, pucker and extreme close-ups. Video by
  [KoolShooters on Pexels](https://www.pexels.com/video/a-woman-making-faces-6977186/).

The Pexels clips are used under the [Pexels license](https://www.pexels.com/license/).

