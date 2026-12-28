#!/usr/bin/env python3
"""GNM Face Tracker relay: browser (WebSocket) -> OSC and/or JSON over UDP.

The GNM Face Tracker web page can't send UDP itself, so it streams its
tracking data to this small program, which forwards it to other apps.

Run:   python3 gnm_relay.py
Then in the web page tick "Send to apps".

Default output is OSC to 127.0.0.1:8338 (FaceOSC's port), so apps and
patches made for FaceOSC work as they are. Messages sent every frame:

  FaceOSC-compatible (approximate ranges, derived from GNM blendshapes):
    /found                  i     1 = face tracked, 0 = lost
    /pose/position          f f   face centre in video pixels
    /pose/scale             f     face size (about 1 at arm's length)
    /pose/orientation       f f f pitch, yaw, roll in radians
    /gesture/mouth/width    f     ~ 12 .. 18
    /gesture/mouth/height   f     ~ 1 .. 7
    /gesture/eyebrow/left   f     ~ 7 .. 9
    /gesture/eyebrow/right  f     ~ 7 .. 9
    /gesture/eye/left       f     ~ 2.5 .. 3.5 (lower = closed)
    /gesture/eye/right      f     ~ 2.5 .. 3.5
    /gesture/jaw            f     ~ 20 .. 26
    /gesture/nostrils       f     ~ 5 .. 7
  GNM extras:
    /gnm/pose               f f f yaw, pitch, roll in degrees
    /gnm/position           f f f head position in metres (camera space)
    /gnm/blendshapes        68 f  all OpenXR blendshapes, 0..1, in the order
                                  of /gnm/names (sent once a second)
    /gnm/names              68 s  the blendshape names
    /gnm/blendshape/<name>  f     one message per blendshape, 0..1

Unreal Live Link (same as the "Random Face Glitch 61CH" Max patch):
  Live Link Face packets with the 61 ARKit channels (52 blendshapes + head
  yaw/pitch/roll + left/right eye yaw/pitch/roll), 30 times a second, to
  127.0.0.1:11111 as subject "MaxRandomFace". Byte-for-byte the format of the
  patch's native_livelink_sender.js, so the same Unreal setup works.
  Head/eye rotations are in radians with the patch's directions: yaw + =
  turning to your left, pitch + = looking up, roll + = tilting to your left.
  Each channel is also sent to Max as OSC:  /feature <ARKitName> <value>
  (in Max: [udpreceive 8339] -> [route /feature] -> [prepend feature]).

Options:
  --livelink HOST:PORT  Live Link Face target (default 127.0.0.1:11111).
  --no-livelink      Don't send Live Link.
  --subject NAME     Live Link subject name (default MaxRandomFace).
  --livelink-fps N   Live Link packets per second (default 30).
  --feature-osc HOST:PORT  Where to send /feature messages (default 127.0.0.1:8339).
  --invert-yaw / --invert-pitch / --invert-roll   Flip a rotation direction.
  --osc HOST:PORT    OSC target (default 127.0.0.1:8338). Repeatable.
  --no-osc           Don't send OSC.
  --udp HOST:PORT    Also send the raw JSON as UDP (same format as the Python
                     gnm_webcam.py --udp). Repeatable.
  --ws-port N        WebSocket port the web page connects to (default 9980).
  --quiet            Don't print the live status line.

OSC in (control the web page from Max, TouchOSC, etc.):
  --osc-in HOST:PORT  Listen for OSC (default 127.0.0.1:9990). Every address
                      the page accepts is in its OSC map (Outputs menu ->
                      Download OSC map). Use 0.0.0.0:9990 for other devices.
  --no-osc-in         Don't listen.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import re
import socket
import struct
import sys
import time

# --------------------------------------------------------------------------
# OSC encoding (no dependencies)
# --------------------------------------------------------------------------

def _osc_str(s: str) -> bytes:
  b = s.encode() + b'\0'
  return b + b'\0' * (-len(b) % 4)


def osc_message(address: str, *args) -> bytes:
  tags, data = ',', b''
  for a in args:
    if isinstance(a, bool):
      tags += 'T' if a else 'F'
    elif isinstance(a, int):
      tags += 'i'; data += struct.pack('>i', a)
    elif isinstance(a, float):
      tags += 'f'; data += struct.pack('>f', a)
    else:
      tags += 's'; data += _osc_str(str(a))
  return _osc_str(address) + _osc_str(tags) + data


def osc_bundle(messages: list[bytes]) -> bytes:
  out = _osc_str('#bundle') + struct.pack('>Q', 1)  # 1 = "immediately"
  for m in messages:
    out += struct.pack('>i', len(m)) + m
  return out


# --------------------------------------------------------------------------
# Frame -> OSC messages
# --------------------------------------------------------------------------

def _lerp(a, b, t):
  return a + (b - a) * max(0.0, min(1.0, t))


def faceosc_messages(frame: dict) -> list[bytes]:
  if not frame.get('found'):
    return [osc_message('/found', 0)]
  bs = frame.get('blendshapes') or {}
  g = lambda k: float(bs.get(k, 0.0))
  face = frame.get('face') or {}
  msgs = [osc_message('/found', 1)]
  if face:
    msgs.append(osc_message('/pose/position', float(face.get('x', 0)), float(face.get('y', 0))))
    msgs.append(osc_message('/pose/scale', float(face.get('scale', 1))))
  d2r = math.pi / 180
  msgs.append(osc_message('/pose/orientation', float(frame['pitch']) * d2r,
                          float(frame['yaw']) * d2r, float(frame['roll']) * d2r))
  if bs:
    smile = (g('lip_corner_puller_l') + g('lip_corner_puller_r')) / 2
    stretch = (g('lip_stretcher_l') + g('lip_stretcher_r')) / 2
    pucker = (g('lip_pucker_l') + g('lip_pucker_r')) / 2
    jaw = g('jaw_drop')
    mouth_open = min(1.0, jaw + 0.3 * (g('lower_lip_depressor_l') + g('lower_lip_depressor_r')) / 2)
    brow_l = (g('inner_brow_raiser_l') + g('outer_brow_raiser_l')) / 2 - g('brow_lowerer_l')
    brow_r = (g('inner_brow_raiser_r') + g('outer_brow_raiser_r')) / 2 - g('brow_lowerer_r')
    eye_l = g('eyes_closed_l'); eye_r = g('eyes_closed_r')
    msgs += [
        osc_message('/gesture/mouth/width', _lerp(14.0, 18.0, smile + stretch) - 2.0 * pucker),
        osc_message('/gesture/mouth/height', _lerp(1.0, 7.0, mouth_open)),
        osc_message('/gesture/eyebrow/left', _lerp(7.5, 9.0, 0.5 + brow_l / 2)),
        osc_message('/gesture/eyebrow/right', _lerp(7.5, 9.0, 0.5 + brow_r / 2)),
        osc_message('/gesture/eye/left', _lerp(3.4, 2.4, eye_l)),
        osc_message('/gesture/eye/right', _lerp(3.4, 2.4, eye_r)),
        osc_message('/gesture/jaw', _lerp(20.0, 26.0, jaw)),
        osc_message('/gesture/nostrils', _lerp(5.0, 7.0, (g('nose_wrinkler_l') + g('nose_wrinkler_r')) / 2)),
    ]
  return msgs


# --------------------------------------------------------------------------
# Unreal Live Link Face (ARKit 61 channels), as in the Max patch
# --------------------------------------------------------------------------

ARKIT_CHANNELS = [
    'EyeBlinkLeft', 'EyeLookDownLeft', 'EyeLookInLeft', 'EyeLookOutLeft', 'EyeLookUpLeft', 'EyeSquintLeft', 'EyeWideLeft',
    'EyeBlinkRight', 'EyeLookDownRight', 'EyeLookInRight', 'EyeLookOutRight', 'EyeLookUpRight', 'EyeSquintRight', 'EyeWideRight',
    'JawForward', 'JawLeft', 'JawRight', 'JawOpen', 'MouthClose', 'MouthFunnel', 'MouthPucker', 'MouthLeft', 'MouthRight',
    'MouthSmileLeft', 'MouthSmileRight', 'MouthFrownLeft', 'MouthFrownRight', 'MouthDimpleLeft', 'MouthDimpleRight',
    'MouthStretchLeft', 'MouthStretchRight', 'MouthRollLower', 'MouthRollUpper', 'MouthShrugLower', 'MouthShrugUpper',
    'MouthPressLeft', 'MouthPressRight', 'MouthLowerDownLeft', 'MouthLowerDownRight', 'MouthUpperUpLeft', 'MouthUpperUpRight',
    'BrowDownLeft', 'BrowDownRight', 'BrowInnerUp', 'BrowOuterUpLeft', 'BrowOuterUpRight', 'CheekPuff', 'CheekSquintLeft',
    'CheekSquintRight', 'NoseSneerLeft', 'NoseSneerRight', 'TongueOut', 'HeadYaw', 'HeadPitch', 'HeadRoll',
    'LeftEyeYaw', 'LeftEyePitch', 'LeftEyeRoll', 'RightEyeYaw', 'RightEyePitch', 'RightEyeRoll']

# ARKit blendshape <- GNM/OpenXR blendshapes (averaged). "Left" = your left.
# Eye "In" looks towards the nose: for the left eye that's looking right.
ARKIT_FROM_OPENXR = {
    'EyeBlinkLeft': ['eyes_closed_l'], 'EyeLookDownLeft': ['eyes_look_down_l'], 'EyeLookInLeft': ['eyes_look_right_l'],
    'EyeLookOutLeft': ['eyes_look_left_l'], 'EyeLookUpLeft': ['eyes_look_up_l'], 'EyeSquintLeft': ['lid_tightener_l'],
    'EyeWideLeft': ['upper_lid_raiser_l'],
    'EyeBlinkRight': ['eyes_closed_r'], 'EyeLookDownRight': ['eyes_look_down_r'], 'EyeLookInRight': ['eyes_look_left_r'],
    'EyeLookOutRight': ['eyes_look_right_r'], 'EyeLookUpRight': ['eyes_look_up_r'], 'EyeSquintRight': ['lid_tightener_r'],
    'EyeWideRight': ['upper_lid_raiser_r'],
    'JawForward': ['jaw_thrust'], 'JawLeft': ['jaw_sideways_left'], 'JawRight': ['jaw_sideways_right'], 'JawOpen': ['jaw_drop'],
    'MouthClose': ['lips_toward'], 'MouthFunnel': ['lip_funneler_lb', 'lip_funneler_lt', 'lip_funneler_rb', 'lip_funneler_rt'],
    'MouthPucker': ['lip_pucker_l', 'lip_pucker_r'], 'MouthLeft': ['mouth_left'], 'MouthRight': ['mouth_right'],
    'MouthSmileLeft': ['lip_corner_puller_l'], 'MouthSmileRight': ['lip_corner_puller_r'],
    'MouthFrownLeft': ['lip_corner_depressor_l'], 'MouthFrownRight': ['lip_corner_depressor_r'],
    'MouthDimpleLeft': ['dimpler_l'], 'MouthDimpleRight': ['dimpler_r'],
    'MouthStretchLeft': ['lip_stretcher_l'], 'MouthStretchRight': ['lip_stretcher_r'],
    'MouthRollLower': ['lip_suck_lb', 'lip_suck_rb'], 'MouthRollUpper': ['lip_suck_lt', 'lip_suck_rt'],
    'MouthShrugLower': ['chin_raiser_b'], 'MouthShrugUpper': ['chin_raiser_t'],
    'MouthPressLeft': ['lip_pressor_l'], 'MouthPressRight': ['lip_pressor_r'],
    'MouthLowerDownLeft': ['lower_lip_depressor_l'], 'MouthLowerDownRight': ['lower_lip_depressor_r'],
    'MouthUpperUpLeft': ['upper_lip_raiser_l'], 'MouthUpperUpRight': ['upper_lip_raiser_r'],
    'BrowDownLeft': ['brow_lowerer_l'], 'BrowDownRight': ['brow_lowerer_r'],
    'BrowInnerUp': ['inner_brow_raiser_l', 'inner_brow_raiser_r'],
    'BrowOuterUpLeft': ['outer_brow_raiser_l'], 'BrowOuterUpRight': ['outer_brow_raiser_r'],
    'CheekPuff': ['cheek_puff_l', 'cheek_puff_r'], 'CheekSquintLeft': ['cheek_raiser_l'], 'CheekSquintRight': ['cheek_raiser_r'],
    'NoseSneerLeft': ['nose_wrinkler_l'], 'NoseSneerRight': ['nose_wrinkler_r'], 'TongueOut': ['tongue_out'],
}
DEVICE_ID = '12345678-1234-1234-1234-123456789abc'   # same 36-char id as the Max patch


def arkit_values(frame: dict, signs=(1, 1, 1)) -> list[float]:
  """61 Live Link Face values (blendshapes 0..1, rotations in radians)."""
  bs = frame.get('blendshapes') or {}
  vals = []
  for name in ARKIT_CHANNELS[:52]:
    src = ARKIT_FROM_OPENXR[name]
    vals.append(max(0.0, min(1.0, sum(float(bs.get(n, 0.0)) for n in src) / len(src))))
  d2r = math.pi / 180
  sy, sp, sr = signs
  # Page sends: yaw + = turning to your left, pitch + = looking down,
  # roll + = tilting to your right. The Max patch / Unreal mapping uses
  # yaw + = left, pitch + = up, roll + = left.
  yaw = sy * float(frame.get('yaw', 0)) * d2r
  pitch = -sp * float(frame.get('pitch', 0)) * d2r
  roll = -sr * float(frame.get('roll', 0)) * d2r
  eyes = frame.get('eyes') or {}
  ly, lp = sy * float(eyes.get('lYaw', 0)) * d2r, -sp * float(eyes.get('lPitch', 0)) * d2r
  ry, rp = sy * float(eyes.get('rYaw', 0)) * d2r, -sp * float(eyes.get('rPitch', 0)) * d2r
  clamp = lambda v: max(-1.0, min(1.0, v))   # the patch clamps to -1..1 too
  vals += [clamp(yaw), clamp(pitch), clamp(roll), clamp(ly), clamp(lp), 0.0, clamp(ry), clamp(rp), 0.0]
  return vals


def livelink_packet(values: list[float], subject: str, frame_no: int, fps: int) -> bytes:
  """Live Link Face UDP packet, identical in layout to the Max patch's."""
  name = subject.encode('utf-8')
  return (struct.pack('>B', 6) + struct.pack('>I', len(DEVICE_ID)) + DEVICE_ID.encode('ascii')
          + struct.pack('>I', len(name)) + name
          + struct.pack('>IIII', frame_no & 0xFFFFFFFF, 0, fps, 1)
          + struct.pack('>B', len(values)) + struct.pack('>' + 'f' * len(values), *values))


class Relay:
  """All outputs, driven by one settings dict that the web page can change."""

  def __init__(self, cfg: dict):
    self.cfg = cfg
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.values = [0.0] * len(ARKIT_CHANNELS)
    self.frame_no = 0
    self.last_names = 0.0

  def _send(self, data: bytes, host: str, port: int):
    try: self.sock.sendto(data, (host, port))
    except (OSError, socket.gaierror): pass

  def signs(self):
    inv = self.cfg['invert']
    return (-1 if inv['yaw'] else 1, -1 if inv['pitch'] else 1, -1 if inv['roll'] else 1)

  def frame(self, raw: str, frame: dict):
    c = self.cfg
    if c['udp']['on']:
      self._send(raw.encode(), c['udp']['host'], c['udp']['port'])
    if frame.get('found'):
      self.values = arkit_values(frame, self.signs())
    # (when the face is lost the last values are held, like the Max patch)
    f = c['feature']
    if f['on']:
      for n, v in zip(ARKIT_CHANNELS, self.values):
        msg = osc_message(f['prefix'], n, float(v)) if f['style'] == 'max' else osc_message(f"{f['prefix']}/{n}", float(v))
        self._send(msg, f['host'], f['port'])
    o = c['osc']
    if o['on']:
      msgs = faceosc_messages(frame) if o['faceosc'] else []
      if o['gnm'] and frame.get('found'):
        msgs.append(osc_message('/gnm/pose', float(frame['yaw']), float(frame['pitch']), float(frame['roll'])))
        if frame.get('tvec'):
          msgs.append(osc_message('/gnm/position', *[float(v) for v in frame['tvec']]))
        bs = frame.get('blendshapes')
        if bs:
          names = list(bs.keys())
          if time.time() - self.last_names > 1.0:
            msgs.append(osc_message('/gnm/names', *names)); self.last_names = time.time()
          msgs.append(osc_message('/gnm/blendshapes', *[float(bs[n]) for n in names]))
          msgs += [osc_message(f'/gnm/blendshape/{n}', float(bs[n])) for n in names]
      for m in msgs:   # individual messages: most receivers prefer them to bundles
        self._send(m, o['host'], o['port'])

  async def livelink_loop(self):
    while True:
      ll = self.cfg['livelink']
      if ll['on']:
        self.frame_no += 1
        self._send(livelink_packet(self.values, ll['subject'], self.frame_no, ll['fps']), ll['host'], ll['port'])
      await asyncio.sleep(1.0 / ll['fps'])

  def describe(self) -> list[str]:
    c, out = self.cfg, []
    if c['livelink']['on']:
      ll = c['livelink']; out.append(f"Unreal Live Link Face -> {ll['host']}:{ll['port']}  subject \"{ll['subject']}\"  {ll['fps']} fps")
    if c['feature']['on']:
      f = c['feature']
      form = f"{f['prefix']} <Name> <value>" if f['style'] == 'max' else f"{f['prefix']}/<Name> <value>"
      out.append(f"ARKit OSC ({form}) -> {f['host']}:{f['port']}")
    if c['osc']['on']:
      o = c['osc']; kinds = ' + '.join(k for k, on in (('FaceOSC', o['faceosc']), ('GNM', o['gnm'])) if on) or 'nothing'
      out.append(f"OSC ({kinds}) -> {o['host']}:{o['port']}")
    if c['udp']['on']:
      out.append(f"JSON over UDP -> {c['udp']['host']}:{c['udp']['port']}")
    inv = [k for k, on in c['invert'].items() if on]
    if inv: out.append('inverted: ' + ', '.join(inv))
    return out or ['(all outputs off)']


_HOST_RE = re.compile(r'^[A-Za-z0-9.\-:]{1,253}$')


def merge_config(cfg: dict, new: dict) -> dict:
  """Applies settings sent by the page, checking every value."""
  def host(v, old): return v if isinstance(v, str) and _HOST_RE.match(v) else old
  def port(v, old):
    try: v = int(v)
    except (TypeError, ValueError): return old
    return v if 1 <= v <= 65535 else old
  out = json.loads(json.dumps(cfg))
  for key in ('livelink', 'feature', 'osc', 'udp'):
    src = new.get(key)
    if not isinstance(src, dict): continue
    dst = out[key]
    if 'on' in src: dst['on'] = bool(src['on'])
    if 'host' in src: dst['host'] = host(src['host'], dst['host'])
    if 'port' in src: dst['port'] = port(src['port'], dst['port'])
  ll, nl = out['livelink'], new.get('livelink') or {}
  if 'subject' in nl: ll['subject'] = re.sub(r'[^A-Za-z0-9_-]', '_', str(nl['subject']))[:64] or ll['subject']
  if 'fps' in nl:
    try: ll['fps'] = max(1, min(120, int(nl['fps'])))
    except (TypeError, ValueError): pass
  f, nf = out['feature'], new.get('feature') or {}
  if nf.get('style') in ('max', 'channels'): f['style'] = nf['style']
  if 'prefix' in nf:
    pre = '/' + re.sub(r'[^A-Za-z0-9_/\-]', '', str(nf['prefix'])).strip('/')
    f['prefix'] = pre if pre != '/' else f['prefix']
  o, no = out['osc'], new.get('osc') or {}
  for k in ('faceosc', 'gnm'):
    if k in no: o[k] = bool(no[k])
  ni = new.get('invert') or {}
  for k in ('yaw', 'pitch', 'roll'):
    if k in ni: out['invert'][k] = bool(ni[k])
  return out


# --------------------------------------------------------------------------
# Minimal WebSocket server (RFC 6455, text frames only)
# --------------------------------------------------------------------------

GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'


def ws_text_frame(text: str) -> bytes:
  data = text.encode()
  n = len(data)
  head = bytes([0x81, n]) if n < 126 else (bytes([0x81, 126]) + struct.pack('>H', n) if n < 65536 else bytes([0x81, 127]) + struct.pack('>Q', n))
  return head + data


DEFAULT_ORIGINS = ('https://pdaa.github.io',)


def origin_allowed(origin: str | None, extra) -> bool:
  """Only the GNM Face Tracker page (and local pages) may connect."""
  if not origin:
    return True   # non-browser clients
  if origin in DEFAULT_ORIGINS or origin in extra or origin == 'null':
    return True
  return bool(re.match(r'^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$', origin))


async def ws_handshake(reader, writer, extra_origins=()) -> bool:
  request = await reader.readuntil(b'\r\n\r\n')
  headers = {}
  for line in request.decode('latin1').split('\r\n')[1:]:
    if ':' in line:
      k, v = line.split(':', 1)
      headers[k.strip().lower()] = v.strip()
  if not origin_allowed(headers.get('origin'), extra_origins):
    print(f"\nrefused a connection from {headers.get('origin')} (use --allow-origin to permit it)", flush=True)
    writer.write(b'HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n')
    await writer.drain()
    return False
  key = headers.get('sec-websocket-key')
  if not key or 'websocket' not in headers.get('upgrade', '').lower():
    writer.write(b'HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n')
    await writer.drain()
    return False
  accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
  writer.write(('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                'Connection: Upgrade\r\n'
                f'Sec-WebSocket-Accept: {accept}\r\n\r\n').encode())
  await writer.drain()
  return True


async def ws_frames(reader, writer):
  buf = b''
  while True:
    head = await reader.readexactly(2)
    fin, op = head[0] & 0x80, head[0] & 0x0F
    masked, n = head[1] & 0x80, head[1] & 0x7F
    if n == 126: n = struct.unpack('>H', await reader.readexactly(2))[0]
    elif n == 127: n = struct.unpack('>Q', await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b'\0\0\0\0'
    data = bytearray(await reader.readexactly(n))
    for i in range(n):
      data[i] ^= mask[i % 4]
    if op == 0x8:   # close
      writer.write(b'\x88\x00'); await writer.drain(); return
    if op == 0x9:   # ping -> pong
      writer.write(bytes([0x8A, len(data)]) + bytes(data)); await writer.drain(); continue
    if op in (0x1, 0x0):
      buf += bytes(data)
      if fin:
        yield buf.decode('utf-8', 'replace'); buf = b''


# --------------------------------------------------------------------------

def parse_target(s: str):
  host, port = s.rsplit(':', 1)
  return (host, int(port))



# ---- OSC IN: control the web page from other apps -------------------------
def _osc_read_str(data: bytes, i: int):
  j = data.index(b'\0', i)
  return data[i:j].decode('utf-8', 'replace'), (j + 4) & ~3


def osc_parse(data: bytes, out: list | None = None) -> list:
  """OSC packet -> [(address, [args])]; bundles are unpacked."""
  out = [] if out is None else out
  if data.startswith(b'#bundle\0'):
    i = 16
    while i + 4 <= len(data):
      n = struct.unpack('>i', data[i:i + 4])[0]; i += 4
      osc_parse(data[i:i + n], out); i += n
    return out
  addr, i = _osc_read_str(data, 0)
  if not addr.startswith('/'):
    return out
  args = []
  if i < len(data) and data[i:i + 1] == b',':
    tags, i = _osc_read_str(data, i)
    for t in tags[1:]:
      if t == 'i': args.append(struct.unpack('>i', data[i:i + 4])[0]); i += 4
      elif t == 'f': args.append(round(struct.unpack('>f', data[i:i + 4])[0], 6)); i += 4
      elif t == 'd': args.append(struct.unpack('>d', data[i:i + 8])[0]); i += 8
      elif t == 'h': args.append(struct.unpack('>q', data[i:i + 8])[0]); i += 8
      elif t in 'sS': v, i = _osc_read_str(data, i); args.append(v)
      elif t == 'T': args.append(True)
      elif t == 'F': args.append(False)
      elif t == 'N': args.append(None)
      elif t == 'b': n = struct.unpack('>i', data[i:i + 4])[0]; i = (i + 4 + n + 3) & ~3
      else: break
  out.append((addr, args))
  return out


class OscIn(asyncio.DatagramProtocol):
  """Receives OSC and passes each message to the connected web page(s)."""
  def __init__(self, clients: set, quiet: bool):
    self.clients, self.quiet, self.n = clients, quiet, 0

  def datagram_received(self, data, addr):
    try:
      msgs = osc_parse(data)
    except (ValueError, struct.error, IndexError):
      return
    for address, args in msgs:
      text = ws_text_frame(json.dumps({'type': 'osc', 'address': address, 'args': args}))
      for w in list(self.clients):
        try: w.write(text)
        except Exception: self.clients.discard(w)
      self.n += 1


def main():
  p = argparse.ArgumentParser(description='GNM Face Tracker relay (WebSocket -> Unreal Live Link / OSC / UDP). '
                                          'All outputs can also be set from the web page (Outputs menu).')
  p.add_argument('--ws-port', type=int, default=9980)
  p.add_argument('--quiet', action='store_true')
  p.add_argument('--livelink', default='127.0.0.1:11111', metavar='HOST:PORT')
  p.add_argument('--no-livelink', action='store_true')
  p.add_argument('--subject', default='MaxRandomFace')
  p.add_argument('--livelink-fps', type=int, default=30)
  p.add_argument('--feature-osc', default='127.0.0.1:8339', metavar='HOST:PORT', help='ARKit-named OSC (default /feature <Name> <value>)')
  p.add_argument('--no-feature-osc', action='store_true')
  p.add_argument('--osc', default='127.0.0.1:8338', metavar='HOST:PORT', help='FaceOSC + GNM OSC')
  p.add_argument('--no-osc', action='store_true')
  p.add_argument('--udp', default=None, metavar='HOST:PORT', help='JSON over UDP (off unless given)')
  p.add_argument('--invert-yaw', action='store_true')
  p.add_argument('--invert-pitch', action='store_true')
  p.add_argument('--invert-roll', action='store_true')
  p.add_argument('--osc-in', default='127.0.0.1:9990', metavar='HOST:PORT',
                 help='Listen for OSC that controls the web page (default 127.0.0.1:9990; '
                      '0.0.0.0:9990 to accept it from other devices, e.g. a phone)')
  p.add_argument('--no-osc-in', action='store_true')
  p.add_argument('--allow-origin', action='append', default=[], metavar='URL',
                 help='Extra web page origin allowed to connect (default: pdaa.github.io and local pages)')
  a = p.parse_args()

  def tgt(s, default):
    h, pt = parse_target(s or default)
    return h, pt
  llh, llp = tgt(a.livelink, '127.0.0.1:11111')
  fh, fp = tgt(a.feature_osc, '127.0.0.1:8339')
  oh, op = tgt(a.osc, '127.0.0.1:8338')
  uh, up = tgt(a.udp, '127.0.0.1:9000')
  cfg = merge_config({
      'livelink': {'on': True, 'host': '127.0.0.1', 'port': 11111, 'subject': 'MaxRandomFace', 'fps': 30},
      'feature': {'on': True, 'host': '127.0.0.1', 'port': 8339, 'style': 'max', 'prefix': '/feature'},
      'osc': {'on': True, 'host': '127.0.0.1', 'port': 8338, 'faceosc': True, 'gnm': True},
      'udp': {'on': False, 'host': '127.0.0.1', 'port': 9000},
      'invert': {'yaw': False, 'pitch': False, 'roll': False},
  }, {
      'livelink': {'on': not a.no_livelink, 'host': llh, 'port': llp, 'subject': a.subject, 'fps': a.livelink_fps},
      'feature': {'on': not a.no_feature_osc, 'host': fh, 'port': fp},
      'osc': {'on': not a.no_osc, 'host': oh, 'port': op},
      'udp': {'on': bool(a.udp), 'host': uh, 'port': up},
      'invert': {'yaw': a.invert_yaw, 'pitch': a.invert_pitch, 'roll': a.invert_roll},
  })
  relay = Relay(cfg)
  clients = set()                       # connected web pages (OSC in goes to them)
  oih, oip = parse_target(a.osc_in)
  _describe = relay.describe
  relay.describe = lambda: _describe() + ([] if a.no_osc_in else [f'OSC in <- {oih}:{oip}  (controls the page; see the OSC map)'])
  stats = {'n': 0, 't': time.time()}

  def show_outputs(title):
    print(f'\n{title}')
    for line in relay.describe(): print('  ' + line)
    sys.stdout.flush()

  async def handle(reader, writer):
    peer = writer.get_extra_info('peername')
    connected = False
    try:
      if not await ws_handshake(reader, writer, a.allow_origin):
        return
      connected = True
      clients.add(writer)
      print(f'\nweb page connected ({peer[0]})', flush=True)
      writer.write(ws_text_frame(json.dumps({'type': 'config', 'config': relay.cfg, 'outputs': relay.describe()})))
      await writer.drain()
      async for raw in ws_frames(reader, writer):
        try:
          frame = json.loads(raw)
        except json.JSONDecodeError:
          continue
        if frame.get('type') == 'config':
          relay.cfg = merge_config(relay.cfg, frame.get('config') or {})
          show_outputs('outputs changed from the web page:')
          writer.write(ws_text_frame(json.dumps({'type': 'config', 'config': relay.cfg, 'outputs': relay.describe()})))
          await writer.drain()
          continue
        relay.frame(raw, frame)
        stats['n'] += 1
        now = time.time()
        if not a.quiet and now - stats['t'] > 0.5:
          rate = stats['n'] / (now - stats['t'])
          if frame.get('found'):
            line = (f"\r{rate:5.1f} msg/s  yaw {frame['yaw']:+6.1f}  pitch {frame['pitch']:+6.1f}"
                    f"  roll {frame['roll']:+6.1f}  jaw {frame.get('blendshapes', {}).get('jaw_drop', 0):.2f}   ")
          else:
            line = f'\r{rate:5.1f} msg/s  no face' + ' ' * 40
          sys.stdout.write(line); sys.stdout.flush()
          stats['n'], stats['t'] = 0, now
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.LimitOverrunError):
      pass
    finally:
      clients.discard(writer)
      if connected:
        print('\nweb page disconnected', flush=True)
      writer.close()

  async def serve():
    server = await asyncio.start_server(handle, '127.0.0.1', a.ws_port)
    print('GNM Face Tracker relay')
    print(f'  waiting for the web page on ws://localhost:{a.ws_port}')
    show_outputs('outputs (change them in the web page\'s Outputs menu):')
    print('  press Ctrl+C to stop\n', flush=True)
    async with server:
      asyncio.create_task(relay.livelink_loop())
      if not a.no_osc_in:
        try:
          await asyncio.get_running_loop().create_datagram_endpoint(lambda: OscIn(clients, a.quiet), local_addr=(oih, oip))
          print(f'  OSC in: listening on {oih}:{oip}', flush=True)
        except OSError as e:
          print(f'  OSC in: could not listen on {oih}:{oip} ({e})', flush=True)
      await server.serve_forever()

  try:
    asyncio.run(serve())
  except KeyboardInterrupt:
    print('\nstopped')
  except OSError as e:
    print(f'Could not listen on port {a.ws_port}: {e}\n'
          f'Is the relay already running? Or pick another port with --ws-port.')


if __name__ == '__main__':
  main()
