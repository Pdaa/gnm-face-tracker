# Changelog

## v1.13.0 — 2026-12-28
version badge, update notice and changelog; switch for the mouth collision test (Teeth & tongue behind lips) with a live count

## v1.12.0 — 2026-12-28
mouth collisions as in GNM's own fitter — lips/cheeks kept outside convex hulls of the tongue and teeth

## v1.11.5 — 2026-12-28
tongue only comes out when its tip reaches past the lower lip (a tongue behind the teeth stays in)

## v1.11.4 — 2026-12-28
rename the tongue/lip landmark file so cached browsers get the new one

## v1.11.3 — 2026-12-28
tongue only comes out as far as the lips are open (no tongue through closed lips)

## v1.11.2 — 2026-12-28
blend part colours across triangles (no sawtooth teeth)

## v1.11.1 — 2026-12-27
steadier tongue fit (stronger prior on fine tongue components, limit ±3)

## v1.11.0 — 2026-12-27
track the tongue — fit GNM's 32 tongue components to the 66 tongue landmarks (inverse-variance weighted)

## v1.10.1 — 2026-12-27
teeth, gums, tongue, mouth and eyes in their own colours

## v1.10.0 — 2026-12-25
download counter

## v1.9.1 — 2026-12-21
keep the light theme when dark-mode extensions are active

## v1.9.0 — 2026-12-21
3D head view controls — drag rotate, scroll/pinch zoom, pan, double-click reset, keyboard (arrows, +/-, F/S views, T turntable, R reset)

## v1.8.0 — 2026-12-20
STL export is one solid — Manifold union; eyeballs merged (or empty sockets); mouth filled (cavity removed, lips closed) or open with teeth & tongue

## v1.7.0 — 2026-12-20
STL export for 3D printing — watertight head as shown, flat base, Z up, size in mm, bust/neck, eyes, teeth & tongue

## v1.6.0 — 2026-12-20
Outputs menu — configure Live Link (UDP), ARKit OSC, FaceOSC/GNM OSC and JSON UDP from the page; relay applies live; origin check

## v1.5.0 — 2026-12-20
relay sends Unreal Live Link Face (61 ARKit channels, byte-identical to the Max patch) and /feature OSC for Max; page sends eye gaze

## v1.4.0 — 2026-12-20
light blue theme, slim top bar, compact collapsible controls panel, larger video and 3D head

## v1.3.1 — 2026-12-20
version model file URLs so browsers never mix cached old model files with new code

## v1.3.0 — 2026-12-20
Manipulate-the-face panel — identity, 22 named expressions, neck/head/eye pose; Tracked / Add / Override, exaggerate, freeze; manipulated face is rendered and sent

## v1.2.0 — 2026-12-20
fix glitches — rotation smoothing flips at straight-ahead pose, overlay lagging the video, snapping on dropped frames, head-shape pops during calibration, expression jitter, ROI shiver

## v1.1.0 — 2026-12-20
Send to apps — head pose + 68 OpenXR blendshapes over OSC/UDP via a local relay

## v1.0.0 — 2026-12-20
live webcam face tracking in the browser
