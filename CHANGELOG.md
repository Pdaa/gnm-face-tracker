# Changelog

Every version links to its commit: the files exactly as they were, and what changed.

## v1.22.0 — 2026-12-29 · [903dca8](https://github.com/Pdaa/gnm-face-tracker/commit/903dca8b8b40449656d1571a570c7402645914dc)
Closer to Google's GNM fitter: tongue landmarks no longer bend the jaw and lips in the main solve (the tongue is solved on its own), two pose+expression rounds per frame, lighter expression and head-shape regularisation. Error on Google's own landmarks: 2.42 -> 1.88 (Google's offline fitter 1.61); on real video 2.21 -> 1.74

## v1.21.0 — 2026-12-28 · [2e6cc5d](https://github.com/Pdaa/gnm-face-tracker/commit/2e6cc5d98e4c02a92f2c7fa7bebc50a6e02ee523)
Fitting follows Google's GNM fitter more closely: landmarks on the neck and eyeballs (which follow GNM's neck and eye joints, not the head) are left out, the exact perspective gradient is used, and the head shape is refined from keyframes spread over time (not only the first frames). On Google's own landmarks the head-landmark error drops from 4.0 to 2.6 (Google's offline fitter: 1.5)

## v1.20.0 — 2026-12-28 · [516a4eb](https://github.com/Pdaa/gnm-face-tracker/commit/516a4ebff790989bfd93b43b904065c6db14cdc1)
Smoothing off by default (no lag behind fast expressions); a Smoothing switch in the panel, ?smooth=1 or OSC /face/tracking/smoothing turns it on

## v1.19.1 — 2026-12-28 · [6e95985](https://github.com/Pdaa/gnm-face-tracker/commit/6e95985a2d18f8087d9d7ca5ee6885327ab8ca7f)
The sample dropdown shows the clip given in the link (?video=…)

## v1.19.0 — 2026-12-28 · [6674fb9](https://github.com/Pdaa/gnm-face-tracker/commit/6674fb99d7fba82ae95e31b062da5742068bb0b4)
Sample videos: choose between three clips, two new ones from Pexels with grimaces, tongue towards the camera and big expressions (credits in How it works and the README)

## v1.18.0 — 2026-12-28 · [5d36585](https://github.com/Pdaa/gnm-face-tracker/commit/5d365856e905fff6655b15ff7716865e7c93dbf3)
Tongue: also detected when it points at the camera, using how unsure Google's landmark model is about the tongue tip (out = much less sure); an out tongue's points count fully; settings over OSC

## v1.17.0 — 2026-12-28 · [de99ffb](https://github.com/Pdaa/gnm-face-tracker/commit/de99ffb855ff26a295ff4418218524926f09a9b5)
Tongue: Google's three tongue collision shapes (tip, middle, back) instead of one hull, the tongue is let out when its tip passes the lower lip (no wide-open mouth needed), and 10x less tongue stiffness — tongue-out now follows the landmarks; tongue gate settings over OSC

## v1.16.0 — 2026-12-28 · [9556a4e](https://github.com/Pdaa/gnm-face-tracker/commit/9556a4ee6f80a90308c19d53c3b26db06bb9af87)
OSC in: every parameter can be set over OSC through the relay (port 9990), with a downloadable OSC map (.json) in the Outputs menu; inner lip rim coloured as lip, not mouth interior

## v1.15.0 — 2026-12-28 · [42219c9](https://github.com/Pdaa/gnm-face-tracker/commit/42219c9febc7bc51224414caa9c9cfd05fa1dd88)
Sticky lips only when the landmarks say the lips are shut (no more closed model mouth while showing teeth); lips and teeth landmarks count 3x more for the lips and jaw

## v1.14.0 — 2026-12-28 · [2ff83ea](https://github.com/Pdaa/gnm-face-tracker/commit/2ff83eadd054251f08ed540062081fdc899fe578)
Sticky lips from GNM's own fitter: lips that almost touch are pulled shut (switch in the panel)

## v1.13.0 — 2026-12-28 · [7ca01f3](https://github.com/Pdaa/gnm-face-tracker/commit/7ca01f3357aa7e4b65dc4f415ccc186fd3c1eea6)
version badge, update notice and changelog; switch for the mouth collision test (Teeth & tongue behind lips) with a live count

## v1.12.0 — 2026-12-28 · [0ea5114](https://github.com/Pdaa/gnm-face-tracker/commit/0ea51149ab2d145eaabf58a75fe98b4347fe02f8)
mouth collisions as in GNM's own fitter — lips/cheeks kept outside convex hulls of the tongue and teeth

## v1.11.5 — 2026-12-28 · [b280fc5](https://github.com/Pdaa/gnm-face-tracker/commit/b280fc52141d13ee5e8e52c47ff7e20cf5cb88c1)
tongue only comes out when its tip reaches past the lower lip (a tongue behind the teeth stays in)

## v1.11.4 — 2026-12-28 · [85b1dc1](https://github.com/Pdaa/gnm-face-tracker/commit/85b1dc1ef416ebce1f94b223fe43e7ff3a868d9d)
rename the tongue/lip landmark file so cached browsers get the new one

## v1.11.3 — 2026-12-28 · [b15fdad](https://github.com/Pdaa/gnm-face-tracker/commit/b15fdadf105865a1e1d4cba5640e519c4d153c08)
tongue only comes out as far as the lips are open (no tongue through closed lips)

## v1.11.2 — 2026-12-28 · [53706d3](https://github.com/Pdaa/gnm-face-tracker/commit/53706d324c41f9645191f32de050b0ef2aae92ce)
blend part colours across triangles (no sawtooth teeth)

## v1.11.1 — 2026-12-27 · [ccb4446](https://github.com/Pdaa/gnm-face-tracker/commit/ccb4446601bf2a08e18a7844596ae98b611525e0)
steadier tongue fit (stronger prior on fine tongue components, limit ±3)

## v1.11.0 — 2026-12-27 · [d6093e6](https://github.com/Pdaa/gnm-face-tracker/commit/d6093e6baf17661ccba1c69a8a4f4b377edfbfd5)
track the tongue — fit GNM's 32 tongue components to the 66 tongue landmarks (inverse-variance weighted)

## v1.10.1 — 2026-12-27 · [e8fecc0](https://github.com/Pdaa/gnm-face-tracker/commit/e8fecc0e5ca0be2cac60148f5b6a0601a887bdcd)
teeth, gums, tongue, mouth and eyes in their own colours

## v1.10.0 — 2026-12-25 · [a978a6e](https://github.com/Pdaa/gnm-face-tracker/commit/a978a6eb84f3be5eb4209debed8e196fb1e25186)
download counter

## v1.9.1 — 2026-12-21 · [e9a601f](https://github.com/Pdaa/gnm-face-tracker/commit/e9a601f3410c5199f3203c7e661e7a58d53f266f)
keep the light theme when dark-mode extensions are active

## v1.9.0 — 2026-12-21 · [7a841fc](https://github.com/Pdaa/gnm-face-tracker/commit/7a841fc3c2a852e970bd7851f6a853013ef2d2be)
3D head view controls — drag rotate, scroll/pinch zoom, pan, double-click reset, keyboard (arrows, +/-, F/S views, T turntable, R reset)

## v1.8.0 — 2026-12-20 · [59be01d](https://github.com/Pdaa/gnm-face-tracker/commit/59be01d77d22d1a58ec0501391a7dd58183d92ab)
STL export is one solid — Manifold union; eyeballs merged (or empty sockets); mouth filled (cavity removed, lips closed) or open with teeth & tongue

## v1.7.0 — 2026-12-20 · [85f967e](https://github.com/Pdaa/gnm-face-tracker/commit/85f967e362c700995c40e550b8adcac01ec30e7b)
STL export for 3D printing — watertight head as shown, flat base, Z up, size in mm, bust/neck, eyes, teeth & tongue

## v1.6.0 — 2026-12-20 · [91bb497](https://github.com/Pdaa/gnm-face-tracker/commit/91bb49741c637b9b31ca0a180df25bd4fc07729a)
Outputs menu — configure Live Link (UDP), ARKit OSC, FaceOSC/GNM OSC and JSON UDP from the page; relay applies live; origin check

## v1.5.0 — 2026-12-20 · [c086b95](https://github.com/Pdaa/gnm-face-tracker/commit/c086b953507b7eca0e6dec2ce3f20622219810b3)
relay sends Unreal Live Link Face (61 ARKit channels, byte-identical to the Max patch) and /feature OSC for Max; page sends eye gaze

## v1.4.0 — 2026-12-20 · [88a8915](https://github.com/Pdaa/gnm-face-tracker/commit/88a8915ae19d8c795046194bb7392ddde31319cb)
light blue theme, slim top bar, compact collapsible controls panel, larger video and 3D head

## v1.3.1 — 2026-12-20 · [7fa351b](https://github.com/Pdaa/gnm-face-tracker/commit/7fa351b7fa6e36eb399f7af8e03bf31f3912dfc9)
version model file URLs so browsers never mix cached old model files with new code

## v1.3.0 — 2026-12-20 · [f94b36e](https://github.com/Pdaa/gnm-face-tracker/commit/f94b36e992f65b833f5c0ecd6628e19441c0e343)
Manipulate-the-face panel — identity, 22 named expressions, neck/head/eye pose; Tracked / Add / Override, exaggerate, freeze; manipulated face is rendered and sent

## v1.2.0 — 2026-12-20 · [59e8e88](https://github.com/Pdaa/gnm-face-tracker/commit/59e8e88c277cafbbf1c3af2596fa9e2dc694c182)
fix glitches — rotation smoothing flips at straight-ahead pose, overlay lagging the video, snapping on dropped frames, head-shape pops during calibration, expression jitter, ROI shiver

## v1.1.0 — 2026-12-20 · [04a71c1](https://github.com/Pdaa/gnm-face-tracker/commit/04a71c18a9bf13f0b4832db245024a6ae305e436)
Send to apps — head pose + 68 OpenXR blendshapes over OSC/UDP via a local relay

## v1.0.0 — 2026-12-20 · [a20274f](https://github.com/Pdaa/gnm-face-tracker/commit/a20274fa0860735bb1527f802aa325595e7070d8)
live webcam face tracking in the browser
