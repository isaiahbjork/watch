# Side yard setup (first install)

The Kiyo looks out of a side window, down through the insect screen, at the gravel strip along the block wall where
the dog walks (the find-the-ball area). Notes from the first frames, 2026-12-12:

- Tag36h11 id 0 on the dog's back is read through the screen at 1920x1080 (about 55 px across from this window).
  The steep, close view is good for calibration: the tag stays readable across the whole strip.
- The visible ground is small (a few metres of gravel up to the wall corner). Anything beyond the wall is out of
  view, so there is nothing of a neighbour's yard to mask in the current framing.
- The window frame (bottom and right edge of the image) and the wall are static: they do not trigger motion, but
  sun on the glass can. Mask them once the camera is fixed (below).
- Turn the Kiyo's ring light off: at night it reflects in the glass as a bright ring.

## 1. Fix the camera

Tape or clamp it so it cannot move. Zones and calibration are in image pixels: after any bump, redo both (2 min).

## 2. Zones (Watch UI, Zones tab)

1. Include zone: click the corners of the gravel you care about (wall base left to right, then the near edge just
   above the window frame), Close polygon. Only motion with its foot point inside counts.
2. Exclude zone: the window frame and anything you never want stored (blacked out in snapshots and in the feed the
   hub, cockpit and app show).
3. Save zones.

## 3. Calibration: dog walk-through (Calibrate tab)

Needs the hub running with the dog's pose (Watch run by the hub reads it as a viewer) and the map localized if you
want positions in the saved map frame.

1. Start collecting.
2. Walk the dog slowly over the whole strip you care about (Drive mode, with a spotter as usual): along the wall,
   back along the near edge, a few crossings, with a 2-3 s stop every metre or so and a couple of turns in place.
   Cover an area, not a line. 30-60 s is enough; aim for 40+ sightings (shown next to the buttons).
3. Stop, Solve. Good: residual under ~0.05 m, HFOV 60-85 deg, camera position plausible (up at the window,
   ~1-3 m from the wall). Then Apply.
4. Check: tick Test mode on the manual panel and click the dog's feet in the frame; the ground point should match
   the dog's pose shown in the cockpit within ~10 cm.

If the solve is poor (few sightings, residual > 0.15 m): set `camera.hfov_deg` once the Kiyo's real horizontal FOV
is measured (UNVERIFIED: Razer lists 81.6 deg, probably diagonal, about 74 deg horizontal at 16:9), and solve again.
Fallback: manual calibration, 5+ floor points clicked in the frame with their map coordinates picked on the hub map.

Measure the tag's height above the hub's body pose (`tag.dz`, default 0.09 m, UNVERIFIED) and set it in
`data/config.json` before solving.

## 4. Then

- Events get ground points; the cockpit shows a pin on the LiDAR map per event.
- Dispatch stays manual (a Send robot button per event in Watch's UI) and needs the hub started with
  `GO2HUB_WATCH_DISPATCH=on`. Auto dispatch is a Settings choice.
