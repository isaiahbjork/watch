import math

import numpy as np
import pytest

from watch.geometry import (HomographyCal, PinholeCal, Pose4, TagMount, TagSample, cal_from_dict,
                            solve_from_tags, solve_homography, tag_corners_world)
from watch.synth import default_camera


def test_pose4_inverse_roundtrip():
    T = Pose4(1.0, -2.0, 0.3, 0.7)
    p = np.array([[0.5, 0.2, 0.1]])
    assert np.allclose(T.inverse().apply(T.apply(p)), p)


def test_manual_homography_matches_true_camera():
    cam = default_camera()
    pts = []
    for x, y in [(3, 0), (9, 0), (9, 6), (3, 6), (6, 3), (5, 5)]:
        u, v = cam.ground_to_pixel(x, y)
        pts.append([u + 0.3, v - 0.3, x, y])  # sub-pixel click noise
    cal = solve_homography(pts, cam.image_size)
    assert cal.residual_m is not None and cal.residual_m < 0.05
    u, v = cam.ground_to_pixel(7.3, 2.2)
    x, y = cal.pixel_to_ground(u, v)
    assert math.hypot(x - 7.3, y - 2.2) < 0.03
    again = cal_from_dict(cal.to_dict())
    assert isinstance(again, HomographyCal) and np.allclose(again.H, cal.H)


def test_manual_needs_four_points():
    with pytest.raises(ValueError):
        solve_homography([[0, 0, 0, 0]] * 3, (1920, 1080))


def _samples(cam, mount, n=40, shift=0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y, yaw = rng.uniform(3, 9), rng.uniform(0, 6), rng.uniform(-3, 3)
        c = cam.project(tag_corners_world(Pose4(x, y, 0.3, yaw), mount))
        c = np.roll(c, shift, axis=0) + rng.normal(0, 0.3, c.shape)
        out.append(TagSample(c.tolist(), (x + rng.normal(0, noise), y + rng.normal(0, noise), 0.3, yaw), 0.0))
    return out


@pytest.mark.parametrize("shift", [0, 1, 3])
def test_tag_solve_recovers_camera_any_corner_order(shift):
    cam, mount = default_camera(), TagMount()
    cal = solve_from_tags(_samples(cam, mount, shift=shift), mount, cam.image_size)
    assert cal.corner_shift == shift  # the solve undid the roll
    assert abs(cal.f - cam.f) / cam.f < 0.02
    assert np.linalg.norm(cal.center - cam.center) < 0.05
    u, v = cam.ground_to_pixel(6.0, 4.0)
    x, y = cal.pixel_to_ground(u, v)
    assert math.hypot(x - 6.0, y - 4.0) < 0.05
    assert isinstance(cal_from_dict(cal.to_dict()), PinholeCal)


def test_tag_solve_with_known_focal_is_robust_to_pose_noise():
    cam, mount = default_camera(), TagMount()
    cal = solve_from_tags(_samples(cam, mount, n=60, noise=0.03), mount, cam.image_size, f_known=cam.f)
    errs = []
    for gx in range(3, 10):
        for gy in range(0, 7):
            u, v = cam.ground_to_pixel(gx, gy)
            x, y = cal.pixel_to_ground(u, v)
            errs.append(math.hypot(x - gx, y - gy))
    assert max(errs) < 0.10


def test_above_horizon_is_none():
    cam = default_camera()
    assert cam.pixel_to_ground(960, 0) is None
