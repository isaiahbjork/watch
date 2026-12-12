import math

from watch.geometry import solve_homography
from watch.meta import camera_meta
from watch.synth import default_camera


def test_meta_pinhole_pose_footprint_zones():
    cam = default_camera()  # at (0, -1, 3.2) looking at (6, 3, 0)
    zones = [{"name": "Gravel strip", "kind": "include", "points": [[0.2, 0.5], [0.8, 0.5], [0.8, 0.95], [0.2, 0.95]]},
             {"name": "street", "kind": "exclude", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.3]]}]
    m = camera_meta(cam, zones, cam.image_size, rules_active=2)
    p = m["pose_M"]
    assert (p["x"], p["y"], p["z"]) == (0.0, -1.0, 3.2)
    assert abs(p["yaw"] - math.atan2(4, 6)) < 1e-3 and p["pitch"] < -0.3
    assert abs(m["hfov_deg"] - 78.0) < 0.2 and m["rules_active"] == 2
    fp = m["footprint_M"]
    assert len(fp) >= 3 and all(math.hypot(x - 0, y + 1) <= 25.01 for x, y in fp)
    # the footprint covers the include zone's ground, which lies in front of the camera
    zs = {z["id"]: z for z in m["zones"]}
    assert set(zs) == {"gravel-strip", "street"} and len(zs["gravel-strip"]["polygon_M"]) == 4
    xs = [q[0] for q in zs["gravel-strip"]["polygon_M"]]
    assert min(x for x, _ in fp) <= min(xs) and max(x for x, _ in fp) >= max(xs) - 0.5
    assert len(zs["street"]["polygon_M"]) >= 3  # above-horizon vertices pulled into range


def test_meta_uncalibrated_and_homography():
    assert camera_meta(None, [], (1920, 1080), hfov_cfg=74.0, rules_active=1) == {"rules_active": 1, "hfov_deg": 74.0}
    cam = default_camera()
    pts = [[*cam.ground_to_pixel(x, y), x, y] for x, y in [(3, 0), (9, 0), (9, 6), (3, 6)]]
    m = camera_meta(solve_homography(pts, cam.image_size), [], cam.image_size)
    assert "pose_M" not in m and len(m["footprint_M"]) >= 3
    assert all(math.hypot(x - 6, y - 3) <= 25.01 for x, y in m["footprint_M"])
    assert solve_homography(pts, cam.image_size).pixel_to_ground(960, 0) is None  # above the horizon
