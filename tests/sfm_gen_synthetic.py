#!/usr/bin/env python3
# Copyright (c) 2026 natowi
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Synthetic AliceVision SfM datasets for every camera model (independent Python
implementation of the AliceVision projection formulas). Writes cameraInit.sfm, .feat,
matches and a ground-truth cameras.sfm (AliceVision conventions, column-major rotation)."""
import json, math, os, sys
import numpy as np

rng = np.random.default_rng(7)
out = sys.argv[1]
case = sys.argv[2]
os.makedirs(out + "/feat", exist_ok=True)
os.makedirs(out + "/match", exist_ok=True)

W, H = 4000, 3000
SW, SH = 6.0, 4.5
model, dist, dparams, undist, uparams = "pinhole", "none", [], "none", []
fx = 3000.0
circle_r = 0.0
if case == "brown":
    dist, dparams = "brown", [0.05, -0.02, 0.01, 0.001, -0.002]
elif case == "fisheye":
    dist, dparams = "fisheye", [0.02, -0.01, 0.003, -0.001]
    fx = 1500.0
elif case == "fisheye1":
    dist, dparams = "fisheye1", [0.9]
    fx = 1800.0
elif case == "radialk1":
    dist, dparams = "radialk1", [-0.05]
elif case == "radialk3pt":
    dist, dparams = "radialk3pt", [0.02, -0.01, 0.005]
elif case == "equidistant":
    model, dist, dparams = "equidistant", "radialk3pt", [0.01, -0.005, 0.002]
    fx = 1000.0
    circle_r = 1450.0
elif case == "equirectangular":
    model = "equirectangular"
    W, H = 4000, 2000
    fx = W / (2 * math.pi)
elif case == "classicld":
    undist, uparams = "3declassicld", [-0.03, 1.0, 0.004, -0.002, 0.003]
elif case == "anamorphic4":
    undist, uparams = "3deanamorphic4", [-0.02, -0.015, 0.003, 0.002, 0.004, 0.003, 0.001, 0.0005, 0.0002, 0.0001, 0.05, 1.0, 1.0]
elif case == "radial4":
    undist, uparams = "3deradial4", [-0.03, 0.001, -0.002, 0.004, 0.0005, 0.0002, 0.3, 0.01]
ox, oy = 7.0, -4.0
pp = np.array([W / 2 + ox, H / 2 + oy])


def add_dist(p):
    x, y = p
    k = dparams
    r2 = x * x + y * y
    if dist == "none":
        return p
    if dist == "radialk1":
        return p * (1 + k[0] * r2)
    if dist == "radialk3pt":
        return p * (1 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3) / (1 + k[0] + k[1] + k[2])
    if dist == "brown":
        kd = k[0] * r2 + k[1] * r2**2 + k[2] * r2**3
        tx = k[4] * (r2 + 2 * x * x) + 2 * k[3] * x * y
        ty = k[3] * (r2 + 2 * y * y) + 2 * k[4] * x * y
        return np.array([x * (1 + kd) + tx, y * (1 + kd) + ty])
    if dist == "fisheye":
        r = math.sqrt(r2)
        th = math.atan(r)
        thd = th + k[0] * th**3 + k[1] * th**5 + k[2] * th**7 + k[3] * th**9
        return p * (thd / r)
    if dist == "fisheye1":
        r = math.sqrt(r2)
        return p * ((math.atan(2 * r * math.tan(0.5 * k[0])) / k[0]) / r)


diag = math.sqrt(W * W + H * H) * 0.5
ucenter = np.array([W // 2, H // 2], float)


def undist_norm(p):
    k = uparams
    x, y = p
    if undist == "3declassicld":
        c2, sq, cx, cy, c4 = k
        x2, y2 = x * x, y * y
        return np.array([x * (1 + c2 / sq * x2 + (c2 + cx) / sq * y2 + c4 / sq * x2 * x2 + 2 * c4 / sq * x2 * y2 + c4 / sq * y2 * y2),
                         y * (1 + (c2 + cy) * x2 + c2 * y2 + c4 * x2 * x2 + 2 * c4 * x2 * y2 + c4 * y2 * y2)])
    if undist == "3deradial4":
        c2, u1, v1, c4, u3, v3, phi, b = k
        q = math.sqrt(1 + b)
        cp, sp = math.cos(phi), math.sin(phi)
        m11 = cp * cp * q + sp * sp / q
        m12 = (q - 1 / q) * cp * sp
        m22 = cp * cp / q + sp * sp * q
        r2 = x * x + y * y
        rx = x * (1 + c2 * r2 + c4 * r2 * r2) + (r2 + 2 * x * x) * (u1 + u3 * r2) + 2 * x * y * (v1 + v3 * r2)
        ry = y * (1 + c2 * r2 + c4 * r2 * r2) + (r2 + 2 * y * y) * (v1 + v3 * r2) + 2 * x * y * (u1 + u3 * r2)
        return np.array([m11 * rx + m12 * ry, m12 * rx + m22 * ry])
    if undist == "3deanamorphic4":
        phi, sqx, sqy = k[10], k[11], k[12]
        cp, sp = math.cos(phi), math.sin(phi)
        xr, yr = cp * x - sp * y, sp * x + cp * y
        r2 = xr * xr + yr * yr
        th = math.atan2(yr, xr)
        c2t, c4t = math.cos(2 * th), math.cos(4 * th)
        bx = xr * (1 + k[0] * r2 + k[4] * r2 * r2 + k[2] * r2 * c2t + k[6] * r2 * r2 * c2t + k[8] * r2 * r2 * c4t)
        by = yr * (1 + k[1] * r2 + k[5] * r2 * r2 + k[3] * r2 * c2t + k[7] * r2 * r2 * c2t + k[9] * r2 * r2 * c4t)
        sx, sy = bx * sqx, by * sqy
        return np.array([cp * sx + sp * sy, -sp * sx + cp * sy])
    return p


def undistort_px(p):
    n = (p - ucenter) / diag
    return undist_norm(n) * diag + ucenter


def distort_px(p):  # inverse of undistort (Newton, numeric Jacobian)
    q = p.copy()
    for _ in range(50):
        f = undistort_px(q) - p
        if np.abs(f).max() < 1e-9:
            break
        J = np.zeros((2, 2))
        for i in range(2):
            d = np.zeros(2); d[i] = 1e-4
            J[:, i] = (undistort_px(q + d) - undistort_px(q - d)) / 2e-4
        q = q - np.linalg.solve(J, f)
    return q


def project(Xc):
    if model == "pinhole":
        if Xc[2] <= 0.1:
            return None
        p = add_dist(Xc[:2] / Xc[2])
        px = p * fx + pp
        if undist != "none":
            px = distort_px(px)
        return px
    if model == "equidistant":
        rs = min(SW, SH)
        rscale = SW / max(W, H)
        fov = rs / (fx * rscale)
        az = math.atan2(math.hypot(Xc[0], Xc[1]), Xc[2])
        if az > 0.5 * fov:
            return None
        ar = math.atan2(Xc[1], Xc[0])
        rad = az / (0.5 * fov)
        P = add_dist(np.array([math.cos(ar) * rad, math.sin(ar) * rad]))
        return circle_r * P + pp
    if model == "equirectangular":
        s = Xc / np.linalg.norm(Xc)
        return np.array([math.atan2(s[0], s[2]), math.asin(s[1])]) * fx + pp


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


# scene
N = 4000
if model == "equirectangular":
    d = rng.normal(size=(N, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
    P = d * rng.uniform(4, 8, size=(N, 1))
else:
    P = rng.uniform([-3, -2, -3], [3, 2, 3], size=(N, 3))
NV = 14
views, poses_gt = [], []
for i in range(NV):
    if model == "equirectangular":
        C = np.array([0.6 * math.cos(i * 0.45), 0.1 * math.sin(i), 0.6 * math.sin(i * 0.45)])
        R = rot([0, 1, 0], 0.3 * i) @ rot([1, 0, 0], 0.05 * math.sin(i))
    else:
        a = i * 2 * math.pi / NV * (0.6 if model == "pinhole" else 0.9)
        C = np.array([9 * math.sin(a), 0.5 * math.sin(i), -9 * math.cos(a)])
        if model == "equidistant":
            C = C * 0.5
        # look at origin: camera z axis towards -C
        z = -C / np.linalg.norm(C)
        x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.vstack([x, y, z])  # world->camera rows
    poses_gt.append((R, C))
feats = []
for i, (R, C) in enumerate(poses_gt):
    f = []
    for j in range(N):
        Xc = R @ (P[j] - C)
        px = project(Xc)
        if px is None or not (0 <= px[0] < W and 0 <= px[1] < H):
            continue
        px = px + rng.normal(scale=0.3, size=2)
        f.append((j, px))
    feats.append(f)
ids = [1000 + i for i in range(NV)]
for i in range(NV):
    with open(f"{out}/feat/{ids[i]}.dspsift.feat", "w") as fh:
        for j, px in feats[i]:
            fh.write(f"{px[0]:.4f} {px[1]:.4f} 2.0 0.0\n")
index = [{j: k for k, (j, _) in enumerate(feats[i])} for i in range(NV)]
with open(f"{out}/match/0.matches.txt", "w") as fh:
    for a in range(NV):
        for b in range(a + 1, NV):
            common = [j for j in index[a] if j in index[b]]
            # 0.1 % wrong matches
            pairs = [(index[a][j], index[b][j]) for j in common]
            nb = len(index[b])
            pairs = [(x, int(rng.integers(nb)) if rng.random() < 0.001 else y) for x, y in pairs]
            if len(pairs) < 30:
                continue
            fh.write(f"{ids[a]} {ids[b]}\n1\ndspsift {len(pairs)}\n")
            for x, y in pairs:
                fh.write(f"{x} {y}\n")
f_init = fx * 1.03
fmm = f_init * SW / W
intr = {
    "intrinsicId": "77", "width": str(W), "height": str(H), "sensorWidth": str(SW), "sensorHeight": str(SH),
    "serialNumber": "synthetic", "type": model, "initializationMode": "estimated",
    "initialFocalLength": str(fmm), "focalLength": str(fmm), "pixelRatio": "1", "pixelRatioLocked": "true",
    "offsetLocked": "false", "scaleLocked": "false", "principalPoint": ["0", "0"],
    "distortionLocked": "false", "distortionInitializationMode": "none",
    "distortionParams": ["0"] * len(dparams), "undistortionOffset": ["0", "0"],
    "undistortionParams": [str(x) for x in uparams] if uparams else "",
    "distortionType": dist, "undistortionType": undist, "locked": "false",
}
if undist != "none":
    intr.update({"undistortionDiagonal": str(diag), "pixelAspectRatio": "1", "isDesqueezed": "false", "isLocked": "true"})
if model == "equidistant":
    intr.update({"fisheyeCircleCenterX": str(W / 2), "fisheyeCircleCenterY": str(H / 2), "fisheyeCircleRadius": str(circle_r)})
if model == "equirectangular":
    intr["principalPoint"] = [str(ox), str(oy)]
    intr["focalLength"] = intr["initialFocalLength"] = str(fx * SW / W)
vjs = [{"viewId": str(ids[i]), "poseId": str(ids[i]), "frameId": str(i), "intrinsicId": "77", "path": f"/nonexistent/{i}.jpg",
        "width": str(W), "height": str(H), "metadata": {}} for i in range(NV)]
json.dump({"version": ["1", "2", "12"], "views": vjs, "intrinsics": [intr]}, open(f"{out}/cameraInit.sfm", "w"), indent=1)
gt_intr = dict(intr); gt_intr["focalLength"] = str(fx * SW / W); gt_intr["principalPoint"] = [str(ox), str(oy)]
gt_intr["distortionParams"] = [str(x) for x in dparams]
gt_poses = [{"poseId": str(ids[i]), "pose": {"transform": {"rotation": [str(x) for x in R.T.flatten()], "center": [str(x) for x in C]}, "locked": "false"}} for i, (R, C) in enumerate(poses_gt)]
json.dump({"version": ["1", "2", "12"], "views": vjs, "intrinsics": [gt_intr], "poses": gt_poses}, open(f"{out}/gt.sfm", "w"), indent=1)
print(case, "views", NV, "obs/view", [len(f) for f in feats])
