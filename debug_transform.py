#!/usr/bin/env python3
"""
디버그: 카메라 좌표계에서 포인트 위치 확인
"""

import numpy as np
from pathlib import Path

# 데이터 로드
session = Path("session_20251029_014332")
frame_idx = 5

# Intrinsics
K_file = session / f"intrinsics_{frame_idx:04d}.txt"
with open(K_file) as f:
    lines = [l.strip() for l in f if not l.startswith('#')]
K = np.array([[float(x) for x in l.split(',')] for l in lines])

# Extrinsics
T_file = session / f"extrinsics_{frame_idx:04d}.txt"
with open(T_file) as f:
    lines = [l.strip() for l in f if not l.startswith('#')]
T = np.array([[float(x) for x in l.split(',')] for l in lines])

# Depth
depth = np.loadtxt(session / f"depth_{frame_idx:04d}.csv", delimiter=',')
h, w = depth.shape

print(f"Depth 크기: {w} x {h}")
print(f"Intrinsics (원본):\n{K}\n")
print(f"Extrinsics (Camera-to-World):\n{T}\n")

# Intrinsics 파라미터
fx = K[1, 0]
fy = -K[0, 1]
cx = K[0, 2]
cy = K[1, 2]

# 스케일링
rgb_h_rotated, rgb_w_rotated = 1920, 1440
scale_x = w / rgb_w_rotated
scale_y = h / rgb_h_rotated
fx *= scale_x
fy *= scale_y
cx *= scale_x
cy *= scale_y

print(f"Intrinsics (scaled): fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}\n")

# 중심 픽셀의 depth 값
u_center, v_center = w // 2, h // 2
z_center = depth[v_center, u_center]

print(f"중심 픽셀 ({u_center}, {v_center}), depth = {z_center:.3f}m")

# 카메라 좌표계로 변환
x_cam = (u_center - cx) * z_center / fx
y_cam = (v_center - cy) * z_center / fy
z_cam_neg = -z_center  # 원래 버전
z_cam_pos = +z_center  # 반전 버전

print(f"\n카메라 좌표 (z_cam = -z):")
print(f"  ({x_cam:.3f}, {y_cam:.3f}, {z_cam_neg:.3f})")

print(f"\n카메라 좌표 (z_cam = +z):")
print(f"  ({x_cam:.3f}, {y_cam:.3f}, {z_cam_pos:.3f})")

# 월드 좌표로 변환
point_cam_neg = np.array([x_cam, y_cam, z_cam_neg, 1])
point_cam_pos = np.array([x_cam, y_cam, z_cam_pos, 1])

point_world_neg = (T @ point_cam_neg)[:3]
point_world_pos = (T @ point_cam_pos)[:3]

camera_pos = T[:3, 3]

print(f"\n카메라 위치 (world): {camera_pos}")
print(f"\n월드 좌표 (z_cam=-z): {point_world_neg}")
print(f"월드 좌표 (z_cam=+z): {point_world_pos}")

# 카메라 앞쪽 방향
camera_forward = -T[:3, 2]  # -Z축 = 앞쪽
print(f"\n카메라 앞쪽 방향: {camera_forward}")

# 카메라→포인트 방향
vec_neg = point_world_neg - camera_pos
vec_pos = point_world_pos - camera_pos

dot_neg = np.dot(vec_neg, camera_forward)
dot_pos = np.dot(vec_pos, camera_forward)

print(f"\n카메라→포인트 내적 (z=-z): {dot_neg:.3f} {'(앞쪽)' if dot_neg > 0 else '(뒤쪽)'}")
print(f"카메라→포인트 내적 (z=+z): {dot_pos:.3f} {'(앞쪽)' if dot_pos > 0 else '(뒤쪽)'}")
