#!/usr/bin/env python3
"""
카메라-포인트 거리 분석
각 카메라에서 생성된 포인트들이 얼마나 멀리 떨어져 있는지 확인
"""
import numpy as np
from pathlib import Path

session = Path("session_20251029_014332")

print("=" * 70)
print("카메라-포인트 거리 분석")
print("=" * 70)

# 첫 번째 프레임 분석
frame_idx = 0

# Extrinsics 로드
with open(session / f"extrinsics_{frame_idx:04d}.txt", 'r') as f:
    lines = [l.strip() for l in f if not l.startswith('#')]
T = np.array([[float(x) for x in l.split(',')] for l in lines]).T  # row-major -> column-major

cam_pos = T[:3, 3]
print(f"\n프레임 {frame_idx}:")
print(f"카메라 위치: {cam_pos}")

# Depth 로드
with open(session / f"depth_{frame_idx:04d}.csv", 'r') as f:
    lines = [l.strip() for l in f if not l.startswith('#')]
depth_data = []
for line in lines:
    values = [float(x) for x in line.split(',')]
    depth_data.append(values)
depth = np.array(depth_data, dtype=np.float32)

# Intrinsics 로드
with open(session / f"intrinsics_{frame_idx:04d}.txt", 'r') as f:
    lines = [l.strip() for l in f if not l.startswith('#')]
K = np.zeros((3, 3))
for i, line in enumerate(lines):
    values = [float(x) for x in line.split(',')]
    K[i] = values
K = K.T  # row-major -> column-major (transpose 추가!)

fx = K[1, 0]
fy = -K[0, 1]
cx = K[0, 2]
cy = K[1, 2]

print(f"\nIntrinsics:")
print(f"  fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

# 중심 픽셀의 depth와 변환 확인
h, w = depth.shape
u_center, v_center = w // 2, h // 2
depth_center = depth[v_center, u_center]

print(f"\n중심 픽셀 ({u_center}, {v_center}):")
print(f"  Depth: {depth_center:.3f}m")

# 백프로젝션 (현재 방식: z_cam = -depth)
x_cam_neg = (u_center - cx) * depth_center / fx
y_cam_neg = (v_center - cy) * depth_center / fy
z_cam_neg = -depth_center

point_cam_neg = np.array([x_cam_neg, y_cam_neg, z_cam_neg, 1.0])
point_world_neg = (T @ point_cam_neg)[:3]

print(f"\n현재 방식 (z_cam = -depth):")
print(f"  카메라 좌표: ({x_cam_neg:.3f}, {y_cam_neg:.3f}, {z_cam_neg:.3f})")
print(f"  월드 좌표: ({point_world_neg[0]:.3f}, {point_world_neg[1]:.3f}, {point_world_neg[2]:.3f})")
print(f"  카메라로부터 거리: {np.linalg.norm(point_world_neg - cam_pos):.3f}m")

# 백프로젝션 (반대: z_cam = +depth)
x_cam_pos = (u_center - cx) * depth_center / fx
y_cam_pos = (v_center - cy) * depth_center / fy
z_cam_pos = depth_center

point_cam_pos = np.array([x_cam_pos, y_cam_pos, z_cam_pos, 1.0])
point_world_pos = (T @ point_cam_pos)[:3]

print(f"\n대안 방식 (z_cam = +depth):")
print(f"  카메라 좌표: ({x_cam_pos:.3f}, {y_cam_pos:.3f}, {z_cam_pos:.3f})")
print(f"  월드 좌표: ({point_world_pos[0]:.3f}, {point_world_pos[1]:.3f}, {point_world_pos[2]:.3f})")
print(f"  카메라로부터 거리: {np.linalg.norm(point_world_pos - cam_pos):.3f}m")

# 카메라 Z축 방향 확인
cam_z = T[:3, 2]
print(f"\n카메라 Z축 (뒤쪽 방향): ({cam_z[0]:.3f}, {cam_z[1]:.3f}, {cam_z[2]:.3f})")
print(f"카메라 앞쪽 방향: ({-cam_z[0]:.3f}, {-cam_z[1]:.3f}, {-cam_z[2]:.3f})")

# 포인트가 카메라 앞쪽에 있는지 확인
vec_to_point_neg = point_world_neg - cam_pos
vec_to_point_pos = point_world_pos - cam_pos

dot_neg = np.dot(vec_to_point_neg, -cam_z)  # 앞쪽 방향과 내적
dot_pos = np.dot(vec_to_point_pos, -cam_z)

print(f"\n포인트 위치 확인:")
print(f"  현재 방식: dot product = {dot_neg:.3f} {'✅ 앞쪽' if dot_neg > 0 else '❌ 뒤쪽'}")
print(f"  대안 방식: dot product = {dot_pos:.3f} {'✅ 앞쪽' if dot_pos > 0 else '❌ 뒤쪽'}")

print("\n" + "=" * 70)
print("💡 결론:")
print("=" * 70)

if abs(dot_neg) > abs(dot_pos):
    if dot_neg > 0:
        print("✅ 현재 방식 (z_cam = -depth)이 정확합니다")
        print("   포인트들이 카메라 앞쪽에 올바르게 배치됨")
    else:
        print("❌ z_cam = +depth로 변경해야 합니다")
        print("   현재 포인트들이 카메라 뒤쪽에 생성되고 있음")
else:
    if dot_pos > 0:
        print("❌ z_cam = +depth로 변경해야 합니다")
        print("   현재 포인트들이 카메라 뒤쪽에 생성되고 있음")
    else:
        print("✅ 현재 방식 (z_cam = -depth)이 정확합니다")

# Depth 평균값 확인
valid_depth = depth[depth > 0]
print(f"\nDepth 통계:")
print(f"  평균: {valid_depth.mean():.3f}m")
print(f"  최소: {valid_depth.min():.3f}m")
print(f"  최대: {valid_depth.max():.3f}m")
print(f"\n실제 물컵이 카메라로부터 약 {valid_depth.mean():.1f}m 떨어져 있어야 합니다")
