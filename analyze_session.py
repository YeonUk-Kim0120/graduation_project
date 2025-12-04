#!/usr/bin/env python3
"""
재구성 결과 분석
"""
import numpy as np
from pathlib import Path
import sys

if len(sys.argv) > 1:
    session = Path(sys.argv[1])
else:
    import glob
    sessions = sorted(glob.glob("session_*"))
    session = Path(sessions[-1])

print("=" * 70)
print(f"📊 세션 분석: {session}")
print("=" * 70)

# 프레임 개수
import glob
rgb_files = sorted(session.glob("rgb_*.jpg"))
print(f"\n총 프레임: {len(rgb_files)}개")

# 카메라 궤적 분석
print("\n📷 카메라 궤적:")
positions = []
for i in range(len(rgb_files)):
    try:
        with open(session / f"extrinsics_{i:04d}.txt", 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        T = np.array([[float(x) for x in l.split(',')]for l in lines])
        tx, ty, tz = T[0, 3], T[1, 3], T[2, 3]
        positions.append([tx, ty, tz])
        
        if i < 3 or i >= len(rgb_files) - 1:
            print(f"  프레임 {i:2d}: ({tx:7.3f}, {ty:7.3f}, {tz:7.3f})")
    except:
        break

if len(positions) > 3:
    print(f"  ...")

positions = np.array(positions)

print(f"\n위치 범위:")
print(f"  X: {positions[:, 0].min():.3f} ~ {positions[:, 0].max():.3f} (변화: {positions[:, 0].max() - positions[:, 0].min():.3f}m)")
print(f"  Y: {positions[:, 1].min():.3f} ~ {positions[:, 1].max():.3f} (변화: {positions[:, 1].max() - positions[:, 1].min():.3f}m)")
print(f"  Z: {positions[:, 2].min():.3f} ~ {positions[:, 2].max():.3f} (변화: {positions[:, 2].max() - positions[:, 2].min():.3f}m)")

# 이동 거리
total_distance = 0
for i in range(1, len(positions)):
    dist = np.linalg.norm(positions[i] - positions[i-1])
    total_distance += dist

print(f"\n총 이동 거리: {total_distance:.3f}m")
print(f"평균 프레임 간 거리: {total_distance / (len(positions) - 1):.3f}m")

# 원형 궤적 검사
center = positions.mean(axis=0)
distances_from_center = np.linalg.norm(positions - center, axis=1)
print(f"\n중심으로부터 거리:")
print(f"  평균: {distances_from_center.mean():.3f}m")
print(f"  표준편차: {distances_from_center.std():.3f}m")

if distances_from_center.std() < 0.1:
    print("  ✅ 원형 궤적으로 보입니다")
else:
    print("  ⚠️  불규칙한 궤적입니다")

# XY 평면에서의 각도 변화
xy_positions = positions[:, :2] - center[:2]
angles = np.arctan2(xy_positions[:, 1], xy_positions[:, 0]) * 180 / np.pi
angle_coverage = angles.max() - angles.min()
print(f"\nXY 평면 각도 커버리지: {angle_coverage:.1f}도")

if angle_coverage > 300:
    print("  ✅ 360도에 가까운 커버리지")
elif angle_coverage > 180:
    print("  ⚠️  180도 이상이지만 완전하지 않음")
else:
    print("  ❌ 각도 커버리지 부족 (360도 촬영 필요)")

# Depth 데이터 확인
print("\n📏 Depth 데이터 샘플 (프레임 0):")
try:
    with open(session / "depth_0000.csv", 'r') as f:
        lines = [l.strip() for l in f if not l.startswith('#')]
    depth_data = []
    for line in lines[:5]:  # 처음 5줄만
        values = [float(x) for x in line.split(',')]
        depth_data.append(values[:5])  # 처음 5열만
    
    depth_array = np.array(depth_data)
    print(f"  샘플 값 (좌상단 5x5):")
    print(depth_array)
    
    # 전체 depth 통계
    all_lines = []
    for line in lines:
        values = [float(x) for x in line.split(',')]
        all_lines.extend(values)
    all_depth = np.array(all_lines)
    valid_depth = all_depth[all_depth > 0]
    
    print(f"\n  Depth 통계 (유효값만):")
    print(f"    최소: {valid_depth.min():.3f}m")
    print(f"    최대: {valid_depth.max():.3f}m")
    print(f"    평균: {valid_depth.mean():.3f}m")
    print(f"    유효 비율: {len(valid_depth) / len(all_depth) * 100:.1f}%")
except Exception as e:
    print(f"  ⚠️  Depth 데이터 읽기 실패: {e}")

print("\n" + "=" * 70)
print("💡 권장사항:")
print("=" * 70)

if angle_coverage < 300:
    print("⚠️  물컵 주변을 360도 완전히 돌면서 촬영하세요")
if distances_from_center.std() > 0.15:
    print("⚠️  카메라를 일정한 거리를 유지하며 원형으로 이동하세요")
if total_distance < 1.0:
    print("⚠️  더 넓은 범위에서 촬영하세요 (반경 30-50cm 권장)")
if len(rgb_files) < 20:
    print("⚠️  더 많은 프레임을 캡처하세요 (24-36장 권장)")
