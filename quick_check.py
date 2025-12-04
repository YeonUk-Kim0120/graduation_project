#!/usr/bin/env python3
"""새 데이터 빠른 분석"""
import numpy as np
from pathlib import Path
import sys

if len(sys.argv) > 1:
    session = Path(sys.argv[1])
else:
    # 최신 세션 찾기
    import glob
    sessions = sorted(glob.glob("session_*"))
    if not sessions:
        print("세션 폴더를 찾을 수 없습니다")
        sys.exit(1)
    session = Path(sessions[-1])

print(f"세션 폴더: {session}")
print("카메라 위치 분석...")
positions = []
for i in range(100):
    try:
        with open(session / f"extrinsics_{i:04d}.txt", 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        T = np.array([[float(x) for x in l.split(',')]for l in lines])
        tx, ty, tz = T[0, 3], T[1, 3], T[2, 3]
        positions.append([tx, ty, tz, i])
    except:
        break

if len(positions) == 0:
    print("❌ extrinsics 파일을 찾을 수 없습니다")
    sys.exit(1)

positions = np.array(positions)
print(f"총 {len(positions)}개 프레임")
print(f"\nX 범위: {positions[:, 0].min():.3f} ~ {positions[:, 0].max():.3f}")
print(f"Y 범위: {positions[:, 1].min():.3f} ~ {positions[:, 1].max():.3f}")
print(f"Z 범위: {positions[:, 2].min():.3f} ~ {positions[:, 2].max():.3f}")

# 원형 궤적인지 확인
if len(positions) > 5:
    center_x = positions[:, 0].mean()
    center_y = positions[:, 1].mean()
    distances = np.sqrt((positions[:, 0] - center_x)**2 + (positions[:, 1] - center_y)**2)
    print(f"\n중심으로부터 거리 (XY 평면):")
    print(f"  평균: {distances.mean():.3f}m")
    print(f"  표준편차: {distances.std():.3f}m")
    
    if distances.std() < 0.1:
        print("  ✅ 원형 궤적처럼 보입니다!")
    else:
        print("  ⚠️  불규칙한 경로입니다")
