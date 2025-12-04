#!/usr/bin/env python3
"""
ARKit transform 방향 테스트

ARCamera.transform이 Camera-to-World인지 World-to-Camera인지 확인
- Camera-to-World: 카메라 좌표의 점을 월드 좌표로 변환
- World-to-Camera: 월드 좌표의 점을 카메라 좌표로 변환

테스트 방법:
1. 카메라가 원점에서 멀어질 때 translation 값이 커지면 Camera-to-World
2. 카메라가 원점에서 멀어질 때 translation 값이 작아지면 World-to-Camera
"""
import numpy as np
from pathlib import Path

session = Path("session_20251028_021021")

print("프레임별 카메라 위치 (translation):")
print("="*60)

for i in range(20):
    try:
        with open(session / f"extrinsics_{i:04d}.txt", 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        T = np.array([[float(x) for x in l.split(',')]for l in lines])
        
        tx, ty, tz = T[0, 3], T[1, 3], T[2, 3]
        dist = np.sqrt(tx**2 + ty**2 + tz**2)
        
        print(f"Frame {i:2d}: T = [{tx:7.3f}, {ty:7.3f}, {tz:7.3f}], dist = {dist:.3f}m")
    except:
        break

print("\n" + "="*60)
print("분석:")
print("- 값이 계속 증가하면 Camera-to-World (카메라가 원점에서 멀어짐)")
print("- 값이 불규칙하면 World-to-Camera (월드의 원점이 이동)")
