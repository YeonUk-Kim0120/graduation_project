#!/usr/bin/env python3
"""
ARKit 카메라 좌표계 확인

ARKit 문서:
- Camera coordinate system is right-handed
- X-axis points to the right
- Y-axis points up
- Z-axis points backward (away from the scene)

Depth 값은 카메라로부터의 거리 (앞쪽)
따라서 Z-axis가 뒤쪽을 가리키므로, depth는 -Z 방향
"""

print("=" * 70)
print("ARKit 카메라 좌표계 검증")
print("=" * 70)

print("""
ARKit Camera Coordinate System (Right-handed):
┌─────────────────────────────────────┐
│                                     │
│         Y (up)                      │
│         │                           │
│         │                           │
│         │                           │
│         └────── X (right)           │
│        /                            │
│       /                             │
│      Z (backward, away from scene)  │
│                                     │
└─────────────────────────────────────┘

Depth 측정:
- Depth = 카메라 센서로부터 물체까지의 거리
- 물체는 카메라 앞쪽에 있음
- Z-axis는 뒤쪽을 가리킴
- 따라서 depth는 -Z 방향

예시:
- Depth = 2.0m인 물체
- 카메라 좌표: (0, 0, -2.0)
                    ↑
                    Z = -depth
""")

print("\n" + "=" * 70)
print("검증")
print("=" * 70)

print("""
질문: z_cam = depth 인가, z_cam = -depth 인가?

답: z_cam = -depth ✅

이유:
1. ARKit Z-axis는 카메라 뒤쪽을 가리킴 (backward)
2. Depth는 카메라 앞쪽 물체까지의 거리
3. 앞쪽은 -Z 방향
4. 따라서 z_cam = -depth

현재 reconstruct_3d.py Line 127:
    z_cam = -z_valid  ✅ 정확함!
""")

print("\n" + "=" * 70)
print("추가 확인: sceneDepth.depthMap의 값")
print("=" * 70)

print("""
Apple 문서 (ARDepthData):
- depthMap: CVPixelBuffer containing depth information
- Values represent the distance from the camera to objects
- Unit: meters
- Forward direction (앞쪽)

따라서:
- depthMap 값 = 카메라 앞쪽 거리 (positive)
- Camera Z-axis = backward (뒤쪽)
- z_cam = -depthMap ✅
""")

print("\n✅ 결론: z_cam = -z_valid 는 정확합니다!")
