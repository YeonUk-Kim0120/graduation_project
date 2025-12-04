#!/usr/bin/env python3
"""
회전 로직 검증 스크립트

Swift 코드의 회전 로직이 맞는지 확인:
1. Depth 회전: (x,y) → (y, H-1-x) [90° CW]
2. Intrinsics 회전 행렬 M
"""
import numpy as np

print("=" * 60)
print("1️⃣  Depth 회전 검증 (90° CW)")
print("=" * 60)

# 원본 depth 맵 (예: 3x4)
# Swift: w=4, h=3
original = np.array([
    [1, 2, 3, 4],    # y=0
    [5, 6, 7, 8],    # y=1
    [9, 10, 11, 12]  # y=2
], dtype=float)

h, w = original.shape
print(f"원본 depth ({h}x{w}):")
print(original)

# Swift 회전 로직: (x,y) → (y, H-1-x)
# 회전 후 크기: rw=h, rh=w
rw, rh = h, w
rotated_swift = np.zeros((rh, rw))

for y in range(rh):
    for x in range(rw):
        # Swift: d = orig[rw - 1 - x][y]
        # orig는 [h][w] 배열이고, rw=h이므로
        # d = orig[h - 1 - x][y]
        rotated_swift[y, x] = original[rw - 1 - x, y]

print(f"\nSwift 로직으로 회전 ({rh}x{rw}):")
print(rotated_swift)

# 올바른 90° CW 회전 (numpy 검증)
rotated_correct = np.rot90(original, k=-1)  # k=-1은 시계방향(CW)
print(f"\nNumPy rot90(k=-1) 결과 ({rotated_correct.shape[0]}x{rotated_correct.shape[1]}):")
print(rotated_correct)

if np.allclose(rotated_swift, rotated_correct):
    print("\n✅ Swift 회전 로직이 정확합니다!")
else:
    print("\n❌ Swift 회전 로직에 문제가 있습니다!")
    print("\n차이:")
    print(rotated_swift - rotated_correct)

print("\n" + "=" * 60)
print("2️⃣  Intrinsics 회전 검증 (90° CW)")
print("=" * 60)

# 원본 intrinsics (세로 1920, 가로 1440)
w_orig, h_orig = 1440, 1920
fx, fy = 1000.0, 1000.0
cx, cy = w_orig / 2, h_orig / 2

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
])

print(f"원본 K ({h_orig}x{w_orig}):")
print(K)

# Swift 회전 행렬 M (90° CW)
# M = [[0, -1, h],
#      [1,  0, 0],
#      [0,  0, 1]]
M = np.array([
    [0, -1, h_orig],
    [1, 0, 0],
    [0, 0, 1]
])

print(f"\n회전 행렬 M (90° CW):")
print(M)

K_rotated = M @ K
print(f"\n회전된 K' = M @ K:")
print(K_rotated)

# 회전 후 이미지 크기
w_rot, h_rot = h_orig, w_orig  # 90도 회전하면 width↔height 교환
print(f"\n회전 후 이미지: ({h_rot}x{w_rot})")
print(f"fx' = K'[1,0] = {K_rotated[1, 0]:.2f}")
print(f"fy' = -K'[0,1] = {-K_rotated[0, 1]:.2f}")
print(f"cx' = K'[0,2] = {K_rotated[0, 2]:.2f}")
print(f"cy' = K'[1,2] = {K_rotated[1, 2]:.2f}")

# 예상값 검증
# 90° CW 회전 시:
# (u, v) → (v, h-1-u)
# fx' = fy (세로 focal length가 가로로)
# fy' = fx (가로 focal length가 세로로)
# cx' = cy (세로 center가 가로로)
# cy' = h - 1 - cx ≈ h - cx (가로 center가 세로 반대편으로)

expected_fx = fy
expected_fy = fx
expected_cx = cy
expected_cy = h_orig - cx

print(f"\n예상값:")
print(f"fx' = {expected_fx:.2f} (원래 fy)")
print(f"fy' = {expected_fy:.2f} (원래 fx)")
print(f"cx' = {expected_cx:.2f} (원래 cy)")
print(f"cy' = {expected_cy:.2f} (h - 원래 cx)")

# Python 코드에서 사용하는 방식
fx_python = K_rotated[1, 0]
fy_python = -K_rotated[0, 1]
cx_python = K_rotated[0, 2]
cy_python = K_rotated[1, 2]

print(f"\nPython 추출 방식:")
print(f"fx = K[1,0] = {fx_python:.2f}")
print(f"fy = -K[0,1] = {fy_python:.2f}")
print(f"cx = K[0,2] = {cx_python:.2f}")
print(f"cy = K[1,2] = {cy_python:.2f}")

if (abs(fx_python - expected_fx) < 1 and
    abs(fy_python - expected_fy) < 1 and
    abs(cx_python - expected_cx) < 1 and
    abs(cy_python - expected_cy) < 1):
    print("\n✅ Intrinsics 회전 및 추출 로직이 정확합니다!")
else:
    print("\n❌ Intrinsics 회전 또는 추출에 문제가 있습니다!")

print("\n" + "=" * 60)
print("3️⃣  최종 정리")
print("=" * 60)
print("""
Swift 코드 검증 결과:

1. RGB 저장: ✅ UIImage orientation: .right (90° CW)
2. Depth 저장: orig[rw-1-x][y]로 90° CW 회전
3. Intrinsics: M @ K로 회전 보정 적용
4. Extrinsics: 회전 무관, 그대로 저장
5. 모든 행렬: column-major → row-major 변환

Python 재구성 코드:
- fx = K[1,0], fy = -K[0,1], cx = K[0,2], cy = K[1,2]
- 백프로젝션: (u-cx)*z/fx, (v-cy)*z/fy, z
- Camera→World: T @ points_cam (T는 Camera-to-World)
""")
