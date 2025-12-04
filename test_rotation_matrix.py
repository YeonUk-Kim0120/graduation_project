#!/usr/bin/env python3
"""
90도 CW 회전 행렬 올바른 형태 찾기
"""
import numpy as np

# 원본 intrinsics
w, h = 1440, 1920
fx, fy = 1000.0, 1000.0
cx, cy = w / 2, h / 2

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
])

print(f"원본 K (이미지 {h}x{w}):")
print(K)
print(f"fx={fx}, fy={fy}, cx={cx}, cy={cy}")

# 90도 CW 회전 후 이미지: (w_new, h_new) = (h, w) = (1920, 1440)
w_new, h_new = h, w

print(f"\n회전 후 이미지: {h_new}x{w_new}")

# 픽셀 변환: (u, v) → (h - 1 - v, u)
# 더 정확하게는: (u, v) → (v, w - 1 - u) [잘못됨]
# 올바른 변환: (u, v) → (h - 1 - v, u)

# 동차 좌표: [u', v', 1]^T = M @ [u, v, 1]^T
# u' = h - 1 - v
# v' = u

# 행렬 형태:
# [u']   [  0  -1  h-1 ] [u]
# [v'] = [  1   0   0  ] [v]
# [1 ]   [  0   0   1  ] [1]

# 아니면:
# [u']   [  0  -1   h ] [u]
# [v'] = [  1   0   0 ] [v]  
# [1 ]   [  0   0   1 ] [1]
# 이 경우 u' = -v + h, v' = u

print("\n테스트 1: M1 = [[0, -1, h-1], [1, 0, 0], [0, 0, 1]]")
M1 = np.array([
    [0, -1, h - 1],
    [1, 0, 0],
    [0, 0, 1]
])
K1 = M1 @ K
print(f"K1 = M1 @ K:")
print(K1)
print(f"fx'={K1[1,0]}, fy'={-K1[0,1]}, cx'={K1[0,2]}, cy'={K1[1,2]}")

print("\n테스트 2: M2 = [[0, -1, h], [1, 0, 0], [0, 0, 1]]")
M2 = np.array([
    [0, -1, h],
    [1, 0, 0],
    [0, 0, 1]
])
K2 = M2 @ K
print(f"K2 = M2 @ K:")
print(K2)
print(f"fx'={K2[1,0]}, fy'={-K2[0,1]}, cx'={K2[0,2]}, cy'={K2[1,2]}")

# 올바른 cy 계산
# 원본에서 cy = 960 (이미지 세로 중심)
# 회전 후 cy' = w - 1 - cx = 1440 - 1 - 720 = 719? 
# 아니면 cy' = cx = 720?

print("\n\n정확한 변환 확인:")
print(f"원본 이미지 중심 픽셀: (cx, cy) = ({cx}, {cy})")
print(f"90° CW 회전 후:")
print(f"  (cx, cy) → (h - 1 - cy, cx) = ({h - 1 - cy}, {cx})")
print(f"  또는 (h - cy, cx) ≈ ({h - cy}, {cx})")

# 실제로 intrinsics 변환은 어떻게 되어야 하는가?
# 원본: u = fx * X/Z + cx, v = fy * Y/Z + cy
# 회전 후: u' = ?, v' = ?
# 
# 회전: (u, v) → (v, h - u)? 또는 (h - v, u)?
# 일반적인 90° CW: (x, y) → (y, h - x)

print("\n\n일반적인 90° CW 이미지 회전:")
print("픽셀 좌표 변환: (u, v) → (v, w - 1 - u)")
print("여기서 w는 원본 이미지 width")

# 이 경우:
# u' = v
# v' = w - 1 - u

M3 = np.array([
    [0, 1, 0],
    [-1, 0, w - 1],
    [0, 0, 1]
])
print(f"\n테스트 3: M3 = [[0, 1, 0], [-1, 0, w-1], [0, 0, 1]]")
K3 = M3 @ K
print(f"K3 = M3 @ K:")
print(K3)
print(f"fx'={K3[1,0]}, fy'={-K3[0,1]}, cx'={K3[0,2]}, cy'={K3[1,2]}")

M4 = np.array([
    [0, 1, 0],
    [-1, 0, w],
    [0, 0, 1]
])
print(f"\n테스트 4: M4 = [[0, 1, 0], [-1, 0, w], [0, 0, 1]]")
K4 = M4 @ K
print(f"K4 = M4 @ K:")
print(K4)
print(f"fx'={K4[1,0]}, fy'={-K4[0,1]}, cx'={K4[0,2]}, cy'={K4[1,2]}")
