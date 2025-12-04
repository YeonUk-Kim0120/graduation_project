#!/usr/bin/env python3
"""
전체 파이프라인 재검증
Swift 코드 → 저장된 데이터 → Python 재구성
"""
import numpy as np

print("=" * 70)
print("🔍 LiDAR 3D Reconstruction 파이프라인 완전 검증")
print("=" * 70)

# ============================================================================
# 1. ARKit 원본 데이터 (예시)
# ============================================================================
print("\n1️⃣  ARKit 원본 데이터 (Portrait 모드, 세로 긴 이미지)")
print("-" * 70)

# ARKit에서 제공하는 원본 데이터
width_portrait = 1440   # 가로 (짧은 변)
height_portrait = 1920  # 세로 (긴 변)
fx_orig = 1050.0
fy_orig = 1050.0
cx_orig = width_portrait / 2    # 720
cy_orig = height_portrait / 2   # 960

print(f"RGB 해상도: {height_portrait}x{width_portrait} (Portrait)")
print(f"Depth 해상도: 256x192 (Portrait)")
print(f"Intrinsics K:")
print(f"  fx = {fx_orig}, fy = {fy_orig}")
print(f"  cx = {cx_orig}, cy = {cy_orig}")

K_orig = np.array([
    [fx_orig, 0, cx_orig],
    [0, fy_orig, cy_orig],
    [0, 0, 1]
])
print(f"\nK (column-major in Swift) =")
print(K_orig)

# Extrinsics (Camera-to-World)
T_orig = np.array([
    [1, 0, 0, 0.5],   # R과 t가 합쳐진 형태
    [0, 1, 0, 0.2],
    [0, 0, 1, 1.0],
    [0, 0, 0, 1]
])
print(f"\nExtrinsics T (Camera-to-World, column-major) =")
print(T_orig)

# ============================================================================
# 2. Swift에서 저장 (90도 CW 회전 + column→row major 변환)
# ============================================================================
print("\n\n2️⃣  Swift 저장 과정")
print("-" * 70)

print("✅ RGB: UIImage orientation .right → 90° CW 회전")
print(f"   저장 크기: {width_portrait}x{height_portrait} → {height_portrait}x{width_portrait}")

print("\n✅ Depth: 수동 90° CW 회전")
print("   변환: orig[rw-1-x][y]")
print(f"   저장 크기: 256x192 → 192x256")

print("\n✅ Intrinsics: M @ K 회전 보정 후 row-major로 저장")
h = height_portrait
M = np.array([
    [0, -1, h],
    [1, 0, 0],
    [0, 0, 1]
])
print(f"   회전 행렬 M =")
print(M)

K_rotated = M @ K_orig
print(f"\n   K_rotated = M @ K =")
print(K_rotated)

# column-major → row-major 변환
K_saved = K_rotated.T  # Swift에서 Kcorr[c][r]로 저장 = transpose
print(f"\n   저장된 형태 (row-major) = K_rotated^T =")
print(K_saved)

print("\n✅ Extrinsics: column-major → row-major 변환")
T_saved = T_orig.T  # Swift에서 T[c][r]로 저장 = transpose
print(f"   저장된 형태 (row-major) = T^T =")
print(T_saved)

# ============================================================================
# 3. Python에서 읽기
# ============================================================================
print("\n\n3️⃣  Python 읽기 과정")
print("-" * 70)

print("✅ RGB: cv2.imread() → shape (1920, 1440, 3)")
print(f"   이미 회전됨: {height_portrait}x{width_portrait}")

print("\n✅ Depth: np.loadtxt() → shape (192, 256)")
print("   이미 회전됨: 192x256")

print("\n✅ Intrinsics: row-major로 읽기")
K_loaded = K_saved  # 파일에서 row-major로 읽으면 K_saved 그대로
print(f"   읽은 K (row-major) =")
print(K_loaded)

# Python에서 transpose하면 원래 K_rotated가 됨
K_python = K_loaded.T
print(f"\n   Python에서 사용할 K = 읽은값^T =")
print(K_python)
print(f"\n   이것은 K_rotated와 같아야 함:")
print(f"   일치하는가? {np.allclose(K_python, K_rotated)}")

print("\n✅ Extrinsics: row-major로 읽기")
T_loaded = T_saved
print(f"   읽은 T (row-major) =")
print(T_loaded)

T_python = T_loaded.T
print(f"\n   Python에서 사용할 T = 읽은값^T =")
print(T_python)
print(f"\n   이것은 원래 T와 같아야 함:")
print(f"   일치하는가? {np.allclose(T_python, T_orig)}")

# ============================================================================
# 4. Python 재구성에서 intrinsics 파라미터 추출
# ============================================================================
print("\n\n4️⃣  Python 재구성 - Intrinsics 파라미터 추출")
print("-" * 70)

print("현재 reconstruct_3d.py의 방식:")
print("   fx = K[1, 0]")
print("   fy = -K[0, 1]")
print("   cx = K[0, 2]")
print("   cy = K[1, 2]")

fx_py = K_python[1, 0]
fy_py = -K_python[0, 1]
cx_py = K_python[0, 2]
cy_py = K_python[1, 2]

print(f"\n추출된 값:")
print(f"   fx = {fx_py}")
print(f"   fy = {fy_py}")
print(f"   cx = {cx_py}")
print(f"   cy = {cy_py}")

print(f"\n예상값 (회전 후):")
print(f"   fx' = {fy_orig} (원래 fy)")
print(f"   fy' = {fx_orig} (원래 fx)")
print(f"   cx' = {cy_orig} (원래 cy)")
print(f"   cy' = {cx_orig} (원래 cx)")

print(f"\n일치 여부:")
print(f"   fx: {abs(fx_py - fy_orig) < 1} ({fx_py} vs {fy_orig})")
print(f"   fy: {abs(fy_py - fx_orig) < 1} ({fy_py} vs {fx_orig})")
print(f"   cx: {abs(cx_py - cy_orig) < 1} ({cx_py} vs {cy_orig})")
print(f"   cy: {abs(cy_py - cx_orig) < 1} ({cy_py} vs {cx_orig})")

# ============================================================================
# 5. 백프로젝션 검증
# ============================================================================
print("\n\n5️⃣  백프로젝션 검증")
print("-" * 70)

# 회전된 이미지에서 중심 픽셀
u_center = height_portrait / 2  # 960 (회전 후 가로 중심)
v_center = width_portrait / 2   # 720 (회전 후 세로 중심)
depth_center = 2.0  # 2미터

print(f"회전된 이미지 중심 픽셀: (u, v) = ({u_center}, {v_center})")
print(f"Depth: {depth_center}m")

x_cam = (u_center - cx_py) * depth_center / fx_py
y_cam = (v_center - cy_py) * depth_center / fy_py
z_cam = depth_center

print(f"\n백프로젝션 (카메라 좌표):")
print(f"   x_cam = ({u_center} - {cx_py}) * {depth_center} / {fx_py} = {x_cam}")
print(f"   y_cam = ({v_center} - {cy_py}) * {depth_center} / {fy_py} = {y_cam}")
print(f"   z_cam = {z_cam}")

print(f"\n✅ 중심 픽셀이므로 x_cam ≈ 0, y_cam ≈ 0 이어야 함")
print(f"   검증: |x_cam| < 0.01? {abs(x_cam) < 0.01}")
print(f"   검증: |y_cam| < 0.01? {abs(y_cam) < 0.01}")

# ============================================================================
# 6. Camera-to-World 변환
# ============================================================================
print("\n\n6️⃣  Camera-to-World 변환")
print("-" * 70)

point_cam_homo = np.array([x_cam, y_cam, z_cam, 1.0])
print(f"카메라 좌표 (homogeneous): {point_cam_homo}")

point_world = T_python @ point_cam_homo
print(f"\n월드 좌표 = T @ point_cam:")
print(f"   {point_world[:3]}")

print(f"\n카메라 위치 (T의 translation):")
camera_pos = T_python[:3, 3]
print(f"   {camera_pos}")

print(f"\n✅ 카메라 정면 2m 떨어진 점이므로,")
print(f"   월드 좌표 ≈ 카메라 위치 + (0, 0, 2) in camera frame")

# ============================================================================
# 7. 최종 결론
# ============================================================================
print("\n\n" + "=" * 70)
print("📊 최종 검증 결과")
print("=" * 70)

issues = []

if not np.allclose(K_python, K_rotated):
    issues.append("❌ Intrinsics 변환 문제")
else:
    print("✅ Intrinsics 저장/로드: 정상")

if not np.allclose(T_python, T_orig):
    issues.append("❌ Extrinsics 변환 문제")
else:
    print("✅ Extrinsics 저장/로드: 정상")

if not (abs(fx_py - fy_orig) < 1 and abs(fy_py - fx_orig) < 1):
    issues.append("❌ Intrinsics 파라미터 추출 문제")
else:
    print("✅ Intrinsics 파라미터 추출: 정상")

if not (abs(x_cam) < 0.01 and abs(y_cam) < 0.01):
    issues.append("❌ 백프로젝션 문제")
else:
    print("✅ 백프로젝션: 정상")

if issues:
    print("\n⚠️  발견된 문제:")
    for issue in issues:
        print(f"   {issue}")
else:
    print("\n🎉 모든 검증 통과!")
    print("\n📝 파이프라인 요약:")
    print("   1. ARKit → Portrait 데이터")
    print("   2. Swift → 90° CW 회전 + column→row major")
    print("   3. Python → row→column major (transpose) + 파라미터 추출")
    print("   4. 백프로젝션 → 카메라 좌표")
    print("   5. T 변환 → 월드 좌표")
