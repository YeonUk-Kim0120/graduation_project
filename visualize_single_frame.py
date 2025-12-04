#!/usr/bin/env python3
"""
단일 프레임 시각화
카메라 포즈와 해당 프레임의 포인트 클라우드만 표시
"""
import numpy as np
import open3d as o3d
import cv2
from pathlib import Path
import argparse


def load_intrinsics(session_folder, index):
    """Intrinsics 파일 로드"""
    intrinsics_file = session_folder / f"intrinsics_{index:04d}.txt"
    with open(intrinsics_file, 'r') as f:
        lines = [line.strip() for line in f if not line.startswith('#')]
    
    K = np.zeros((3, 3))
    for i, line in enumerate(lines):
        values = [float(x) for x in line.split(',')]
        K[i] = values
    
    return K


def load_extrinsics(session_folder, index):
    """Extrinsics 파일 로드"""
    extrinsics_file = session_folder / f"extrinsics_{index:04d}.txt"
    with open(extrinsics_file, 'r') as f:
        lines = [line.strip() for line in f if not line.startswith('#')]
    
    T = np.zeros((4, 4))
    for i, line in enumerate(lines):
        values = [float(x) for x in line.split(',')]
        T[i] = values
    
    return T


def load_depth(session_folder, index):
    """Depth CSV 파일 로드"""
    depth_file = session_folder / f"depth_{index:04d}.csv"
    with open(depth_file, 'r') as f:
        lines = [line.strip() for line in f if not line.startswith('#')]
    
    depth_data = []
    for line in lines:
        values = [float(x) for x in line.split(',')]
        depth_data.append(values)
    
    return np.array(depth_data, dtype=np.float32)


def load_rgb(session_folder, index):
    """RGB 이미지 로드"""
    rgb_file = session_folder / f"rgb_{index:04d}.jpg"
    rgb = cv2.imread(str(rgb_file))
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    return rgb


def depth_to_pointcloud(depth, rgb, K, T):
    """Depth 맵을 3D 포인트 클라우드로 변환"""
    h, w = depth.shape
    
    # Intrinsics 파라미터 추출
    fx = K[1, 0]
    fy = -K[0, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    print(f"\nIntrinsics 파라미터:")
    print(f"  fx = {fx:.2f}")
    print(f"  fy = {fy:.2f}")
    print(f"  cx = {cx:.2f}")
    print(f"  cy = {cy:.2f}")
    
    # Intrinsics는 회전된 RGB 이미지 (1440x1920) 기준
    # Depth는 256x192이므로 스케일링 필요
    rgb_h_rotated, rgb_w_rotated = 1920, 1440  # 회전 후 RGB 크기
    scale_x = w / rgb_w_rotated
    scale_y = h / rgb_h_rotated
    
    fx = fx * scale_x
    fy = fy * scale_y
    cx = cx * scale_x
    cy = cy * scale_y
    
    print(f"\nIntrinsics (scaled to depth {w}x{h}):")
    print(f"  fx = {fx:.2f}")
    print(f"  fy = {fy:.2f}")
    print(f"  cx = {cx:.2f}")
    print(f"  cy = {cy:.2f}")
    
    # 픽셀 좌표 그리드 생성
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    # 유효한 depth 값만 선택
    valid_mask = (depth > 0) & (depth < 10.0)
    
    u_valid = u[valid_mask]
    v_valid = v[valid_mask]
    z_valid = depth[valid_mask]
    
    print(f"\n유효한 포인트: {len(z_valid):,}개")
    print(f"Depth 범위: {z_valid.min():.3f}m ~ {z_valid.max():.3f}m")
    
    # 카메라 좌표계로 변환 (백프로젝션)
    x_cam = (u_valid - cx) * z_valid / fx
    y_cam = (v_valid - cy) * z_valid / fy
    z_cam = -z_valid  # ARKit Z축은 backward
    
    # 카메라 좌표계 포인트 (homogeneous coordinates)
    points_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(x_cam)], axis=1)
    
    # Camera-to-World 변환
    points_world = (T @ points_cam.T).T[:, :3]
    
    # RGB 색상 추출
    colors = rgb[valid_mask] / 255.0
    
    # Open3D PointCloud 생성
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_world)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    return pcd


def visualize_frame(session_folder, frame_index):
    """단일 프레임 시각화"""
    print("=" * 70)
    print(f"프레임 {frame_index} 시각화")
    print("=" * 70)
    
    # 데이터 로드
    K = load_intrinsics(session_folder, frame_index)
    T = load_extrinsics(session_folder, frame_index)
    depth = load_depth(session_folder, frame_index)
    rgb = load_rgb(session_folder, frame_index)
    
    print(f"\nRGB 크기: {rgb.shape}")
    print(f"Depth 크기: {depth.shape}")
    
    # Depth와 RGB 해상도 맞추기
    if depth.shape != rgb.shape[:2]:
        rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]))
    
    # 포인트 클라우드 생성
    pcd = depth_to_pointcloud(depth, rgb, K, T)
    
    # 카메라 위치
    cam_pos = T[:3, 3]
    print(f"\n카메라 위치: ({cam_pos[0]:.3f}, {cam_pos[1]:.3f}, {cam_pos[2]:.3f})")
    
    # 포인트 클라우드 중심
    points = np.asarray(pcd.points)
    pcd_center = points.mean(axis=0)
    print(f"포인트 클라우드 중심: ({pcd_center[0]:.3f}, {pcd_center[1]:.3f}, {pcd_center[2]:.3f})")
    
    # 카메라-포인트 클라우드 거리
    distance = np.linalg.norm(pcd_center - cam_pos)
    print(f"카메라와 포인트 클라우드 중심 거리: {distance:.3f}m")
    
    # 카메라 좌표계 기준으로 포인트 클라우드 중심 위치 확인
    print(f"\n📍 카메라 좌표계 기준 분석:")
    R = T[:3, :3]
    
    # 카메라 축 방향
    cam_x = R[:, 0]  # X축 (오른쪽)
    cam_y = R[:, 1]  # Y축 (위)
    cam_z = R[:, 2]  # Z축 (뒤쪽, backward)
    
    print(f"카메라 X축 방향: ({cam_x[0]:.3f}, {cam_x[1]:.3f}, {cam_x[2]:.3f})")
    print(f"카메라 Y축 방향: ({cam_y[0]:.3f}, {cam_y[1]:.3f}, {cam_y[2]:.3f})")
    print(f"카메라 Z축 방향(뒤쪽): ({cam_z[0]:.3f}, {cam_z[1]:.3f}, {cam_z[2]:.3f})")
    
    # 카메라에서 포인트 클라우드 중심으로의 벡터
    vec_to_pcd = pcd_center - cam_pos
    
    # 각 축 방향으로의 projection
    proj_x = np.dot(vec_to_pcd, cam_x)
    proj_y = np.dot(vec_to_pcd, cam_y)
    proj_z = np.dot(vec_to_pcd, cam_z)
    
    print(f"\n포인트 클라우드 중심의 카메라 좌표계 위치:")
    print(f"  X 방향(오른쪽): {proj_x:+.3f}m")
    print(f"  Y 방향(위): {proj_y:+.3f}m")
    print(f"  Z 방향: {proj_z:+.3f}m (양수=뒤쪽, 음수=앞쪽)")
    print(f"  → {'카메라 뒤쪽' if proj_z > 0 else '카메라 앞쪽'} {abs(proj_z):.3f}m")
    
    # Z축 앞쪽 방향(음수)이면서 X, Y는 0에 가까워야 함
    if proj_z < 0 and abs(proj_x) < 0.1 and abs(proj_y) < 0.1:
        print(f"  ✅ 포인트 클라우드가 카메라 정면에 잘 정렬되어 있습니다!")
    elif proj_z < 0:
        print(f"  ⚠️  포인트 클라우드가 카메라 앞쪽이지만 중심에서 벗어나 있습니다")
        print(f"     X 편차: {proj_x:.3f}m, Y 편차: {proj_y:.3f}m")
    else:
        print(f"  ❌ 포인트 클라우드가 카메라 뒤쪽에 있습니다!")
    
    # 시각화 준비
    geometries = []
    
    # 포인트 클라우드
    geometries.append(pcd)
    
    # 월드 좌표축 (원점)
    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.3, origin=[0, 0, 0]
    )
    geometries.append(world_frame)
    
    # 카메라 좌표 프레임
    cam_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.15, origin=cam_pos
    )
    cam_frame.rotate(R, center=cam_pos)
    geometries.append(cam_frame)
    
    # 카메라 위치 표시
    cam_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.05)
    cam_sphere.translate(cam_pos)
    cam_sphere.paint_uniform_color([1, 0, 0])  # 빨간색
    geometries.append(cam_sphere)
    
    # 포인트 클라우드 중심 표시
    pcd_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
    pcd_sphere.translate(pcd_center)
    pcd_sphere.paint_uniform_color([0, 1, 0])  # 녹색
    geometries.append(pcd_sphere)
    
    # 카메라-포인트 클라우드 중심 연결선
    line_points = np.array([cam_pos, pcd_center])
    lines = np.array([[0, 1]])
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(line_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([[1, 1, 0]])  # 노란색
    geometries.append(line_set)
    
    # Z축 방향 직선 표시 (카메라에서 뒤쪽으로)
    z_line_end = cam_pos + cam_z * distance
    z_line_points = np.array([cam_pos, z_line_end])
    z_line = o3d.geometry.LineSet()
    z_line.points = o3d.utility.Vector3dVector(z_line_points)
    z_line.lines = o3d.utility.Vector2iVector([[0, 1]])
    z_line.colors = o3d.utility.Vector3dVector([[0, 0, 1]])  # 파란색
    geometries.append(z_line)
    
    print("\n" + "=" * 70)
    print("시각화:")
    print("  - 빨간 구: 카메라 위치")
    print("  - 녹색 구: 포인트 클라우드 중심")
    print("  - 노란 선: 카메라→포인트 클라우드 중심")
    print("  - 파란 선: 카메라 Z축 방향 (뒤쪽)")
    print("  - 카메라 RGB 축: X=빨강(오른쪽), Y=초록(위), Z=파랑(뒤쪽)")
    print("=" * 70)
    
    # 시각화
    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"Frame {frame_index} Visualization",
        width=1280,
        height=720,
        point_show_normal=False
    )


def main():
    parser = argparse.ArgumentParser(description="단일 프레임 시각화")
    parser.add_argument(
        "session_folder",
        type=str,
        help="세션 폴더 경로"
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="시각화할 프레임 인덱스 (기본값: 0)"
    )
    
    args = parser.parse_args()
    
    session_folder = Path(args.session_folder)
    visualize_frame(session_folder, args.frame)


if __name__ == "__main__":
    main()
