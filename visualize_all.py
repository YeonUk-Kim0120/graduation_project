#!/usr/bin/env python3
"""
포인트 클라우드 + 카메라 궤적 통합 시각화
"""

import numpy as np
import open3d as o3d
from pathlib import Path
import argparse

def load_extrinsics(session_folder):
    """모든 프레임의 extrinsics 로드"""
    session_folder = Path(session_folder)
    extrinsics_files = sorted(session_folder.glob("extrinsics_*.txt"))
    
    camera_poses = []
    for ext_file in extrinsics_files:
        with open(ext_file, 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        T = np.array([[float(x) for x in l.split(',')] for l in lines])
        camera_poses.append(T)
    
    return camera_poses

def create_camera_frustum(T, size=0.1, color=[1, 0, 0]):
    """카메라 frustum 생성"""
    # 카메라 로컬 좌표계의 frustum 꼭짓점
    points = np.array([
        [0, 0, 0],           # 카메라 중심
        [-size, -size, -size*2],  # 좌하
        [size, -size, -size*2],   # 우하
        [size, size, -size*2],    # 우상
        [-size, size, -size*2],   # 좌상
    ])
    
    # 월드 좌표계로 변환
    points_h = np.hstack([points, np.ones((len(points), 1))])
    points_world = (T @ points_h.T).T[:, :3]
    
    # LineSet 생성
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],  # 중심에서 각 모서리로
        [1, 2], [2, 3], [3, 4], [4, 1],  # 사각형
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points_world)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in lines])
    
    return line_set

def create_camera_trajectory(poses, color=[0, 1, 0]):
    """카메라 궤적 라인 생성"""
    positions = [T[:3, 3] for T in poses]
    
    lines = [[i, i+1] for i in range(len(positions)-1)]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(positions)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in lines])
    
    return line_set

def main():
    parser = argparse.ArgumentParser(description="포인트 클라우드 + 카메라 궤적 시각화")
    parser.add_argument("session_folder", help="세션 폴더 경로")
    parser.add_argument("--point_cloud", default="output.ply", help="포인트 클라우드 파일")
    parser.add_argument("--frustum_size", type=float, default=0.1, help="카메라 frustum 크기")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("📸 포인트 클라우드 + 카메라 궤적 시각화")
    print("=" * 70)
    
    # 포인트 클라우드 로드
    print(f"\n📦 포인트 클라우드 로드: {args.point_cloud}")
    pcd = o3d.io.read_point_cloud(args.point_cloud)
    print(f"   포인트 수: {len(pcd.points):,}개")
    
    # 카메라 포즈 로드
    print(f"\n📷 카메라 포즈 로드: {args.session_folder}")
    poses = load_extrinsics(args.session_folder)
    print(f"   카메라 포즈: {len(poses)}개")
    
    # 카메라 위치 정보
    positions = np.array([T[:3, 3] for T in poses])
    print(f"\n📍 카메라 궤적 통계:")
    print(f"   중심: ({positions.mean(axis=0)[0]:.2f}, {positions.mean(axis=0)[1]:.2f}, {positions.mean(axis=0)[2]:.2f})")
    print(f"   반경: {np.linalg.norm(positions - positions.mean(axis=0), axis=1).mean():.2f}m")
    
    # 시각화 준비
    geometries = [pcd]
    
    # 카메라 궤적
    trajectory = create_camera_trajectory(poses, color=[0, 1, 0])
    geometries.append(trajectory)
    
    # 각 카메라 frustum (매 2개마다 표시)
    for i, T in enumerate(poses[::2]):
        frustum = create_camera_frustum(T, size=args.frustum_size, color=[1, 0, 0])
        geometries.append(frustum)
    
    # 좌표축
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3, origin=[0, 0, 0])
    geometries.append(coord_frame)
    
    print("\n👁️  시각화 중...")
    print("   - 빨간색: 카메라 frustum")
    print("   - 녹색: 카메라 궤적")
    print("   - RGB 축: 월드 좌표계 (X=빨강, Y=초록, Z=파랑)")
    
    o3d.visualization.draw_geometries(
        geometries,
        window_name="Multi-Frame Reconstruction + Camera Trajectory",
        width=1200,
        height=800
    )
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print("=" * 70)

if __name__ == "__main__":
    main()
