#!/usr/bin/env python3
"""
COLMAP SfM 재구성 결과 시각화
"""

import numpy as np
import open3d as o3d
import pycolmap
from pathlib import Path
import argparse

def create_camera_frustum(R, t, size=0.1, color=[1, 0, 0]):
    """카메라 frustum 생성"""
    # 카메라 로컬 좌표계의 frustum 꼭짓점
    points = np.array([
        [0, 0, 0],           # 카메라 중심
        [-size, -size, size*2],  # 좌하 (앞쪽)
        [size, -size, size*2],   # 우하
        [size, size, size*2],    # 우상
        [-size, size, size*2],   # 좌상
    ])
    
    # 월드 좌표계로 변환 (Camera-to-World)
    points_world = (R @ points.T).T + t
    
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

def visualize_colmap_reconstruction(sparse_path):
    """COLMAP sparse reconstruction 시각화"""
    
    print("=" * 70)
    print("📸 COLMAP SfM 재구성 시각화")
    print("=" * 70)
    
    # COLMAP reconstruction 로드
    sparse_path = Path(sparse_path)
    reconstruction = pycolmap.Reconstruction(sparse_path)
    
    print(f"\n📊 재구성 정보:")
    print(f"   카메라: {len(reconstruction.cameras)}개")
    print(f"   이미지: {len(reconstruction.images)}개")
    print(f"   3D 포인트: {len(reconstruction.points3D)}개")
    
    # 3D 포인트 추출
    points_3d = []
    colors_3d = []
    
    for point3D_id, point3D in reconstruction.points3D.items():
        points_3d.append(point3D.xyz)
        colors_3d.append(point3D.color / 255.0)  # 0-1 범위로 정규화
    
    points_3d = np.array(points_3d)
    colors_3d = np.array(colors_3d)
    
    print(f"\n📍 3D 포인트 통계:")
    print(f"   개수: {len(points_3d):,}개")
    print(f"   중심: ({points_3d.mean(axis=0)[0]:.2f}, {points_3d.mean(axis=0)[1]:.2f}, {points_3d.mean(axis=0)[2]:.2f})")
    
    # 포인트 클라우드 생성
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_3d)
    pcd.colors = o3d.utility.Vector3dVector(colors_3d)
    
    # 포인트 크기를 키우기 위해 각 포인트를 구로 표시
    spheres = []
    for point, color in zip(points_3d, colors_3d):
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.003)
        sphere.translate(point)
        sphere.paint_uniform_color(color)
        spheres.append(sphere)
    
    # 카메라 포즈 추출
    camera_positions = []
    geometries = spheres  # 포인트를 구로 시각화
    
    for img_id, image in reconstruction.images.items():
        pose = image.cam_from_world()
        
        # World-to-Camera → Camera-to-World
        R_w2c = pose.rotation.matrix()
        t_w2c = np.array(pose.translation)
        
        # Camera-to-World
        R_c2w = R_w2c.T
        t_c2w = -R_w2c.T @ t_w2c
        
        camera_positions.append(t_c2w)
        
        # 카메라 frustum 추가 (크기를 작게)
        frustum = create_camera_frustum(R_c2w, t_c2w, size=0.05, color=[1, 0, 0])
        geometries.append(frustum)
        
        # 카메라 위치에 구 추가
        cam_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.01)
        cam_sphere.translate(t_c2w)
        cam_sphere.paint_uniform_color([1, 0, 0])
        geometries.append(cam_sphere)
    
    camera_positions = np.array(camera_positions)
    
    print(f"\n📷 카메라 통계:")
    print(f"   개수: {len(camera_positions)}개")
    print(f"   중심: ({camera_positions.mean(axis=0)[0]:.2f}, {camera_positions.mean(axis=0)[1]:.2f}, {camera_positions.mean(axis=0)[2]:.2f})")
    print(f"   반경: {np.linalg.norm(camera_positions - camera_positions.mean(axis=0), axis=1).mean():.2f}m")
    
    # 카메라 궤적 라인
    if len(camera_positions) > 1:
        lines = [[i, i+1] for i in range(len(camera_positions)-1)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(camera_positions)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector([[0, 1, 0] for _ in lines])
        geometries.append(line_set)
    
    # 좌표축 (포인트 클라우드 중심에)
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.1, origin=points_3d.mean(axis=0))
    geometries.append(coord_frame)
    
    print("\n👁️  시각화 중...")
    print("   - 노란/녹색/파란 구: COLMAP 3D 포인트")
    print("   - 빨간색 구 + frustum: 카메라 위치 및 방향")
    print("   - 녹색 선: 카메라 궤적")
    print("   - RGB 축: 포인트 클라우드 중심")
    print("\n⚠️  주의: COLMAP 포인트가 매우 작은 영역에 몰려있을 수 있습니다.")
    print("   줌인해서 확인하세요!")
    
    # 뷰포인트를 포인트 클라우드 중심으로 설정
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="COLMAP SfM Reconstruction", width=1400, height=900)
    
    for geom in geometries:
        vis.add_geometry(geom)
    
    # 카메라 뷰를 포인트 클라우드 중심으로
    ctr = vis.get_view_control()
    ctr.set_lookat(points_3d.mean(axis=0))
    ctr.set_front([0, 0, -1])
    ctr.set_up([0, -1, 0])
    ctr.set_zoom(0.5)
    
    vis.run()
    vis.destroy_window()
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print("=" * 70)

def main():
    parser = argparse.ArgumentParser(description="COLMAP SfM 재구성 시각화")
    parser.add_argument("--sparse", default="colmap_output/sparse/0", 
                       help="COLMAP sparse reconstruction 경로")
    
    args = parser.parse_args()
    
    visualize_colmap_reconstruction(args.sparse)

if __name__ == "__main__":
    main()
