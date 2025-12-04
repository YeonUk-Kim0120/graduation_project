"""
정밀 3D 재구성 - 순차 ICP with 최적 파라미터
"""

import numpy as np
import open3d as o3d
import cv2
from pathlib import Path
from tqdm import tqdm

class PreciseReconstructor:
    def __init__(self, session_name):
        self.session_folder = Path(session_name)
        
    def load_frame_data(self, frame_idx):
        """프레임 데이터 로드"""
        # Depth
        depth_file = self.session_folder / f"depth_{frame_idx:04d}.csv"
        depth = np.loadtxt(depth_file, delimiter=',')
        
        # RGB
        rgb_file = self.session_folder / f"rgb_{frame_idx:04d}.jpg"
        rgb = cv2.imread(str(rgb_file))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        
        # Intrinsics (3x3 행렬)
        intrinsics_file = self.session_folder / f"intrinsics_{frame_idx:04d}.txt"
        with open(intrinsics_file, 'r') as f:
            lines = [line.strip() for line in f if not line.startswith('#')]
        K_matrix = np.zeros((3, 3))
        for i, line in enumerate(lines):
            values = [float(x) for x in line.split(',')]
            K_matrix[i] = values
        
        # K 행렬이 회전되어 있음
        K = {
            'fx': abs(K_matrix[0, 1]),
            'fy': abs(K_matrix[1, 0]),
            'cx': K_matrix[0, 2],
            'cy': K_matrix[1, 2]
        }
        
        # Extrinsics (4x4 행렬)
        extrinsics_file = self.session_folder / f"extrinsics_{frame_idx:04d}.txt"
        with open(extrinsics_file, 'r') as f:
            lines = [line.strip() for line in f if not line.startswith('#')]
        T_original = np.zeros((4, 4))
        for i, line in enumerate(lines):
            values = [float(x) for x in line.split(',')]
            T_original[i] = values
        
        return depth, rgb, K, T_original
    
    def create_single_frame_pcd(self, frame_idx):
        """단일 프레임에서 포인트 클라우드 생성"""
        depth, rgb, K, T_original = self.load_frame_data(frame_idx)
        
        h, w = depth.shape
        
        # Intrinsics 스케일링
        rgb_h_rotated, rgb_w_rotated = 1920, 1440
        scale_x = w / rgb_w_rotated
        scale_y = h / rgb_h_rotated
        
        fx = K['fx'] * scale_x
        fy = K['fy'] * scale_y
        cx = K['cx'] * scale_x
        cy = K['cy'] * scale_y
        
        # Extrinsics 회전 보정
        R_img_rot = np.array([
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        T = T_original @ R_img_rot
        
        # 3D 포인트 계산
        v, u = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        valid = (depth > 0.001)
        
        u_valid = u[valid]
        v_valid = v[valid]
        z_valid = depth[valid]
        
        x_cam = (u_valid - cx) * z_valid / fx
        y_cam = (v_valid - cy) * z_valid / fy
        z_cam = -z_valid
        
        points_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(x_cam)], axis=1)
        points_world = (T @ points_cam.T).T[:, :3]
        
        # RGB 리사이징
        rgb_resized = cv2.resize(rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
        colors = rgb_resized[valid] / 255.0
        
        # Open3D 포인트 클라우드
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_world)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        return pcd, T
    
    def align_with_icp(self, source, target, voxel_size=0.005, max_iterations=100):
        """정밀 ICP 정렬"""
        # 다운샘플링
        source_down = source.voxel_down_sample(voxel_size)
        target_down = target.voxel_down_sample(voxel_size)
        
        # Normal 추정
        source_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*3, max_nn=30))
        target_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*3, max_nn=30))
        
        # Point-to-plane ICP
        result = o3d.pipelines.registration.registration_icp(
            source_down, target_down, 
            max_correspondence_distance=voxel_size*3,
            init=np.eye(4),  # 초기 변환 없음 (extrinsics만 사용)
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=max_iterations,
                relative_fitness=1e-6,
                relative_rmse=1e-6
            )
        )
        
        return result.transformation, result.fitness
    
    def reconstruct_with_precise_icp(self):
        """정밀 ICP로 재구성"""
        frame_files = sorted(self.session_folder.glob("depth_*.csv"))
        num_frames = len(frame_files)
        
        print("=" * 70)
        print("🔧 정밀 순차 ICP 재구성")
        print("=" * 70)
        print(f"총 {num_frames}개 프레임\n")
        
        # 첫 번째 프레임을 기준으로
        print("프레임 0: 기준 프레임")
        combined_pcd, T0 = self.create_single_frame_pcd(0)
        transforms = [np.eye(4)]
        
        voxel_size = 0.005  # 5mm - 정밀하게
        
        for i in tqdm(range(1, num_frames), desc="ICP 정렬"):
            # 다음 프레임 로드
            pcd_i, Ti = self.create_single_frame_pcd(i)
            
            # 최근 누적된 포인트 클라우드만 타겟으로 (메모리/속도 최적화)
            # 전체를 사용하면 너무 느림
            target_pcd = combined_pcd.voxel_down_sample(voxel_size * 2)
            
            # ICP로 정밀 정렬 (초기 변환 없음)
            refined_transform, fitness = self.align_with_icp(
                pcd_i, target_pcd, voxel_size=voxel_size, max_iterations=100)
            
            # fitness가 너무 낮으면 ICP 실패 - 그냥 추가
            if fitness < 0.3:
                print(f"\n⚠️  프레임 {i}: ICP fitness 낮음 ({fitness:.3f}), 변환 스킵")
                refined_transform = np.eye(4)
            
            # 변환 적용
            pcd_i.transform(refined_transform)
            transforms.append(refined_transform)
            
            # 누적
            combined_pcd += pcd_i
        
        print(f"\n✅ 총 {len(combined_pcd.points):,}개 포인트 생성")
        
        # 최종 다운샘플링 (더 부드럽게)
        print("🔽 최종 다운샘플링...")
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.005)  # 5mm (더 넓은 간격)
        print(f"✅ 다운샘플링 후: {len(combined_pcd.points):,}개")
        
        # 이상치 제거 (더 관대하게)
        print("🧹 이상치 제거...")
        combined_pcd, _ = combined_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"✅ 이상치 제거 후: {len(combined_pcd.points):,}개")
        
        return combined_pcd, transforms

def main():
    import sys
    
    if len(sys.argv) < 2:
        print("사용법: python reconstruct_precise.py <session_folder>")
        print("예: python reconstruct_precise.py session_20251029_014332")
        sys.exit(1)
    
    session_name = sys.argv[1]
    reconstructor = PreciseReconstructor(session_name)
    
    # 정밀 ICP 재구성
    pcd, transforms = reconstructor.reconstruct_with_precise_icp()
    
    # 포인트 클라우드 저장
    output_file = "output_precise.ply"
    o3d.io.write_point_cloud(output_file, pcd)
    print(f"\n💾 포인트 클라우드 저장: {output_file}")
    
    # Poisson Surface Reconstruction
    print("\n" + "=" * 70)
    print("🔨 Poisson Surface Reconstruction")
    print("=" * 70)
    
    # Normal 재추정 (더 넓은 반경으로 부드럽게)
    print("📐 Normal 추정 중...")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=50))
    
    # Normal 방향 일관성 확보 (더 많은 이웃)
    pcd.orient_normals_consistent_tangent_plane(k=30)
    
    # Poisson reconstruction (더 부드럽고 안정적으로)
    print("🌊 Poisson reconstruction 수행 중...")
    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=8, width=0, scale=1.2, linear_fit=False)
        
        print(f"✅ 메쉬 생성 완료: {len(mesh.vertices):,}개 vertices, {len(mesh.triangles):,}개 triangles")
        
        # Low density vertices 제거 (더 관대하게)
        print("🧹 Low density vertices 제거 중...")
        densities = np.asarray(densities)
        density_threshold = np.quantile(densities, 0.05)  # 하위 5%만 제거
        vertices_to_remove = densities < density_threshold
        mesh.remove_vertices_by_mask(vertices_to_remove)
        print(f"✅ 정제 후: {len(mesh.vertices):,}개 vertices, {len(mesh.triangles):,}개 triangles")
        
        # 메쉬 저장
        mesh_file = "output_precise_mesh.ply"
        o3d.io.write_triangle_mesh(mesh_file, mesh)
        print(f"💾 메쉬 저장: {mesh_file}")
        
        # 메쉬 부드럽게 (Laplacian smoothing)
        print("✨ 메쉬 스무딩...")
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=5)
        
        # 스무딩된 메쉬 저장
        smooth_mesh_file = "output_precise_mesh_smooth.ply"
        o3d.io.write_triangle_mesh(smooth_mesh_file, mesh)
        print(f"💾 스무딩 메쉬 저장: {smooth_mesh_file}")
        
        mesh_created = True
    except Exception as e:
        print(f"⚠️  Poisson reconstruction 실패: {e}")
        print("   포인트 클라우드만 시각화합니다.")
        mesh = None
        mesh_created = False
    
    # 시각화
    print("\n👁️  시각화 중...")
    
    geometries = [pcd]
    
    if mesh_created and mesh is not None:
        print("  - 포인트 클라우드")
        print("  - Poisson 메쉬 (스무딩)")
        
        # 메쉬에 vertex color 추가 (포인트 클라우드 색상 전이)
        mesh.compute_vertex_normals()
        
        # 두 개를 나란히 시각화
        mesh_colored = o3d.geometry.TriangleMesh(mesh)
        mesh_colored.paint_uniform_color([0.7, 0.7, 0.7])  # 회색으로 일단 표시
        
        geometries.append(mesh_colored)
    else:
        print("  - 포인트 클라우드만")
    
    o3d.visualization.draw_geometries(
        geometries, 
        window_name="Precise Reconstruction + Smooth Mesh",
        width=1600,
        height=900
    )
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print("=" * 70)

if __name__ == "__main__":
    main()
