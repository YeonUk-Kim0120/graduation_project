"""
개선된 3D 재구성 - Global Registration + Multi-scale ICP
"""

import numpy as np
import open3d as o3d
import cv2
from pathlib import Path
from tqdm import tqdm
import json

class RefinedReconstructor:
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
        
        # K 행렬이 회전되어 있음 (0,-fx,cx / fy,0,cy / 0,0,1)
        # fx와 fy 추출
        K = {
            'fx': abs(K_matrix[0, 1]),  # -fx 위치
            'fy': abs(K_matrix[1, 0]),  # fy 위치
            'cx': K_matrix[0, 2],       # cx
            'cy': K_matrix[1, 2]        # cy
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
    
    def preprocess_point_cloud(self, pcd, voxel_size):
        """포인트 클라우드 전처리 (다운샘플링 + FPFH 특징)"""
        pcd_down = pcd.voxel_down_sample(voxel_size)
        
        radius_normal = voxel_size * 2
        pcd_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
        
        radius_feature = voxel_size * 5
        pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_down,
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
        
        return pcd_down, pcd_fpfh
    
    def execute_global_registration(self, source_down, target_down, source_fpfh, 
                                    target_fpfh, voxel_size):
        """RANSAC 기반 글로벌 정렬"""
        distance_threshold = voxel_size * 1.5
        
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down, target_down, source_fpfh, target_fpfh, 
            mutual_filter=True,
            max_correspondence_distance=distance_threshold,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=3,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
        )
        
        return result.transformation
    
    def refine_registration(self, source, target, init_transform, voxel_size):
        """Multi-scale ICP로 정밀 정렬"""
        current_transform = init_transform
        
        # Coarse ICP
        source_down = source.voxel_down_sample(voxel_size)
        target_down = target.voxel_down_sample(voxel_size)
        
        source_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
        target_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
        
        result_coarse = o3d.pipelines.registration.registration_icp(
            source_down, target_down,
            max_correspondence_distance=voxel_size*3,
            init=current_transform,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30)
        )
        
        current_transform = result_coarse.transformation
        
        # Fine ICP (더 작은 voxel)
        voxel_fine = voxel_size * 0.5
        source_fine = source.voxel_down_sample(voxel_fine)
        target_fine = target.voxel_down_sample(voxel_fine)
        
        source_fine.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_fine*2, max_nn=30))
        target_fine.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_fine*2, max_nn=30))
        
        result_fine = o3d.pipelines.registration.registration_icp(
            source_fine, target_fine,
            max_correspondence_distance=voxel_fine*2,
            init=current_transform,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50)
        )
        
        return result_fine.transformation, result_fine.fitness
    
    def reconstruct_with_global_icp(self, use_ransac=True):
        """Global Registration + ICP로 재구성"""
        frame_files = sorted(self.session_folder.glob("depth_*.csv"))
        num_frames = len(frame_files)
        
        print("=" * 70)
        print("🔧 Global Registration + Multi-scale ICP 재구성")
        print("=" * 70)
        print(f"총 {num_frames}개 프레임\n")
        
        # 모든 프레임 로드
        print("📂 모든 프레임 로드 중...")
        pcds = []
        for i in tqdm(range(num_frames)):
            pcd, _ = self.create_single_frame_pcd(i)
            pcds.append(pcd)
        
        # 첫 번째 프레임을 기준으로
        print("\n프레임 0: 기준 프레임")
        combined_pcd = pcds[0]
        transforms = [np.eye(4)]
        
        voxel_size = 0.01  # 1cm (더 정밀)
        
        for i in tqdm(range(1, num_frames), desc="정렬"):
            source = pcds[i]
            
            # 누적된 포인트 클라우드를 타겟으로
            target = combined_pcd.voxel_down_sample(voxel_size * 2)
            
            if use_ransac and len(source.points) > 1000 and len(target.points) > 1000:
                # RANSAC 기반 글로벌 정렬
                source_down, source_fpfh = self.preprocess_point_cloud(source, voxel_size * 2)
                target_down, target_fpfh = self.preprocess_point_cloud(target, voxel_size * 2)
                
                try:
                    init_transform = self.execute_global_registration(
                        source_down, target_down, source_fpfh, target_fpfh, voxel_size * 2)
                except:
                    init_transform = np.eye(4)
            else:
                init_transform = np.eye(4)
            
            # Multi-scale ICP로 정밀 정렬
            refined_transform, fitness = self.refine_registration(
                source, target, init_transform, voxel_size)
            
            # 변환 적용
            source.transform(refined_transform)
            transforms.append(refined_transform)
            
            # 누적
            combined_pcd += source
        
        print(f"\n✅ 총 {len(combined_pcd.points):,}개 포인트 생성")
        
        # 최종 다운샘플링 (더 정밀하게)
        print("🔽 최종 다운샘플링...")
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.005)  # 5mm
        print(f"✅ 다운샘플링 후: {len(combined_pcd.points):,}개")
        
        # 이상치 제거
        print("🧹 이상치 제거...")
        combined_pcd, _ = combined_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"✅ 이상치 제거 후: {len(combined_pcd.points):,}개")
        
        return combined_pcd, transforms

def main():
    import sys
    
    if len(sys.argv) < 2:
        print("사용법: python reconstruct_refined.py <session_folder>")
        print("예: python reconstruct_refined.py session_20251029_014332")
        sys.exit(1)
    
    session_name = sys.argv[1]
    reconstructor = RefinedReconstructor(session_name)
    
    # Global Registration + ICP 재구성
    pcd, transforms = reconstructor.reconstruct_with_global_icp(use_ransac=True)
    
    # 저장
    output_file = "output_refined.ply"
    o3d.io.write_point_cloud(output_file, pcd)
    print(f"\n💾 저장: {output_file}")
    
    # 시각화
    print("\n👁️  시각화 중...")
    o3d.visualization.draw_geometries([pcd], window_name="Refined Reconstruction")
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print("=" * 70)

if __name__ == "__main__":
    main()
