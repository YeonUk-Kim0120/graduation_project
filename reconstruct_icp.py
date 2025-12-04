#!/usr/bin/env python3
"""
ICP를 사용하여 프레임 간 정렬 개선
"""

import numpy as np
import open3d as o3d
from pathlib import Path
import argparse
from tqdm import tqdm
import cv2

class LiDARReconstructionICP:
    def __init__(self, session_folder):
        self.session_folder = Path(session_folder)
    
    def load_intrinsics(self, index):
        """Intrinsics 로드 및 스케일링"""
        K_file = self.session_folder / f"intrinsics_{index:04d}.txt"
        with open(K_file, 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        K = np.array([[float(x) for x in l.split(',')] for l in lines])
        
        fx = K[1, 0]
        fy = -K[0, 1]
        cx = K[0, 2]
        cy = K[1, 2]
        
        return fx, fy, cx, cy
    
    def load_extrinsics(self, index):
        """Extrinsics 로드 및 회전 적용"""
        ext_file = self.session_folder / f"extrinsics_{index:04d}.txt"
        with open(ext_file, 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        T_original = np.array([[float(x) for x in l.split(',')] for l in lines])
        
        # 이미지 90도 회전 보정
        R_img_rot = np.array([
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        return T_original @ R_img_rot
    
    def create_single_frame_pcd(self, index):
        """단일 프레임의 포인트 클라우드 생성"""
        # Depth 로드
        depth_file = self.session_folder / f"depth_{index:04d}.csv"
        with open(depth_file, 'r') as f:
            lines = [l.strip() for l in f if not l.startswith('#')]
        depth = np.array([[float(x) for x in l.split(',')] for l in lines])
        h, w = depth.shape
        
        # RGB 로드
        rgb_file = self.session_folder / f"rgb_{index:04d}.jpg"
        rgb = cv2.imread(str(rgb_file))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        
        # Intrinsics
        fx, fy, cx, cy = self.load_intrinsics(index)
        
        # 스케일링
        rgb_h_rotated, rgb_w_rotated = 1920, 1440
        scale_x = w / rgb_w_rotated
        scale_y = h / rgb_h_rotated
        fx *= scale_x
        fy *= scale_y
        cx *= scale_x
        cy *= scale_y
        
        # Extrinsics
        T = self.load_extrinsics(index)
        
        # 백프로젝션
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        valid = (depth > 0) & (depth < 10)
        
        u_valid = u[valid]
        v_valid = v[valid]
        z_valid = depth[valid]
        
        x_cam = (u_valid - cx) * z_valid / fx
        y_cam = (v_valid - cy) * z_valid / fy
        z_cam = -z_valid
        
        points_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(x_cam)], axis=1)
        points_world = (T @ points_cam.T).T[:, :3]
        
        # RGB를 depth 크기로 resize
        rgb_resized = cv2.resize(rgb, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
        colors = rgb_resized[valid] / 255.0
        
        # Open3D 포인트 클라우드
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_world)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        return pcd, T
    
    def align_with_icp(self, source, target, init_transform, max_iterations=50):
        """ICP를 사용하여 source를 target에 정렬"""
        # 다운샘플링
        voxel_size = 0.02
        source_down = source.voxel_down_sample(voxel_size)
        target_down = target.voxel_down_sample(voxel_size)
        
        # Normal 추정
        source_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
        target_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
        
        # ICP with point-to-plane
        result = o3d.pipelines.registration.registration_icp(
            source_down, target_down, 
            max_correspondence_distance=voxel_size*2,
            init=init_transform,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=max_iterations)
        )
        
        return result.transformation
    
    def reconstruct_with_icp(self):
        """ICP를 사용하여 순차적으로 정렬하며 재구성"""
        frame_files = sorted(self.session_folder.glob("depth_*.csv"))
        num_frames = len(frame_files)
        
        print("=" * 70)
        print("🔧 ICP 기반 정렬 재구성")
        print("=" * 70)
        print(f"총 {num_frames}개 프레임\n")
        
        # 첫 번째 프레임을 기준으로
        print("프레임 0: 기준 프레임")
        combined_pcd, T0 = self.create_single_frame_pcd(0)
        transforms = [np.eye(4)]  # 첫 프레임은 변환 없음
        
        for i in tqdm(range(1, num_frames), desc="ICP 정렬"):
            # 다음 프레임 로드
            pcd_i, Ti = self.create_single_frame_pcd(i)
            
            # 이전 누적 포인트 클라우드의 마지막 일부만 사용 (속도 향상)
            target_pcd = combined_pcd.voxel_down_sample(0.02)
            
            # 초기 변환은 extrinsics 차이
            init_transform = np.eye(4)
            
            # ICP로 정밀 정렬
            refined_transform = self.align_with_icp(pcd_i, target_pcd, init_transform)
            
            # 변환 적용
            pcd_i.transform(refined_transform)
            transforms.append(refined_transform)
            
            # 누적
            combined_pcd += pcd_i
        
        print(f"\n✅ 총 {len(combined_pcd.points):,}개 포인트 생성")
        
        # 다운샘플링
        print("🔽 Voxel 다운샘플링...")
        combined_pcd = combined_pcd.voxel_down_sample(voxel_size=0.01)
        print(f"✅ 다운샘플링 후: {len(combined_pcd.points):,}개")
        
        # 이상치 제거
        print("🧹 이상치 제거...")
        combined_pcd, _ = combined_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        print(f"✅ 이상치 제거 후: {len(combined_pcd.points):,}개")
        
        return combined_pcd, transforms

def main():
    parser = argparse.ArgumentParser(description="ICP 기반 LiDAR 3D 재구성")
    parser.add_argument("session_folder", help="세션 폴더 경로")
    parser.add_argument("--output", default="output_icp.ply", help="출력 파일명")
    
    args = parser.parse_args()
    
    reconstructor = LiDARReconstructionICP(args.session_folder)
    pcd, transforms = reconstructor.reconstruct_with_icp()
    
    # 저장
    o3d.io.write_point_cloud(args.output, pcd)
    print(f"\n💾 저장: {args.output}")
    
    # 시각화
    print("\n👁️  시각화 중...")
    o3d.visualization.draw_geometries([pcd], window_name="ICP Aligned Reconstruction")
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print("=" * 70)

if __name__ == "__main__":
    main()
