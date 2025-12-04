#!/usr/bin/env python3
"""
LiDAR 3D Reconstruction Script
RGB-D 데이터와 카메라 파라미터를 이용한 3D 포인트 클라우드 생성
"""

import numpy as np
import cv2
import open3d as o3d
from pathlib import Path
import argparse
from tqdm import tqdm


class LiDAR3DReconstructor:
    def __init__(self, session_folder):
        """
        Args:
            session_folder: session_YYYYMMDD_HHMMSS 폴더 경로
        """
        self.session_folder = Path(session_folder)
        if not self.session_folder.exists():
            raise ValueError(f"세션 폴더를 찾을 수 없습니다: {session_folder}")
        
        # 프레임 수 확인
        self.num_frames = len(list(self.session_folder.glob("rgb_*.jpg")))
        print(f"📊 총 {self.num_frames}개의 프레임 발견")
        
        # 전체 포인트 클라우드
        self.global_pcd = o3d.geometry.PointCloud()
    
    def load_intrinsics(self, index):
        """
        Intrinsics 파일 로드 (3x3 행렬)
        """
        intrinsics_file = self.session_folder / f"intrinsics_{index:04d}.txt"
        with open(intrinsics_file, 'r') as f:
            lines = [line.strip() for line in f if not line.startswith('#')]
        
        K = np.zeros((3, 3))
        for i, line in enumerate(lines):
            values = [float(x) for x in line.split(',')]
            K[i] = values
        
        return K
    
    def load_extrinsics(self, index):
        """
        Extrinsics 파일 로드 (4x4 행렬)
        Camera-to-World transform
        """
        extrinsics_file = self.session_folder / f"extrinsics_{index:04d}.txt"
        with open(extrinsics_file, 'r') as f:
            lines = [line.strip() for line in f if not line.startswith('#')]
        
        T_original = np.zeros((4, 4))
        for i, line in enumerate(lines):
            values = [float(x) for x in line.split(',')]
            T_original[i] = values
        
        # ⚠️ 중요: RGB와 Depth를 90도 회전했으므로, Extrinsics도 회전 적용 필요
        # Swift에서 이미지 회전: (x, y) → (y, H-1-x) (시계방향 90도)
        # 이것은 카메라 좌표계에서: [X, Y, Z] → [Y, -X, Z]
        # 
        # 회전 행렬 R_image_rot = [[0, 1, 0],
        #                           [-1, 0, 0],
        #                           [0, 0, 1]]
        #
        # Camera-to-World에서 이미지 회전 적용:
        # T_new = T_original @ [[0, 1, 0, 0],
        #                       [-1, 0, 0, 0],
        #                       [0, 0, 1, 0],
        #                       [0, 0, 0, 1]]
        
        R_img_rot = np.array([
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        T = T_original @ R_img_rot
        
        return T
        return T
    
    def load_depth(self, index):
        """
        Depth CSV 파일 로드 (미터 단위)
        """
        depth_file = self.session_folder / f"depth_{index:04d}.csv"
        with open(depth_file, 'r') as f:
            lines = [line.strip() for line in f if not line.startswith('#')]
        
        depth_data = []
        for line in lines:
            values = [float(x) for x in line.split(',')]
            depth_data.append(values)
        
        return np.array(depth_data, dtype=np.float32)
    
    def load_rgb(self, index):
        """
        RGB 이미지 로드
        """
        rgb_file = self.session_folder / f"rgb_{index:04d}.jpg"
        rgb = cv2.imread(str(rgb_file))
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)  # BGR → RGB
        return rgb
    
    def depth_to_pointcloud(self, depth, rgb, K, T):
        """
        Depth 맵을 3D 포인트 클라우드로 변환
        
        Args:
            depth: (H, W) depth map in meters
            rgb: (H, W, 3) RGB image
            K: (3, 3) intrinsics matrix (회전 보정됨)
            T: (4, 4) extrinsics matrix (Camera-to-World)
        
        Returns:
            o3d.geometry.PointCloud
        """
        h, w = depth.shape
        
        # Intrinsics 파라미터 추출
        # Transpose 후 형식:
        # [ 0      -fy'   cx' ]
        # [ fx'     0     cy' ]
        # [ 0       0      1  ]
        # 저장된 intrinsics는 90도 회전된 이미지에 대한 것
        # K_rotated = [[0, -fy, cy'], [fx, 0, cx'], [0, 0, 1]]
        # 따라서 fx = K[1,0], fy = -K[0,1]
        fx = K[1, 0]   # fx'
        fy = -K[0, 1]  # -fy' (부호 반전)
        cx = K[0, 2]   # cx'
        cy = K[1, 2]   # cy'
        
        # Intrinsics는 회전된 RGB 이미지 (1440x1920) 기준
        # Depth는 256x192이므로 스케일링 필요
        rgb_h_rotated, rgb_w_rotated = 1920, 1440  # 회전 후 RGB 크기
        scale_x = w / rgb_w_rotated
        scale_y = h / rgb_h_rotated
        
        fx = fx * scale_x
        fy = fy * scale_y
        cx = cx * scale_x
        cy = cy * scale_y
        
        print(f"    fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f} (scaled to depth {w}x{h})")
        
        # 픽셀 좌표 그리드 생성
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        
        # 유효한 depth 값만 선택 (0이 아닌 값)
        valid_mask = (depth > 0) & (depth < 10.0)  # 0~10m 범위
        
        u_valid = u[valid_mask]
        v_valid = v[valid_mask]
        z_valid = depth[valid_mask]
        
        # 카메라 좌표계로 변환 (백프로젝션)
        # ARKit 카메라 좌표계: X=right, Y=up, Z=backward (카메라 뒤쪽)
        # 따라서 카메라 앞쪽 = -Z 방향, depth 값은 +Z 방향이므로 -를 붙임
        x_cam = (u_valid - cx) * z_valid / fx
        y_cam = (v_valid - cy) * z_valid / fy
        z_cam = -z_valid  # 카메라 앞쪽 = -Z 방향
        
        # 카메라 좌표계 포인트 (homogeneous coordinates)
        points_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(x_cam)], axis=1)
        
        # T는 Camera-to-World 변환
        # 카메라 좌표계의 점을 월드 좌표계로 변환
        points_world = (T @ points_cam.T).T[:, :3]
        
        # RGB 색상 추출
        colors = rgb[valid_mask] / 255.0  # 0~1 범위로 정규화
        
        # Open3D PointCloud 생성
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_world)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        return pcd
    
    def process_frame(self, index):
        """
        단일 프레임 처리
        """
        K = self.load_intrinsics(index)
        T = self.load_extrinsics(index)
        depth = self.load_depth(index)
        rgb = self.load_rgb(index)
        
        # Depth와 RGB 해상도 확인
        if depth.shape != rgb.shape[:2]:
            # Depth를 RGB 해상도로 리사이즈
            rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]))
        
        # 포인트 클라우드 생성
        pcd = self.depth_to_pointcloud(depth, rgb, K, T)
        
        return pcd
    
    def reconstruct(self, start_frame=0, end_frame=None, downsample_voxel=0.01):
        """
        전체 프레임을 처리하여 3D reconstruction 수행
        
        Args:
            start_frame: 시작 프레임 인덱스
            end_frame: 종료 프레임 인덱스 (None이면 끝까지)
            downsample_voxel: Voxel 다운샘플링 크기 (미터). 0이면 다운샘플링 안함
        """
        if end_frame is None:
            end_frame = self.num_frames
        
        # 프레임 범위 저장 (visualize에서 사용)
        self.start_frame = start_frame
        self.end_frame = end_frame
        
        print(f"\n🔄 프레임 {start_frame}~{end_frame-1} 처리 중...")
        
        for i in tqdm(range(start_frame, end_frame)):
            try:
                pcd = self.process_frame(i)
                self.global_pcd += pcd
            except Exception as e:
                print(f"⚠️ 프레임 {i} 처리 실패: {e}")
                continue
        
        print(f"✅ 총 {len(self.global_pcd.points):,}개의 포인트 생성")
        
        # Voxel 다운샘플링 (중복 포인트 제거 및 용량 최적화)
        if downsample_voxel > 0:
            print(f"🔽 Voxel 다운샘플링 중 (voxel_size={downsample_voxel}m)...")
            self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=downsample_voxel)
            print(f"✅ 다운샘플링 후: {len(self.global_pcd.points):,}개의 포인트")
        
        # 이상치 제거 (Statistical Outlier Removal)
        print("🧹 이상치 제거 중...")
        self.global_pcd, _ = self.global_pcd.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=2.0
        )
        print(f"✅ 이상치 제거 후: {len(self.global_pcd.points):,}개의 포인트")
        
        return self.global_pcd
    
    def save_pointcloud(self, output_path, file_format='ply'):
        """
        포인트 클라우드 저장
        
        Args:
            output_path: 저장 경로
            file_format: 'ply', 'pcd', 'xyz' 등
        """
        output_path = Path(output_path)
        if output_path.suffix == '':
            output_path = output_path.with_suffix(f'.{file_format}')
        
        o3d.io.write_point_cloud(str(output_path), self.global_pcd)
        print(f"💾 포인트 클라우드 저장 완료: {output_path}")
    
    def visualize(self, show_cameras=True):
        """
        포인트 클라우드 시각화
        
        Args:
            show_cameras: 카메라 위치 표시 여부
        """
        print("\n👁️  포인트 클라우드 시각화 중...")
        print("   - 마우스 드래그: 회전")
        print("   - 마우스 휠: 줌")
        print("   - Shift + 드래그: 이동")
        print("   - Q 또는 ESC: 종료")
        
        geometries = [self.global_pcd]
        
        # 좌표축 표시
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.3, origin=[0, 0, 0]
        )
        geometries.append(coord_frame)
        
        # 카메라 위치 표시
        if show_cameras:
            for idx in range(self.start_frame, self.end_frame):
                try:
                    T = self.load_extrinsics(idx)
                    # 카메라 위치
                    cam_pos = T[:3, 3]
                    
                    # 카메라 좌표 프레임 생성 (크게)
                    cam_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                        size=0.15, origin=cam_pos
                    )
                    # 카메라의 회전 적용
                    R = T[:3, :3]
                    cam_frame.rotate(R, center=cam_pos)
                    geometries.append(cam_frame)
                    
                    # 카메라 번호 표시를 위한 구 (크게)
                    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.03)
                    sphere.translate(cam_pos)
                    # 프레임 번호에 따라 색상 변화 (파란색 → 빨간색)
                    ratio = idx / max(self.end_frame - 1, 1)
                    color = [ratio, 0, 1 - ratio]  # 파란색에서 빨간색으로
                    sphere.paint_uniform_color(color)
                    geometries.append(sphere)
                except:
                    pass
        
        o3d.visualization.draw_geometries(
            geometries,
            window_name="LiDAR 3D Reconstruction",
            width=1280,
            height=720,
            point_show_normal=False
        )


def main():
    parser = argparse.ArgumentParser(description="LiDAR 3D Reconstruction")
    parser.add_argument(
        "session_folder",
        type=str,
        help="세션 폴더 경로 (예: session_20251027_113038)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.ply",
        help="출력 파일 경로 (기본값: output.ply)"
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="시작 프레임 인덱스 (기본값: 0)"
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="종료 프레임 인덱스 (기본값: 모든 프레임)"
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.01,
        help="Voxel 다운샘플링 크기 (미터, 기본값: 0.01)"
    )
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="시각화 건너뛰기"
    )
    parser.add_argument(
        "--show-cameras",
        action="store_true",
        help="카메라 위치 표시"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("🚀 LiDAR 3D Reconstruction 시작")
    print("=" * 60)
    
    # Reconstructor 생성
    reconstructor = LiDAR3DReconstructor(args.session_folder)
    
    # 3D Reconstruction 수행
    pcd = reconstructor.reconstruct(
        start_frame=args.start,
        end_frame=args.end,
        downsample_voxel=args.voxel_size
    )
    
    # 저장
    reconstructor.save_pointcloud(args.output)
    
    # 시각화
    if not args.no_visualize:
        reconstructor.visualize(show_cameras=args.show_cameras)
    
    print("\n" + "=" * 60)
    print("✨ 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
