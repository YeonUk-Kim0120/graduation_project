"""
각 프레임을 순차적으로 시각화
Q 키를 누르면 다음 프레임으로 이동
"""

import numpy as np
import open3d as o3d
import cv2
from pathlib import Path
import sys

class FrameByFrameVisualizer:
    def __init__(self, session_name):
        self.session_folder = Path(session_name)
        self.current_frame = 0
        self.frame_files = sorted(self.session_folder.glob("depth_*.csv"))
        self.num_frames = len(self.frame_files)
        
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
    
    def create_camera_frustum(self, T, scale=0.1):
        """카메라 프러스텀 생성"""
        # 카메라 위치
        cam_pos = T[:3, 3]
        
        # 카메라 방향 벡터들
        forward = -T[:3, 2] * scale  # Z축 (앞)
        right = T[:3, 0] * scale * 0.5  # X축 (오른쪽)
        up = T[:3, 1] * scale * 0.5  # Y축 (위)
        
        # 프러스텀 꼭짓점
        points = [
            cam_pos,  # 카메라 중심
            cam_pos + forward + right + up,  # 우상
            cam_pos + forward + right - up,  # 우하
            cam_pos + forward - right - up,  # 좌하
            cam_pos + forward - right + up,  # 좌상
        ]
        
        # 라인 인덱스
        lines = [
            [0, 1], [0, 2], [0, 3], [0, 4],  # 중심에서 모서리로
            [1, 2], [2, 3], [3, 4], [4, 1],  # 모서리 연결
        ]
        
        colors = [[1, 0, 0] for _ in range(len(lines))]  # 빨간색
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def visualize_all_frames(self):
        """모든 프레임을 순차적으로 시각화"""
        print("=" * 70)
        print("🎬 Frame-by-Frame 시각화")
        print("=" * 70)
        print(f"총 {self.num_frames}개 프레임")
        print("\n조작법:")
        print("  Q 키: 다음 프레임")
        print("  ESC: 종료")
        print("=" * 70)
        
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="Frame-by-Frame Viewer", width=1200, height=900)
        
        # 첫 프레임 로드
        self.current_frame = 0
        pcd, T = self.create_single_frame_pcd(self.current_frame)
        frustum = self.create_camera_frustum(T)
        
        vis.add_geometry(pcd)
        vis.add_geometry(frustum)
        
        # 렌더링 옵션 설정
        opt = vis.get_render_option()
        opt.point_size = 2.0
        opt.background_color = np.array([0.1, 0.1, 0.1])
        
        # 초기 텍스트 표시
        print(f"\n📍 프레임 {self.current_frame}/{self.num_frames-1}")
        print(f"   포인트 수: {len(pcd.points):,}개")
        
        def next_frame(vis):
            """다음 프레임으로 이동"""
            self.current_frame = (self.current_frame + 1) % self.num_frames
            
            # 기존 geometry 제거
            vis.clear_geometries()
            
            # 새 프레임 로드
            pcd, T = self.create_single_frame_pcd(self.current_frame)
            frustum = self.create_camera_frustum(T)
            
            # 추가
            vis.add_geometry(pcd, reset_bounding_box=True)
            vis.add_geometry(frustum, reset_bounding_box=False)
            
            # 정보 출력
            print(f"\n📍 프레임 {self.current_frame}/{self.num_frames-1}")
            print(f"   포인트 수: {len(pcd.points):,}개")
            print(f"   카메라 위치: ({T[0,3]:.3f}, {T[1,3]:.3f}, {T[2,3]:.3f})")
            
            return False
        
        # Q 키에 콜백 등록
        vis.register_key_callback(ord("Q"), next_frame)
        vis.register_key_callback(ord("q"), next_frame)  # 소문자도
        
        # 실행
        vis.run()
        vis.destroy_window()
        
        print("\n" + "=" * 70)
        print("✨ 종료!")
        print("=" * 70)

def main():
    if len(sys.argv) < 2:
        print("사용법: python visualize_frames.py <session_folder>")
        print("예: python visualize_frames.py session_20251029_014332")
        sys.exit(1)
    
    session_name = sys.argv[1]
    visualizer = FrameByFrameVisualizer(session_name)
    visualizer.visualize_all_frames()

if __name__ == "__main__":
    main()
