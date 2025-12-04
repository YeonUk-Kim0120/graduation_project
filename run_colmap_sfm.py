#!/usr/bin/env python3
"""
COLMAP SfM으로 intrinsics/extrinsics 추정하고 아이폰 형식으로 변환
"""
import numpy as np
import pycolmap
from pathlib import Path
import shutil
import argparse


def run_sfm(session_folder, output_folder):
    """COLMAP SfM 실행"""
    session_folder = Path(session_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True)
    
    # 이미지 폴더 (COLMAP용)
    images_folder = output_folder / "images"
    images_folder.mkdir(exist_ok=True)
    
    # RGB 이미지 복사
    print("📸 이미지 복사 중...")
    rgb_files = sorted(session_folder.glob("rgb_*.jpg"))
    for rgb_file in rgb_files:
        shutil.copy(rgb_file, images_folder / rgb_file.name)
    print(f"   {len(rgb_files)}개 이미지 복사 완료")
    
    # COLMAP 데이터베이스
    database_path = output_folder / "database.db"
    
    # COLMAP SfM 실행
    print("\n🔍 COLMAP Feature Extraction...")
    pycolmap.extract_features(database_path, images_folder)
    
    print("\n🔗 COLMAP Feature Matching...")
    pycolmap.match_exhaustive(database_path)
    
    print("\n📐 COLMAP Sparse Reconstruction...")
    sparse_folder = output_folder / "sparse"
    sparse_folder.mkdir(exist_ok=True)
    
    maps = pycolmap.incremental_mapping(
        database_path,
        images_folder,
        sparse_folder
    )
    
    print(f"\n✅ SfM 완료! {len(maps)}개 reconstruction 생성됨")
    
    return sparse_folder


def colmap_to_iphone_format(sparse_folder, session_folder, output_folder):
    """
    COLMAP 결과를 아이폰 형식으로 변환
    """
    sparse_folder = Path(sparse_folder)
    session_folder = Path(session_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True)
    
    # COLMAP reconstruction 읽기 (첫 번째 모델)
    reconstruction = pycolmap.Reconstruction(sparse_folder / "0")
    
    print("\n" + "=" * 70)
    print("COLMAP Reconstruction 정보:")
    print("=" * 70)
    print(f"카메라 모델: {len(reconstruction.cameras)}")
    print(f"이미지: {len(reconstruction.images)}")
    print(f"3D 포인트: {len(reconstruction.points3D)}")
    
    # 카메라 intrinsics
    camera = list(reconstruction.cameras.values())[0]
    print(f"\n카메라 모델 타입: {camera.model.name}")
    print(f"이미지 크기: {camera.width} x {camera.height}")
    print(f"파라미터: {camera.params}")
    
    # COLMAP 파라미터 추출 (PINHOLE 모델 가정)
    if camera.model.name == "PINHOLE":
        fx, fy, cx, cy = camera.params
    elif camera.model.name == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params
        fx = fy = f
    elif camera.model.name == "SIMPLE_RADIAL":
        f, cx, cy, k = camera.params
        fx = fy = f
    else:
        print(f"경고: 지원되지 않는 카메라 모델 '{camera.model.name}'. PINHOLE로 가정합니다.")
        fx, fy, cx, cy = camera.params[:4]
    
    print(f"\nIntrinsics:")
    print(f"  fx = {fx:.2f}")
    print(f"  fy = {fy:.2f}")
    print(f"  cx = {cx:.2f}")
    print(f"  cy = {cy:.2f}")
    
    # 아이폰 형식 intrinsics 생성 (회전 보정 없이, 원본 형태)
    # 아이폰: 90도 회전 후 형식
    # [ 0      -fy'   cx' ]
    # [ fx'     0     cy' ]
    # [ 0       0      1  ]
    
    # COLMAP은 회전 전 이미지 기준이므로 그대로 저장
    K_colmap = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    
    print("\n" + "=" * 70)
    print("COLMAP → 아이폰 형식 변환")
    print("=" * 70)
    
    # 이미지별로 extrinsics 저장
    image_names = sorted(reconstruction.images.keys())
    
    for idx, img_id in enumerate(image_names):
        image = reconstruction.images[img_id]
        
        # pycolmap 최신 버전: cam_from_world() 메서드 호출
        # cam_from_world()는 Rigid3d 객체 반환 (World-to-Camera 변환)
        pose = image.cam_from_world()
        
        # Rotation3d → 3x3 회전 행렬 변환
        R_world_to_cam = pose.rotation.matrix()
        t_world_to_cam = np.array(pose.translation)
        
        # Camera-to-World 변환
        R_cam_to_world = R_world_to_cam.T
        t_cam_to_world = -R_world_to_cam.T @ t_world_to_cam
        
        # 4x4 변환 행렬
        T_cam_to_world = np.eye(4)
        T_cam_to_world[:3, :3] = R_cam_to_world
        T_cam_to_world[:3, 3] = t_cam_to_world
        
        # 4x4 변환 행렬
        T_cam_to_world = np.eye(4)
        T_cam_to_world[:3, :3] = R_cam_to_world
        T_cam_to_world[:3, 3] = t_cam_to_world
        
        # 아이폰 형식으로 저장 (row-major)
        # COLMAP intrinsics 저장
        intrinsics_file = output_folder / f"intrinsics_colmap_{idx:04d}.txt"
        with open(intrinsics_file, 'w') as f:
            f.write("# COLMAP intrinsics (row-major)\n")
            for r in range(3):
                row = [f"{K_colmap[r, c]}" for c in range(3)]
                f.write(",".join(row) + "\n")
        
        # COLMAP extrinsics 저장 (Camera-to-World, row-major)
        extrinsics_file = output_folder / f"extrinsics_colmap_{idx:04d}.txt"
        with open(extrinsics_file, 'w') as f:
            f.write("# COLMAP Camera-to-World transform (row-major)\n")
            for r in range(4):
                row = [f"{T_cam_to_world[r, c]}" for c in range(4)]
                f.write(",".join(row) + "\n")
        
        if idx < 3 or idx == len(image_names) - 1:
            print(f"프레임 {idx:2d}: {image.name}")
            print(f"  위치: ({t_cam_to_world[0]:.3f}, {t_cam_to_world[1]:.3f}, {t_cam_to_world[2]:.3f})")
    
    if len(image_names) > 4:
        print(f"  ...")
    
    print(f"\n✅ {len(image_names)}개 프레임 변환 완료")
    print(f"📁 저장 위치: {output_folder}")
    
    # 아이폰 데이터와 비교
    print("\n" + "=" * 70)
    print("아이폰 vs COLMAP 비교")
    print("=" * 70)
    
    # 첫 번째 프레임 비교
    idx = 0
    
    # 아이폰 intrinsics
    iphone_K_file = session_folder / f"intrinsics_{idx:04d}.txt"
    with open(iphone_K_file, 'r') as f:
        lines = [l.strip() for l in f if not l.startswith('#')]
    K_iphone = np.array([[float(x) for x in l.split(',')] for l in lines])
    
    # 아이폰 extrinsics
    iphone_T_file = session_folder / f"extrinsics_{idx:04d}.txt"
    with open(iphone_T_file, 'r') as f:
        lines = [l.strip() for l in f if not l.startswith('#')]
    T_iphone = np.array([[float(x) for x in l.split(',')] for l in lines])
    
    print(f"\n📱 아이폰 Intrinsics (프레임 {idx}):")
    print(K_iphone)
    
    print(f"\n💻 COLMAP Intrinsics (프레임 {idx}):")
    print(K_colmap)
    
    print(f"\n📱 아이폰 Extrinsics (프레임 {idx}) - 카메라 위치:")
    print(f"  ({T_iphone[0, 3]:.3f}, {T_iphone[1, 3]:.3f}, {T_iphone[2, 3]:.3f})")
    
    img_id = image_names[idx]
    image = reconstruction.images[img_id]
    pose_check = image.cam_from_world()
    R_check = pose_check.rotation.matrix()
    t_check = -R_check.T @ np.array(pose_check.translation)
    print(f"\n💻 COLMAP Extrinsics (프레임 {idx}) - 카메라 위치:")
    print(f"  ({t_check[0]:.3f}, {t_check[1]:.3f}, {t_check[2]:.3f})")


def main():
    parser = argparse.ArgumentParser(description="COLMAP SfM으로 intrinsics/extrinsics 추정")
    parser.add_argument("session_folder", type=str, help="아이폰 세션 폴더")
    parser.add_argument("--output", type=str, default="colmap_output", help="출력 폴더")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🔬 COLMAP SfM Analysis")
    print("=" * 70)
    
    # SfM 실행
    sparse_folder = run_sfm(args.session_folder, args.output)
    
    # 아이폰 형식으로 변환
    colmap_to_iphone_format(sparse_folder, args.session_folder, args.output)
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()
