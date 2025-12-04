"""
생성된 포인트 클라우드와 메쉬를 시각화
"""

import open3d as o3d
import sys

def view_results():
    print("=" * 70)
    print("📊 결과 시각화")
    print("=" * 70)
    
    # 포인트 클라우드 로드
    print("\n1️⃣  포인트 클라우드 로드 중...")
    pcd = o3d.io.read_point_cloud("output_precise.ply")
    print(f"   ✅ {len(pcd.points):,}개 포인트")
    
    # 메쉬 로드
    print("\n2️⃣  메쉬 로드 중...")
    try:
        mesh = o3d.io.read_triangle_mesh("output_precise_mesh_smooth.ply")
        mesh.compute_vertex_normals()
        print(f"   ✅ {len(mesh.vertices):,}개 vertices")
        print(f"   ✅ {len(mesh.triangles):,}개 triangles")
        mesh_loaded = True
    except:
        print("   ⚠️  메쉬 로드 실패")
        mesh_loaded = False
    
    # 시각화 옵션
    print("\n" + "=" * 70)
    print("시각화 옵션:")
    print("  1: 포인트 클라우드만")
    print("  2: 메쉬만")
    print("  3: 포인트 클라우드 + 메쉬")
    print("=" * 70)
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = input("선택 (기본값=3): ").strip() or "3"
    
    geometries = []
    window_name = ""
    
    if choice == "1":
        geometries = [pcd]
        window_name = "Point Cloud"
        print("\n👁️  포인트 클라우드 시각화...")
        
    elif choice == "2" and mesh_loaded:
        # 메쉬를 회색으로
        mesh.paint_uniform_color([0.8, 0.8, 0.8])
        geometries = [mesh]
        window_name = "Smooth Mesh"
        print("\n👁️  메쉬 시각화...")
        
    elif choice == "3" and mesh_loaded:
        mesh.paint_uniform_color([0.7, 0.7, 0.7])
        geometries = [pcd, mesh]
        window_name = "Point Cloud + Mesh"
        print("\n👁️  포인트 클라우드 + 메쉬 시각화...")
        
    else:
        geometries = [pcd]
        window_name = "Point Cloud"
        print("\n👁️  포인트 클라우드 시각화...")
    
    # 시각화
    o3d.visualization.draw_geometries(
        geometries,
        window_name=window_name,
        width=1400,
        height=900,
        left=50,
        top=50
    )
    
    print("\n✨ 완료!")

if __name__ == "__main__":
    view_results()
