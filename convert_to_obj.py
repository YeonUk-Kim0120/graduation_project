"""
스무딩 메쉬를 OBJ로 변환하고 시각화
"""

import open3d as o3d

def convert_and_view():
    print("=" * 70)
    print("🔄 메쉬 변환 및 시각화")
    print("=" * 70)
    
    # 스무딩 메쉬 로드
    print("\n📂 스무딩 메쉬 로드 중...")
    mesh = o3d.io.read_triangle_mesh("output_precise_mesh_smooth.ply")
    print(f"   ✅ {len(mesh.vertices):,}개 vertices")
    print(f"   ✅ {len(mesh.triangles):,}개 triangles")
    
    # Normal 재계산
    print("\n📐 Normal 계산 중...")
    mesh.compute_vertex_normals()
    
    # OBJ로 저장
    obj_file = "output_precise_mesh_smooth.obj"
    print(f"\n💾 OBJ 저장 중: {obj_file}")
    o3d.io.write_triangle_mesh(obj_file, mesh)
    print("   ✅ 저장 완료!")
    
    # 메쉬를 밝은 회색으로 칠하기
    mesh.paint_uniform_color([0.9, 0.9, 0.9])
    
    # 시각화
    print("\n👁️  메쉬 시각화 중...")
    print("   - 마우스 드래그: 회전")
    print("   - 스크롤: 줌")
    print("   - Ctrl+드래그: 이동")
    
    o3d.visualization.draw_geometries(
        [mesh],
        window_name="Smooth Mesh (OBJ Exported)",
        width=1400,
        height=900,
        mesh_show_back_face=True
    )
    
    print("\n" + "=" * 70)
    print("✨ 완료!")
    print(f"📁 저장된 파일: {obj_file}")
    print("=" * 70)

if __name__ == "__main__":
    convert_and_view()
