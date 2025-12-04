# LiDAR 3D Reconstruction Guide

iPhone LiDAR 센서로 수집한 RGB-D 데이터를 이용하여 3D 포인트 클라우드를 생성하는 가이드입니다.

## 📦 환경 설정

### Python 3.12 설치 (필수)

Open3D는 Python 3.12 이하 버전이 필요합니다.

1. Python 3.12 다운로드:
   ```bash
   curl https://www.python.org/ftp/python/3.12.8/python-3.12.8-macos11.pkg -o /tmp/python3.12.pkg
   open /tmp/python3.12.pkg
   ```

2. 가상환경 생성:
   ```bash
   cd /Users/yeonukkim/Desktop/LiDAR3DRecon
   python3.12 -m venv .venv312
   ```

3. 패키지 설치:
   ```bash
   .venv312/bin/pip install numpy opencv-python open3d tqdm scipy
   ```

## 🚀 사용법

### 기본 사용법

```bash
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS
```

기본값으로:
- 모든 프레임 처리
- `output.ply` 파일로 저장
- Voxel 다운샘플링: 0.01m
- 자동 시각화 (Open3D)

### 고급 옵션

```bash
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS \
    --output my_scene.ply \
    --start 3 \
    --end 20 \
    --voxel-size 0.02 \
    --no-visualize
```

**옵션 설명:**
- `--output`: 출력 파일 경로 (PLY, PCD, XYZ 형식 지원)
- `--start`: 시작 프레임 인덱스 (기본값: 0)
- `--end`: 종료 프레임 인덱스 (기본값: 모든 프레임)
- `--voxel-size`: Voxel 다운샘플링 크기 (미터 단위, 기본값: 0.01)
- `--no-visualize`: 시각화 건너뛰기

### 예제

**1. 특정 프레임만 처리:**
```bash
python reconstruct_3d.py session_20251027_113038 --start 5 --end 15
```

**2. 고품질 (다운샘플링 최소화):**
```bash
python reconstruct_3d.py session_20251027_113038 --voxel-size 0.005
```

**3. 빠른 처리 (낮은 해상도):**
```bash
python reconstruct_3d.py session_20251027_113038 --voxel-size 0.05
```

**4. 시각화 없이 파일만 저장:**
```bash
python reconstruct_3d.py session_20251027_113038 --no-visualize
```

## 📊 처리 과정

1. **데이터 로드**: RGB 이미지, Depth 맵, Intrinsics, Extrinsics
2. **백프로젝션**: 2D 픽셀 → 3D 카메라 좌표
3. **월드 변환**: 카메라 좌표 → 월드 좌표
4. **포인트 병합**: 모든 프레임의 포인트 합치기
5. **다운샘플링**: Voxel grid로 포인트 수 최적화
6. **이상치 제거**: Statistical Outlier Removal
7. **저장 & 시각화**

## 📁 출력 파일 형식

### PLY (권장)
```bash
python reconstruct_3d.py session_20251027_113038 --output scene.ply
```
- 가장 범용적인 포맷
- MeshLab, CloudCompare 등에서 열 수 있음

### PCD (Open3D 전용)
```bash
python reconstruct_3d.py session_20251027_113038 --output scene.pcd
```
- Open3D에 최적화
- 바이너리 형식으로 빠름

### XYZ (텍스트)
```bash
python reconstruct_3d.py session_20251027_113038 --output scene.xyz
```
- 간단한 텍스트 형식
- X Y Z R G B 형식

## 🎨 시각화 조작법

- **마우스 드래그**: 카메라 회전
- **마우스 휠**: 줌 인/아웃
- **Shift + 드래그**: 카메라 이동
- **Q 또는 ESC**: 종료

## 🔧 파라미터 튜닝

### Voxel Size 조정
- **0.005m**: 매우 높은 품질, 느림, 큰 파일
- **0.01m (기본)**: 균형잡힌 품질과 속도
- **0.02m**: 빠른 처리, 작은 파일
- **0.05m**: 미리보기용

### 이상치 제거 강도 조정
코드에서 수정 가능 (`reconstruct_3d.py` 179-182줄):
```python
self.global_pcd, _ = self.global_pcd.remove_statistical_outlier(
    nb_neighbors=20,  # 이웃 포인트 수 (높을수록 강함)
    std_ratio=2.0     # 표준편차 비율 (낮을수록 강함)
)
```

## 📐 좌표계 정보

- **카메라 좌표계**: OpenCV 규칙 (Z축이 앞, Y축이 아래)
- **월드 좌표계**: ARKit 규칙 (Y축이 위, Z축이 뒤)
- **단위**: 미터(m)

## ⚠️ 문제 해결

### 포인트가 너무 많음
```bash
python reconstruct_3d.py session_20251027_113038 --voxel-size 0.02
```

### 포인트가 이상한 위치에 있음
- Extrinsics 확인
- Depth 값의 유효 범위 확인 (코드 117줄)

### 색상이 이상함
- RGB와 Depth 해상도 불일치 확인
- 코드에서 자동 리사이즈 처리됨

## 🎯 다음 단계

생성된 PLY 파일을 다음 도구로 추가 처리 가능:
- **MeshLab**: 메쉬 생성, 필터링
- **CloudCompare**: 정밀 측정, 분석
- **Blender**: 3D 모델링, 렌더링
- **COLMAP**: SfM (Structure from Motion)
