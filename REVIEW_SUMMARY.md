# LiDAR 3D Reconstruction - 최종 검토 완료

## ✅ 수정된 문제들

### 1. **Extrinsics 행렬 저장 문제 (해결됨)**
- **문제**: Column-major 행렬을 row-major로 전치하지 않고 저장
- **해결**: `T[c][r]`로 전치하여 저장
- **파일**: `ViewController.swift` (Line 197)

### 2. **Intrinsics 행렬 저장 문제 (해결됨)**
- **문제**: Column-major 행렬을 row-major로 전치하지 않고 저장
- **해결**: `Kcorr[c][r]`로 전치하여 저장
- **파일**: `ViewController.swift` (Line 177)

### 3. **Python Intrinsics 파라미터 추출 문제 (해결됨)**
- **문제**: 전치되지 않은 행렬 형식으로 파라미터 추출
- **해결**: 표준 row-major 형식으로 파라미터 추출
- **파일**: `reconstruct_3d.py` (Line 100-110)

## 📁 최종 파일 구조

```
LiDAR3DRecon/
├── LiDAR3DRecon/                    # iOS 앱
│   └── ViewController.swift         # 데이터 수집 코드
├── .venv312/                        # Python 3.12 가상환경
├── session_YYYYMMDD_HHMMSS/         # 수집된 데이터
│   ├── rgb_XXXX.jpg
│   ├── depth_XXXX.csv
│   ├── intrinsics_XXXX.txt
│   ├── extrinsics_XXXX.txt
│   ├── meta_XXXX.txt
│   └── poseinfo_XXXX.txt
├── reconstruct_3d.py                # 3D Reconstruction 스크립트
├── requirements.txt                 # Python 패키지 목록
└── README_3D_RECONSTRUCTION.md      # 사용 가이드
```

## 🔍 데이터 형식 검증

### Intrinsics (3x3, row-major)
```
[ fx'  0   cx' ]
[  0  fy'  cy' ]
[  0   0    1  ]
```
- fx', fy': 회전 보정된 focal length
- cx', cy': 회전 보정된 principal point

### Extrinsics (4x4, row-major)
```
[ R11  R12  R13  tx ]
[ R21  R22  R23  ty ]
[ R31  R32  R33  tz ]
[  0    0    0   1  ]
```
- R: 회전 행렬 (Camera-to-World)
- t: 평행이동 벡터 (월드 좌표계에서 카메라 위치)

### Depth (CSV, meters)
- 해상도: 192 x 256 (H x W)
- 단위: 미터 (m)
- 90도 CW 회전 적용됨

### RGB (JPG)
- 해상도: 1440 x 1920 (H x W)
- 90도 CW 회전 적용됨

## 🎯 3D Reconstruction 프로세스

1. **데이터 로드**
   - RGB, Depth, Intrinsics, Extrinsics 읽기

2. **백프로젝션 (Deprojection)**
   ```python
   x_cam = (u - cx) * z / fx
   y_cam = (v - cy) * z / fy
   z_cam = z
   ```

3. **월드 좌표 변환**
   ```python
   P_world = T @ [x_cam, y_cam, z_cam, 1]^T
   ```

4. **포인트 병합**
   - 모든 프레임의 포인트를 하나의 포인트 클라우드로 결합

5. **후처리**
   - Voxel 다운샘플링 (중복 제거)
   - Statistical Outlier Removal (이상치 제거)

6. **저장 & 시각화**
   - PLY 형식으로 저장
   - Open3D로 시각화

## 🚀 사용 방법

### 1단계: 데이터 수집
1. Xcode에서 iOS 앱 빌드 (Cmd + R)
2. iPhone으로 장면 촬영 (0.5초 간격 자동 저장)
3. 데이터 다운로드 (Xcode > Window > Devices and Simulators)

### 2단계: 3D Reconstruction
```bash
cd /Users/yeonukkim/Desktop/LiDAR3DRecon
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS
```

### 3단계: 시각화
- Open3D 뷰어가 자동으로 열림
- 마우스 드래그: 회전
- 마우스 휠: 줌
- Shift + 드래그: 이동

## ⚙️ 권장 설정

### 일반적인 경우
```bash
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS \
    --voxel-size 0.01
```

### 고품질 (더 많은 포인트)
```bash
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS \
    --voxel-size 0.005
```

### 빠른 미리보기
```bash
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS \
    --voxel-size 0.02 \
    --start 3
```

### 초기 불안정 프레임 제외
```bash
.venv312/bin/python reconstruct_3d.py session_YYYYMMDD_HHMMSS \
    --start 3
```
(ARKit이 초기화되는 처음 2-3프레임은 Translation이 0일 수 있음)

## 📝 주의사항

1. **LiDAR 지원 기기**
   - iPhone 12 Pro 이상
   - iPad Pro (2020년 이후)

2. **촬영 팁**
   - 천천히 움직이기 (빠르면 tracking 실패)
   - 충분한 조명 확보
   - 텍스처가 있는 환경 선호

3. **데이터 품질**
   - 첫 2-3 프레임은 ARKit 초기화로 불안정할 수 있음
   - `--start 3` 옵션으로 초기 프레임 제외 권장

4. **메모리**
   - 많은 프레임 처리 시 메모리 사용량 증가
   - Voxel 다운샘플링으로 조절

## ✨ 완료!

모든 코드가 검토되고 수정되었습니다. 새로운 데이터를 수집하면 정확한 3D reconstruction이 가능합니다!
