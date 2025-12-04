import UIKit
import ARKit

class ViewController: UIViewController, ARSessionDelegate {

    @IBOutlet weak var cameraImageView: UIImageView!
    @IBOutlet weak var depthImageView: UIImageView!
    @IBOutlet weak var arView: ARSCNView!
    @IBOutlet weak var captureButton: UIButton!
    @IBOutlet weak var frameCountLabel: UILabel!

    var frameIndex = 0
    var sessionFolder: URL!
    var currentFrame: ARFrame?  // 최신 프레임 저장용

    override func viewDidLoad() {
        super.viewDidLoad()

        arView.session.delegate = self
        
        // 캡처 버튼 설정
        setupCaptureButton()
        
        // 프레임 카운트 라벨 초기화
        frameCountLabel.text = "Captured: 0 frames"

        let configuration = ARWorldTrackingConfiguration()
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics = .sceneDepth
        }
        arView.session.run(configuration)

        // 세션 폴더 생성
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyyMMdd_HHmmss"
        sessionFolder = getDocumentsDirectory()
            .appendingPathComponent("session_" + fmt.string(from: Date()))
        try? FileManager.default.createDirectory(
            at: sessionFolder,
            withIntermediateDirectories: true
        )
        
        print("📁 Session folder: \(sessionFolder.path)")
    }
    
    // MARK: - Capture Button Setup
    func setupCaptureButton() {
        captureButton.layer.cornerRadius = 35
        captureButton.backgroundColor = .systemBlue
        captureButton.setTitle("📸", for: .normal)
        captureButton.titleLabel?.font = UIFont.systemFont(ofSize: 40)
        captureButton.addTarget(self, action: #selector(captureButtonTapped), for: .touchUpInside)
    }
    
    // MARK: - Capture Button Action
    @objc func captureButtonTapped() {
        guard let frame = currentFrame else {
            print("⚠️ No frame available")
            return
        }
        
        // 버튼 애니메이션
        UIView.animate(withDuration: 0.1, animations: {
            self.captureButton.transform = CGAffineTransform(scaleX: 0.9, y: 0.9)
        }) { _ in
            UIView.animate(withDuration: 0.1) {
                self.captureButton.transform = .identity
            }
        }
        
        // 데이터 저장
        saveCurrentFrame(frame)
        
        frameIndex += 1
        frameCountLabel.text = "Captured: \(frameIndex) frames"
        print("✅ Frame \(frameIndex - 1) captured!")
    }
    
    // MARK: - Save Current Frame
    func saveCurrentFrame(_ frame: ARFrame) {
        let idx = frameIndex

        // 1) RGB 저장
        if let rgb = UIImage(pixelBuffer: frame.capturedImage,
                             orientation: .right) {
            saveRGBImage(rgb, index: idx)
        }

        // 2) Depth CSV + Meta 저장 (회전 반영)
        if let depthMap = frame.sceneDepth?.depthMap {
            saveDepthCSVRotated(depthMap, index: idx)
            saveMetaInfoRotated(depthMap: depthMap,
                                rgbBuffer: frame.capturedImage,
                                index: idx)
        }

        // 3) Intrinsics 저장 & 로그
        saveIntrinsics(frame.camera.intrinsics,
                       width: Int(frame.camera.imageResolution.width),
                       height: Int(frame.camera.imageResolution.height),
                       index: idx)

        // 4) Extrinsics 저장 & 로그
        saveExtrinsics(frame.camera.transform, index: idx)

        // 5) PoseInfo 저장 & 로그
        savePoseInfo(frame.camera,
                     timestamp: frame.timestamp,
                     index: idx)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // 최신 프레임 저장
        currentFrame = frame
        
        // 화면 표시 (회전 보정된 UIImage)
        DispatchQueue.main.async {
            if let rgb = UIImage(pixelBuffer: frame.capturedImage,
                                 orientation: .right) {
                self.cameraImageView.image = rgb
            }
            if let depthMap = frame.sceneDepth?.depthMap,
               let depthImg = self.depthMapToGrayscaleImage(depthMap) {
                self.depthImageView.image = depthImg
            }
        }
    }

    // MARK: – Save RGB Image
    func saveRGBImage(_ image: UIImage, index: Int) {
        let fn = sessionFolder
            .appendingPathComponent("rgb_\(String(format: "%04d", index)).jpg")
        if let data = image.jpegData(compressionQuality: 1.0) {
            try? data.write(to: fn)
        }
    }

    // MARK: – Save Depth CSV (90° CW 회전)
    func saveDepthCSVRotated(_ depthBuffer: CVPixelBuffer, index: Int) {
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(depthBuffer)
        let h = CVPixelBufferGetHeight(depthBuffer)
        let base = CVPixelBufferGetBaseAddress(depthBuffer)!
        let buf = base.assumingMemoryBound(to: Float32.self)

        // 원본 2D 배열
        var orig = [[Float32]](
            repeating: [Float32](repeating: 0, count: w),
            count: h
        )
        for y in 0..<h {
            for x in 0..<w {
                orig[y][x] = buf[y * w + x]
            }
        }

        // 회전된 크기 rw=h, rh=w
        let rw = h, rh = w
        var csv = "# depth in meters\n"
        for y in 0..<rh {
            for x in 0..<rw {
                let d = orig[rw - 1 - x][y]  // (x,y) → (y, H-1-x)
                csv += "\(d)"
                if x < rw - 1 { csv += "," }
            }
            csv += "\n"
        }

        let fn = sessionFolder
            .appendingPathComponent("depth_\(String(format: "%04d", index)).csv")
        try? csv.write(to: fn, atomically: true, encoding: .utf8)
    }

    // MARK: – Save Meta Info (회전 해상도 기록)
    func saveMetaInfoRotated(depthMap: CVPixelBuffer,
                             rgbBuffer: CVPixelBuffer,
                             index: Int) {
        let ow = CVPixelBufferGetWidth(rgbBuffer)
        let oh = CVPixelBufferGetHeight(rgbBuffer)
        let dw = CVPixelBufferGetWidth(depthMap)
        let dh = CVPixelBufferGetHeight(depthMap)

        // 회전 후 해상도
        let rotRW = oh, rotRH = ow
        let rotDW = dh, rotDH = dw

        let meta = """
        # Image resolution
        RGB: \(rotRW)x\(rotRH)
        Depth: \(rotDW)x\(rotDH)
        Depth unit: meter
        """
        let fn = sessionFolder
            .appendingPathComponent("meta_\(String(format: "%04d", index)).txt")
        try? meta.write(to: fn, atomically: true, encoding: .utf8)

        print("[Meta] RGB \(rotRW)x\(rotRH), Depth \(rotDW)x\(rotDH)")
    }

    // MARK: – Save Intrinsics (보정 후) & Console Log
    func saveIntrinsics(_ K: simd_float3x3,
                        width: Int, height: Int,
                        index: Int) {
        // 회전 보정 매트릭스 M (90° CW)
        let h = Float(height)
        let M = simd_float3x3(rows: [
            SIMD3( 0,  -1,  h),
            SIMD3( 1,   0,  0),
            SIMD3( 0,   0,  1)
        ])
        let Kcorr = M * K

        print("[Intrinsics] Kcorr =\n\(Kcorr)")

        let fn = sessionFolder
          .appendingPathComponent("intrinsics_\(String(format: "%04d", index)).txt")
        var txt = "# fx', fy', cx', cy' from rotated intrinsics (row-major)\n"
        // simd_float3x3는 column-major이므로 전치해서 row-major로 저장
        for r in 0..<3 {
            for c in 0..<3 {
                txt += "\(Kcorr[c][r])" + (c<2 ? "," : "")
            }
            txt += "\n"
        }
        try? txt.write(to: fn, atomically: true, encoding: .utf8)
    }

    // MARK: – Save Extrinsics & Console Log
    func saveExtrinsics(_ T: simd_float4x4, index: Int) {
        // Extrinsics는 3D 공간에서의 카메라 위치/방향이므로
        // 이미지 회전과 무관하게 원본 그대로 사용
        print("[Extrinsics] T =\n\(T)")

        let fn = sessionFolder
            .appendingPathComponent("extrinsics_\(String(format: "%04d", index)).txt")
        var txt = "# Camera-to-World transform (4x4 matrix, row-major)\n"
        // simd_float4x4는 column-major이므로 전치해서 row-major로 저장
        for r in 0..<4 {
            for c in 0..<4 {
                txt += "\(T[c][r])" + (c<3 ? "," : "")
            }
            txt += "\n"
        }
        try? txt.write(to: fn, atomically: true, encoding: .utf8)
    }

    // MARK: – Save Pose Info & Console Log
    func savePoseInfo(_ camera: ARCamera,
                      timestamp: TimeInterval,
                      index: Int) {
        let angles = camera.eulerAngles
        let tracking: String
        switch camera.trackingState {
        case .notAvailable:   tracking = "notAvailable"
        case .limited(let r): tracking = "limited(\(r))"
        case .normal:         tracking = "normal"
        @unknown default:     tracking = "unknown"
        }

        let info = """
        # Pose Metadata
        Timestamp: \(timestamp)
        EulerAngles (rad): pitch=\(angles.x), yaw=\(angles.y), roll=\(angles.z)
        TrackingState: \(tracking)
        """
        let fn = sessionFolder
            .appendingPathComponent("poseinfo_\(String(format: "%04d", index)).txt")
        try? info.write(to: fn, atomically: true, encoding: .utf8)

        print("[PoseInfo] \(info)")
    }

    // MARK: – Depth → Grayscale UIImage (회전 포함)
    func depthMapToGrayscaleImage(_ depthMap: CVPixelBuffer) -> UIImage? {
        CVPixelBufferLockBaseAddress(depthMap, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }

        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)

        let ci = CIImage(cvPixelBuffer: depthMap)
            .applyingFilter("CIColorControls", parameters: [
                "inputBrightness": 0.0,
                "inputContrast": 3.0,
                "inputSaturation": 0.0
            ])
            .oriented(.right)

        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci,
                                         from: CGRect(x: 0,
                                                      y: 0,
                                                      width: width,
                                                      height: height))
        else { return nil }
        return UIImage(cgImage: cg)
    }

    // MARK: – Documents Directory
    func getDocumentsDirectory() -> URL {
        FileManager.default
            .urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
}

// MARK: – UIImage Extension for PixelBuffer → UIImage with Orientation
extension UIImage {
    convenience init?(pixelBuffer: CVPixelBuffer,
                      orientation: CGImagePropertyOrientation) {
        let ci = CIImage(cvPixelBuffer: pixelBuffer)
                 .oriented(orientation)
        let ctx = CIContext()
        guard let cg = ctx.createCGImage(ci, from: ci.extent) else {
            return nil
        }
        self.init(cgImage: cg)
    }
}
