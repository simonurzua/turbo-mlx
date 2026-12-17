import Foundation
import MLX

/// FL2VA and Ref2VA from Vincent Gourbin's minimax-h3-swift-mlx (b5c90faf04d222c1bb7e2cd973f69dd2a3b65259).
/// Adapted to Turbo's tokenizer, synchronous callbacks, and prequantized int4 checkpoints.
final class H3VideoModel: VideoFamilyModel {
    let bits: Int? = 4
    var lowRam = true
    private let pipeline: H3Pipeline

    private let ref2va: Bool

    init(folder: URL, ref2va: Bool = false) throws {
        self.ref2va = ref2va
        if H3CompactCheckpoint.exists(folder) {
            guard !ref2va else {
                throw H3Error.invalidConfiguration("The compact H3 checkpoint supports FL2VA only.")
            }
            try H3CompactCheckpoint.validateFolder(folder)
        } else {
            for component in ["text_encoder", ref2va ? "transformer_ref" : "transformer"] {
                let url = H3PrequantizedCheckpoint.url(modelDirectory: folder, component: component, quantization: .int4)
                guard FileManager.default.isReadableFile(atPath: url.path) else {
                    throw H3Error.modelNotFound("Missing H3 Q4 export at \(url.path)")
                }
                let bytes = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
                try H3WeightLoader.checkResidentSize(bytes, component: component)
            }
        }
        pipeline = H3Pipeline(modelDirectory: folder)
    }

    // The two images participate in prompt encoding. Defer it until the full request is available.
    func isCached(_ prompt: String) -> Bool { false }
    func encode(_ prompt: String) throws {}
    func promptsEncoded() {}

    func generate(
        _ request: FamilyRequest, phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void, isCancelled: () -> Bool
    ) throws -> GeneratedImage {
        throw H3Error.invalidInput("H3 generates video.")
    }

    func totalSteps(_ request: FamilyRequest) -> Int { request.steps }

    static func frameCount(_ request: FamilyRequest) throws -> Int {
        let frames = request.frames ?? 124
        guard request.fps ?? 24 == 24, (22...360).contains(frames),
              try H3Geometry.alignNumFrames(frames) == frames else {
            throw H3Error.invalidInput("H3 requires 24 fps and 17n + 5 frames between 22 and 360 frames.")
        }
        return frames
    }

    func resolvedFrames(_ request: FamilyRequest) throws -> Int? {
        guard !request.autoDuration else { throw H3Error.invalidInput("H3 requires a fixed duration.") }
        return try Self.frameCount(request)
    }

    static func prepare(_ request: FamilyRequest, ref2va: Bool = false,
                        isCancelled: () -> Bool = { false }) throws -> H3GenerationRequest {
        if ref2va {
            guard request.imagePaths.isEmpty, request.lastImagePath == nil else {
                throw H3Error.invalidInput("Ref2VA does not accept first or last frames.")
            }
        } else if !request.references.isEmpty {
            throw H3Error.invalidInput("Use the Ref2VA model for references.")
        }
        guard request.imagePaths.count <= 1, request.keyframes.isEmpty, request.referenceVideo == nil,
              request.retake == nil, request.extend == nil, !request.quality, !request.autoDuration,
              request.speed == nil, request.secondPass == "none" else {
            throw H3Error.invalidInput("Unsupported H3 video controls.")
        }
        guard request.width > 0, request.height > 0, request.width % 32 == 0, request.height % 32 == 0,
              (1...50).contains(request.steps) else {
            throw H3Error.invalidInput("H3 needs sides divisible by 32 and 1 to 50 steps.")
        }
        var input = H3GenerationRequest(prompt: request.prompt)
        input.numFrames = try frameCount(request)
        input.width = request.width
        input.height = request.height
        input.seed = UInt64(truncatingIfNeeded: request.seed)
        // The port counts both endpoints of the sigma grid.
        input.numInferenceSteps = request.steps + 1
        input.image = try request.imagePath.map { try H3KeyframeImage.load(from: URL(fileURLWithPath: $0)) }
        input.lastImage = try request.lastImagePath.map { try H3KeyframeImage.load(from: URL(fileURLWithPath: $0)) }
        if ref2va {
            input.references = try H3MediaDecoder.references(paths: request.references, frames: input.numFrames,
                                                             isCancelled: isCancelled)
        }
        return input
    }

    func generateVideo(
        _ request: FamilyRequest, phase: (GenerationPhase) -> Void, progress: (Int, Int) -> Void,
        isCancelled: () -> Bool, audio: (MLXArray?, Int) throws -> Void, frames: (MLXArray) throws -> Void
    ) throws -> GeneratedClip {
        let input = try Self.prepare(request, ref2va: ref2va, isCancelled: isCancelled)
        let result = try pipeline.generate(input, phase: phase, progress: progress, isCancelled: isCancelled)
        if isCancelled() { throw GenerationError.cancelled }
        try audio(result.audioWaveform, result.sampleRate)
        // Bound the RGB-to-BGRA conversion and the writer's host copy.
        for start in stride(from: 0, to: result.videoFrames.dim(0), by: 8) {
            if isCancelled() { throw GenerationError.cancelled }
            try frames(result.videoFrames[start ..< min(start + 8, result.videoFrames.dim(0))])
        }
        return GeneratedClip(width: request.width, height: request.height, frames: result.videoFrames.dim(0),
                             fps: Double(result.fps))
    }
}
