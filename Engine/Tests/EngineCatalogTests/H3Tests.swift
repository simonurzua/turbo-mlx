import AVFoundation
import Foundation
import ImageIO
import MLX
import MLXNN
import Metal
import Testing
@testable import TurboCLIKit
@testable import TurboEngineCore

@Suite(.serialized) struct H3Tests {
    // SwiftPM alone doesn't build MLX's Metal shaders. Use the engine build when present.
    private static let metalReady: Bool = {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let library = root.appending(path: "build/engine/Build/Products/Release/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib")
        guard FileManager.default.isReadableFile(atPath: library.path), MTLCreateSystemDefaultDevice() != nil else { return false }
        GPU.metallib = library
        return true
    }()

    private let model = ModelDescriptor(name: "H3", detail: "", family: .h3, source: .local(path: "/tmp/h3"))

    private func picture(_ url: URL, red: Bool) throws {
        let context = try #require(CGContext(data: nil, width: 8, height: 4, bitsPerComponent: 8, bytesPerRow: 0,
                                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(red: red ? 1 : 0, green: 0, blue: red ? 0 : 1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 8, height: 4))
        let dest = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(dest, try #require(context.makeImage()), nil)
        try #require(CGImageDestinationFinalize(dest))
    }

    @Test func compactFL2VAUsesPublishedFiles() throws {
        let descriptor = try #require(ModelCatalog.builtIn.first { $0.family == .h3 })
        #expect(descriptor.repo == ModelDescriptor.compactH3Repo)
        #expect(descriptor.defaultSteps == 30)
        let part = try #require(DownloadPart.parts(for: descriptor).first)
        #expect(part.patterns.contains("adaln_cache.safetensors"))
        #expect(!part.patterns.contains("transformer/*.safetensors"))
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for file in ModelDescriptor.compactH3Files {
            try Data().write(to: root.appending(path: file))
        }
        let config = Data(#"{"model_type":"minimax_h3","partition":"fl2va"}"#.utf8)
        try config.write(to: root.appending(path: "config.json"))
        #expect(ModelLocator.isComplete(root, family: .h3))
        #expect(!ModelLocator.isComplete(root, family: .h3Ref))
        let spec = ModelSpec(family: descriptor.family.rawValue, path: root.path, name: descriptor.name,
                             variant: nil, lowRam: true, textEncoderPath: nil, quantize: nil)
        let loaded = try FamilyLoader.load(spec)
        #expect(loaded is H3VideoModel)
        #expect(loaded.bits == 4)
        #expect(throws: H3Error.self) { try H3VideoModel(folder: root, ref2va: true) }

        try FileManager.default.removeItem(at: root.appending(path: "adaln_cache.safetensors"))
        #expect(!ModelLocator.isComplete(root, family: .h3))
        do {
            _ = try FamilyLoader.load(spec)
            Issue.record("An incomplete compact H3 package was accepted")
        } catch H3Error.modelNotFound(let message) {
            #expect(message.contains("adaln_cache.safetensors"))
            #expect(!message.contains("mlx-prequantized/int4"))
        }
    }

    @Test func compactRef2VAUsesPublishedFiles() throws {
        let descriptor = try #require(ModelCatalog.builtIn.first { $0.family == .h3Ref })
        #expect(descriptor.repo == ModelDescriptor.compactH3RefRepo)
        let part = try #require(DownloadPart.parts(for: descriptor).first)
        #expect(part.patterns.contains("transformer.safetensors"))
        #expect(!part.patterns.contains("adaln_cache.safetensors"))
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for file in ModelDescriptor.compactH3RefFiles { try Data().write(to: root.appending(path: file)) }
        try Data(#"{"model_type":"minimax_h3","partition":"ref2va"}"#.utf8).write(to: root.appending(path: "config.json"))
        #expect(ModelLocator.isComplete(root, family: .h3Ref))
        #expect(!ModelLocator.isComplete(root, family: .h3))
        #expect(try H3VideoModel(folder: root, ref2va: true).bits == 4)
        #expect(throws: H3Error.self) { try H3VideoModel(folder: root) }
        try FileManager.default.removeItem(at: root.appending(path: "audio_vae.safetensors"))
        #expect(!ModelLocator.isComplete(root, family: .h3Ref))
        #expect(throws: H3Error.self) { try H3VideoModel(folder: root, ref2va: true) }
    }

    @Test func compactRefMemoryCheckUsesTransformerSize() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for file in ModelDescriptor.compactH3RefFiles { try Data().write(to: root.appending(path: file)) }
        try Data(#"{"model_type":"minimax_h3","partition":"ref2va"}"#.utf8).write(to: root.appending(path: "config.json"))
        let transformer = try FileHandle(forWritingTo: root.appending(path: "transformer.safetensors"))
        try transformer.truncate(atOffset: UInt64(4) << 30)
        try transformer.close()
        let model = ModelDescriptor(name: "Ref2VA", detail: "", family: .h3Ref, source: .local(path: root.path))
        #expect(MemoryEstimate.peak(model: model, size: PixelSize(width: 512, height: 512), frames: 22,
                                    lowMemory: true, memory: 32) == 4)
    }

    @Test(.enabled(if: H3Tests.metalReady)) func compactRefDecoderPreservesHeadInterleaving() throws {
        try Device.withDefaultDevice(.gpu) {
            var config = H3VideoVAEConfig()
            config.decoderNumAttentionHeads = 2
            config.decoderAttentionHeadDim = 2
            let raw: [String: MLXArray] = [
                "decoder.transformer_blocks.0.attn.to_qkv.weight": MLXArray((0..<12).map(Float.init), [12, 1]),
                "decoder.transformer_blocks.0.ff.w1.weight": MLXArray([Float(1), 2, 3, 4], [4, 1]),
            ]
            let weights = try H3WeightLoader.videoWeights(raw, directory: URL(fileURLWithPath: "/tmp"),
                config: config, includeEncoder: false, includeDecoder: true)
            let prefix = "decoder.transformer_blocks.0.attn."
            #expect(try #require(weights[prefix + "to_q.weight"]).asType(.float32).asArray(Float.self) == [0, 1, 6, 7])
            #expect(try #require(weights[prefix + "to_k.weight"]).asType(.float32).asArray(Float.self) == [2, 3, 8, 9])
            #expect(try #require(weights[prefix + "to_v.weight"]).asType(.float32).asArray(Float.self) == [4, 5, 10, 11])
            #expect(try #require(weights["decoder.transformer_blocks.0.ff.proj.weight"]).asType(.float32).asArray(Float.self) == [1, 2, 3, 4])
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func compactRefTransformerSplitsPackedProjections() throws {
        try Device.withDefaultDevice(.gpu) {
            let raw: [String: MLXArray] = [
                "blocks.0.attn.qkv_proj.weight": MLXArray((0..<6).map(UInt32.init), [6, 1]),
                "final_layer.adaln_proj.linear.weight": MLXArray([UInt32(8)], [1, 1]),
                "time_embedder.proj_in.weight": MLXArray([Float(7)], [1, 1]),
                "time_embedder.proj_out.bias": MLXArray([Float(9)]),
                "rope.inv_freq": MLXArray([Float(1)]),
            ]
            let weights = try H3CompactCheckpoint.transformerWeights(raw)
            let prefix = "transformer_blocks.0.attn."
            #expect(try #require(weights[prefix + "to_q.weight"]).asArray(UInt32.self) == [0, 1])
            #expect(try #require(weights[prefix + "to_k.weight"]).asArray(UInt32.self) == [2, 3])
            #expect(try #require(weights[prefix + "to_v.weight"]).asArray(UInt32.self) == [4, 5])
            #expect(weights["norm_out.linear.weight"] != nil)
            #expect(try #require(weights["time_embedder.linear_1.weight"]).asArray(Float.self) == [7])
            #expect(try #require(weights["time_embedder.linear_2.bias"]).asArray(Float.self) == [9])
            #expect(weights["rope.inv_freq"] == nil)
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func refTransformerUsesReleasedRotaryFrequencies() {
        Device.withDefaultDevice(.gpu) {
            let rope = H3RotaryPosEmbed(ropeFreqDim: 2, ropeTheta: 10_000,
                                        inverseFrequencies: MLXArray([Float(1), 0.25]))
            let positions = MLXArray([Float(0), 0, 4], [1, 3])
            let result = rope(positions)
            let values = result.cos.asArray(Float.self)
            #expect(abs(values[5] - cosf(1)) < 0.0001)
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func compactRefLoadsCompleteSyntheticTransformer() throws {
        try Device.withDefaultDevice(.gpu) {
            var config = H3TransformerConfig()
            config.numAttentionHeads = 1
            config.attentionHeadDim = 64
            config.hiddenSize = 64
            config.numLayers = 1
            config.numRefinerLayers = 1
            config.ffnDim = 64
            config.textDim = 64
            config.freqDim = 64
            config.timeEmbedHiddenDim = 64
            config.timeEmbedDim = 64
            config.ropeFreqDim = 8
            let original = H3Transformer(config: config, packedGateFirst: true)
            quantize(model: original) { path, module in
                guard module is Linear, !path.hasPrefix("time_embedder"),
                      !["proj_in", "audio_proj_in", "proj_out", "audio_proj_out"].contains(path) else { return nil }
                return (groupSize: 64, bits: 4, mode: .affine)
            }
            var raw = [String: MLXArray]()
            var fused = [String: [String: MLXArray]]()
            for (name, value) in original.parameters().flattened() {
                var source = name.replacingOccurrences(of: "transformer_blocks.", with: "blocks.")
                    .replacingOccurrences(of: "token_refiner.refiner_blocks.", with: "token_refiner.blocks.")
                    .replacingOccurrences(of: "audio_proj_in.", with: "audio_patch_proj.")
                    .replacingOccurrences(of: "context_embedder.", with: "condition_proj.")
                    .replacingOccurrences(of: "time_embedder.linear_1.", with: "time_embedder.proj_in.")
                    .replacingOccurrences(of: "time_embedder.linear_2.", with: "time_embedder.proj_out.")
                    .replacingOccurrences(of: "norm_out.norm.", with: "final_layer.norm.")
                    .replacingOccurrences(of: "norm_out.linear.", with: "final_layer.adaln_proj.linear.")
                    .replacingOccurrences(of: "audio_proj_out.", with: "final_layer.audio_out.")
                    .replacingOccurrences(of: ".attn.norm_q.", with: ".attn.q_norm.")
                    .replacingOccurrences(of: ".attn.norm_k.", with: ".attn.k_norm.")
                    .replacingOccurrences(of: ".attn.to_out.", with: ".attn.out_proj.")
                    .replacingOccurrences(of: ".ff.proj.", with: ".mlp.fc1.")
                    .replacingOccurrences(of: ".ff.out.", with: ".mlp.fc2.")
                if source.hasPrefix("proj_in.") { source = "video_patch_proj." + source.dropFirst("proj_in.".count) }
                if source.hasPrefix("proj_out.") { source = "final_layer.video_out." + source.dropFirst("proj_out.".count) }
                if let qkv = ["to_q", "to_k", "to_v"].first(where: { source.contains(".attn.\($0).") }) {
                    source = source.replacingOccurrences(of: ".attn.\(qkv).", with: ".attn.qkv_proj.")
                    fused[source, default: [:]][qkv] = value
                } else { raw[source] = value }
            }
            for (key, pieces) in fused {
                raw[key] = concatenated(try ["to_q", "to_k", "to_v"].map { try #require(pieces[$0]) }, axis: 0)
            }
            let remapped = try H3CompactCheckpoint.transformerWeights(raw)
            let loaded = H3Transformer(config: config, packedGateFirst: true)
            H3CompactCheckpoint.configureQuantized(loaded, weights: remapped, bits: 4)
            try H3WeightLoader.apply(weights: remapped, to: loaded, component: "synthetic compact Ref2VA")
            #expect(Set(loaded.parameters().flattened().map(\.0)) == Set(original.parameters().flattened().map(\.0)))
        }
    }

    @Test func referenceVideoOrientationMatchesAVFoundation() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(path: "rotated.mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 32,
        ])
        input.transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: 32, ty: 0)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: 64, kCVPixelBufferHeightKey as String: 32,
        ])
        writer.add(input)
        #expect(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        var pixelBuffer: CVPixelBuffer?
        #expect(CVPixelBufferCreate(nil, 64, 32, kCVPixelFormatType_32BGRA, nil, &pixelBuffer) == kCVReturnSuccess)
        let buffer = try #require(pixelBuffer)
        CVPixelBufferLockBaseAddress(buffer, [])
        let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<32 {
            for x in 0..<64 {
                let p = base + y * stride + x * 4
                p[0] = x < 32 ? 0 : 255
                p[1] = 0
                p[2] = x < 32 ? 255 : 0
                p[3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        #expect(adaptor.append(buffer, withPresentationTime: .zero))
        input.markAsFinished()
        await writer.finishWriting()
        #expect(writer.status == .completed)
        let asset = AVURLAsset(url: url)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        let (cg, _) = try await generator.image(at: .zero)
        let path = root.appending(path: "upright.png")
        let destination = try #require(CGImageDestinationCreateWithURL(path as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, cg, nil)
        #expect(CGImageDestinationFinalize(destination))
        let expected = try H3KeyframeImage.load(from: path)
        let actual = try #require(try await H3MediaDecoder.decodeVideo(at: url).frames.first)
        func color(_ image: H3KeyframeImage, row: Int) -> Int {
            let pixel = (row * image.height / 4 * image.width + image.width / 2) * 3
            return Int(image.pixels[pixel]) - Int(image.pixels[pixel + 2])
        }
        #expect(color(expected, row: 1) * color(actual, row: 1) > 0)
        #expect(color(expected, row: 3) * color(actual, row: 3) > 0)
    }

    @Test func variableRateReferenceKeepsVideoAndAudioInSync() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let videoURL = root.appending(path: "variable.mov")
        let writer = try AVAssetWriter(outputURL: videoURL, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 32, AVVideoHeightKey: 32,
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: 32, kCVPixelBufferHeightKey as String: 32,
        ])
        writer.add(input)
        #expect(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for (index, time) in [0.0, 0.2, 0.7].enumerated() {
            var output: CVPixelBuffer?
            #expect(CVPixelBufferCreate(nil, 32, 32, kCVPixelFormatType_32BGRA, nil, &output) == kCVReturnSuccess)
            let buffer = try #require(output)
            CVPixelBufferLockBaseAddress(buffer, [])
            let base = try #require(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            for y in 0..<32 { for x in 0..<32 {
                let pixel = base + y * stride + x * 4
                pixel[0] = index == 2 ? 255 : 0
                pixel[1] = index == 1 ? 255 : 0
                pixel[2] = index == 0 ? 255 : 0
                pixel[3] = 255
            } }
            CVPixelBufferUnlockBaseAddress(buffer, [])
            #expect(adaptor.append(buffer, withPresentationTime: CMTime(seconds: time, preferredTimescale: 600)))
        }
        writer.endSession(atSourceTime: CMTime(seconds: 1, preferredTimescale: 600))
        input.markAsFinished()
        await writer.finishWriting()
        #expect(writer.status == .completed)

        let audioURL = root.appending(path: "signal.wav")
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 32_000, channels: 1))
        let audio = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 38_400))
        audio.frameLength = 38_400
        let samples = try #require(audio.floatChannelData?[0])
        for index in 0..<Int(audio.frameLength) { samples[index] = index >= 25_600 && index < 28_800 ? 0.8 : 0 }
        do { let file = try AVAudioFile(forWriting: audioURL, settings: format.settings); try file.write(from: audio) }

        let composition = AVMutableComposition()
        let sourceVideo = AVURLAsset(url: videoURL)
        let sourceAudio = AVURLAsset(url: audioURL)
        let videoTrack = try #require(try await sourceVideo.loadTracks(withMediaType: .video).first)
        let audioTrack = try #require(try await sourceAudio.loadTracks(withMediaType: .audio).first)
        let destVideo = try #require(composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid))
        let destAudio = try #require(composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid))
        try destVideo.insertTimeRange(CMTimeRange(start: .zero, duration: CMTime(seconds: 1, preferredTimescale: 600)),
                                      of: videoTrack, at: CMTime(seconds: 0.1, preferredTimescale: 600))
        try destAudio.insertTimeRange(CMTimeRange(start: .zero, duration: CMTime(seconds: 1.2, preferredTimescale: 600)),
                                      of: audioTrack, at: .zero)
        let combined = root.appending(path: "combined.mov")
        let exporter = try #require(AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetPassthrough))
        try await exporter.export(to: combined, as: .mov)
        let reference = try await H3MediaDecoder.decodeVideo(at: combined, maxDuration: 1)
        #expect(reference.frames.count == 24)
        func dominant(_ index: Int) -> Int {
            let image = reference.frames[index]
            let offset = (image.height / 2 * image.width + image.width / 2) * 3
            return (0..<3).max(by: { image.pixels[offset + $0] < image.pixels[offset + $1] }) ?? -1
        }
        #expect(dominant(2) == 0)
        #expect(dominant(8) == 1)
        #expect(dominant(20) == 2)
        let sound = try #require(reference.audio)
        let rate = try #require(sound.sampleRate)
        func level(_ seconds: Double) -> Float { sound.samples[Int(seconds * Double(rate))] }
        #expect(abs(level(0.5)) < 0.05)
        #expect(level(0.82) > 0.5)
        let normalized = try H3ReferenceNormalizer.normalize([.video(reference)], numFrames: 22)
        guard case .video(let prepared) = try #require(normalized.first), let aligned = prepared.audio else {
            Issue.record("Missing prepared video or soundtrack")
            return
        }
        #expect(prepared.frames.count == 22)
        #expect(aligned.samples[Int(0.82 * 32_000)] > 0.5)
        let shifted = try #require(try await H3MediaDecoder.decodeAudioIfPresent(
            asset: AVURLAsset(url: combined), maxDuration: 1,
            timelineStart: CMTime(seconds: 0.1, preferredTimescale: 600)))
        let shiftedRate = try #require(shifted.sampleRate)
        #expect(shifted.samples[Int(0.72 * Double(shiftedRate))] > 0.5)
        let delayed = try #require(try await H3MediaDecoder.decodeAudioIfPresent(
            asset: AVURLAsset(url: combined), maxDuration: 1,
            timelineStart: CMTime(seconds: -0.1, preferredTimescale: 600)))
        let delayedRate = try #require(delayed.sampleRate)
        #expect(abs(delayed.samples[Int(0.05 * Double(delayedRate))]) < 0.05)
        #expect(delayed.samples[Int(0.92 * Double(delayedRate))] > 0.5)
    }

    @Test func shortReferenceSharesOneTimelineAcrossEncoders() throws {
        let first = H3KeyframeImage(width: 768, height: 768,
                                   pixels: Array(repeating: 0, count: 768 * 768 * 3))
        let last = H3KeyframeImage(width: 768, height: 768,
                                  pixels: Array(repeating: 255, count: 768 * 768 * 3))
        let soundtrack = H3AudioBuffer(channels: 1, frameCount: 32_000,
                                       samples: Array(repeating: 0.5, count: 32_000), sampleRate: 32_000)
        let input = H3VideoReference(frames: Array(repeating: first, count: 12) + [last], audio: soundtrack)
        let normalized = try H3ReferenceNormalizer.normalize([.video(input)], numFrames: 39)
        guard case .video(let clip) = try #require(normalized.first) else {
            Issue.record("Missing video reference")
            return
        }
        #expect(clip.frames.count == 22)
        #expect(clip.frames[12].pixels.first == 255)
        #expect(clip.frames.last?.pixels.first == 255)
        #expect(clip.audio?.frameCount == 17_333)
    }

    @Test func firstAndLastThroughWireAndPacking() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let first = root.appending(path: "red.png"), last = root.appending(path: "blue.png")
        try picture(first, red: true)
        try picture(last, red: false)
        for names in [["first", "last"], ["last"], ["first"], []] {
            var options = GenerateOptions(model: root.path)
            options.prompt = "a shifting light"
            options.size = PixelSize(width: 960, height: 544)
            if names.contains("first") { options.images = [first.path] }
            if names.contains("last") { options.lastImage = last.path }
            let plan = try GenerationPlan(options: options, model: model, memory: 64, pictureSize: { _ in nil })
            let line = plan.request(seed: 42, output: root.appending(path: "test.mp4"), modelPath: root,
                                    textEncoderPath: nil).commandLine(id: "h3")
            let params = try #require(try Wire.command(from: line).params)
            var request = FamilyRequest(prompt: params.prompt, seed: params.seed, width: params.width, height: params.height,
                                        steps: params.steps, guidance: params.guidance, flattenAlpha: false,
                                        frames: params.frames, fps: params.fps, imagePaths: params.imagePaths)
            request.lastImagePath = params.lastImage
            let input = try H3VideoModel.prepare(request)
            #expect(input.width == 960 && input.height == 544)
            #expect(input.numFrames == 124 && params.fps == 24)
            #expect(input.seed == 42 && input.numInferenceSteps == 20)
            let anchors = input.anchors
            #expect(anchors.map(\.name) == names)
            for (index, anchor) in anchors.enumerated() {
                let image = anchor.image.prepared(canvasWidth: 64, canvasHeight: 32, stretch: index == 0)
                #expect(image.pixels.count == 64 * 32 * 3)
                #expect(image.pixels[anchor.name == "first" ? 0 : 2] > 245)
            }
            guard Self.metalReady else { continue }
            try Device.withDefaultDevice(.gpu) {
                let layout = try H3Packing.buildPackedSequence(
                    textTokenTags: [1], numLatentFrames: H3Geometry.videoLatentNumFrames(input.numFrames),
                    latentHeight: 2, latentWidth: 4, numAudioLatents: 1, patchSize: (1, 2, 2),
                    keyframeAnchors: anchors.map(\.name))
                #expect(layout.numConditionVideoRows == names.count * 2)
                let positions = layout.positionIds.asArray(Float.self)
                for (i, name) in names.enumerated() {
                    let expected: Float = name == "first" ? 1 : 1 + 123 * (5.0 / 3)
                    #expect(abs(positions[(1 + 2 * i) * 3] - expected) < 0.001)
                }
            }
        }
    }

    @Test func rejectsOtherModesAndDurations() throws {
        var options = GenerateOptions(model: model.id)
        options.prompt = "test"
        func plan() throws -> GenerationPlan {
            try GenerationPlan(options: options, model: model, memory: 64, pictureSize: { _ in nil })
        }
        options.duration = 15
        #expect(try plan().frames == 345)
        options.duration = 1
        #expect(try plan().frames == 22)
        options.duration = 0.5
        #expect(throws: CLIError.self) { try plan() }
        options.duration = 5
        options.fps = 30
        #expect(throws: CLIError.self) { try plan() }
        options.fps = 24
        options.images = ["one.png", "extra.png"]
        #expect(throws: CLIError.self) { try plan() }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func compactModulationUsesCorrectTimestepSlots() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Device.withDefaultDevice(.gpu) {
            var config = H3TransformerConfig()
            config.hiddenSize = 2
            config.numLayers = 1
            let video = H3Scheduler(shift: 12)
            let audio = H3Scheduler(shift: 3)
            try video.setTimesteps(numInferenceSteps: 31)
            try audio.setTimesteps(numInferenceSteps: 31)
            let blocks = MLXArray((0..<(30 * 9 * 12)).map(Float.init), [30, 9, 12])
            let final = MLXArray((0..<(30 * 3 * 4)).map(Float.init), [30, 3, 4])
            try MLX.save(arrays: [
                "video_sigmas": MLXArray(video.sigmas), "audio_sigmas": MLXArray(audio.sigmas),
                "blocks.0.modulations": blocks, "final_modulations": final,
            ], metadata: ["format": "mere.run.minimax-h3-adaln-cache",
                          "source_revision": "ec19cc6daf5d8add9417c18e86b6b58cc6c55027"],
                url: root.appending(path: "adaln_cache.safetensors"))
            let cache = try H3CompactModulation(root: root, config: config)
            let step = 9
            let times = [video.timesteps[step], audio.timesteps[step]]
            let expected = blocks[step, 0..<6].split(parts: 6, axis: -1)
            for (value, wanted) in zip(cache.block(0, times: times), expected) {
                #expect(value.asArray(Float.self) == wanted.asArray(Float.self))
            }
            #expect(cache.output(times: times).asArray(Float.self) == final[step, 0..<2].asArray(Float.self))
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func q4ExportReloadAndForward() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try Device.withDefaultDevice(.gpu) {
            for component in ["transformer", "text_encoder"] {
                let block = H3FeedForward(dim: 64, innerDim: 64)
                var source = Dictionary(uniqueKeysWithValues: block.parameters().flattened())
                try H3WeightLoader.exportQ4(model: block, source: &source, root: root, component: component)
                let file = H3PrequantizedCheckpoint.url(modelDirectory: root, component: component, quantization: .int4)
                let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: file)
                #expect(metadata["bits"] == "4" && metadata["group_size"] == "64")
                #expect(arrays["proj.weight"]?.shape == [128, 8])
                #expect(arrays["proj.weight"]?.dtype == .uint32)
                #expect(arrays["proj.scales"]?.shape == [128, 1])
                #expect(arrays["proj.biases"]?.shape == [128, 1])
                let copy = H3FeedForward(dim: 64, innerDim: 64)
                try H3WeightLoader.loadQ4(copy, root: root, component: component, quantization: .int4)
                let input = MLXArray.ones([1, 64])
                let output = copy(input).asArray(Float.self)
                #expect(output == block(input).asArray(Float.self))
                #expect(output.contains { $0 != 0 })
                #expect(throws: H3Error.self) {
                    try H3PrequantizedCheckpoint.load(into: copy, from: file, component: "wrong", quantization: .int4)
                }
            }
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func tinyDiffusersExportAndDenoisingStep() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try Device.withDefaultDevice(.gpu) {
            try makeTransformer(root)
            let transformer = try H3WeightLoader.loadTransformer(modelDirectory: root, quantization: .int4)
            #expect(transformer.projIn.weight.dtype == .float32)
            #expect(transformer.blocks[0].ff.proj.weight.dtype == .uint32)
            let layout = try H3Packing.buildPackedSequence(textTokenTags: [1, 0], numLatentFrames: 2,
                                                           latentHeight: 2, latentWidth: 2, numAudioLatents: 1,
                                                           patchSize: (1, 2, 2), keyframeAnchors: ["first", "last"])
            let (times, indices) = H3Packing.buildRowTimesteps(layout: layout, videoTimestep: 0.1, audioTimestep: 0.2,
                                                               conditionVideoTimestep: 0.999, conditionAudioTimestep: 1)
            let output = transformer(videoRows: .ones([4, 96]), audioRows: .ones([2, 32]),
                                     textEmbeds: .ones([1, 2, 64]), timesteps: times, timestepIndices: indices, layout: layout)
            #expect(output.video.shape == [4, 96])
            #expect(output.audio.shape == [2, 32])
            #expect(output.video.asArray(Float.self).allSatisfy { $0.isFinite })
            #expect(output.audio.asArray(Float.self).allSatisfy { $0.isFinite })
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func compactQ4FolderEncodesTwoPictures() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try Device.withDefaultDevice(.gpu) {
            try makeConditioner(root)
            let pictures = [UInt8(0), 255].map { H3KeyframeImage(width: 32, height: 32, pixels: Array(repeating: $0, count: 32 * 32 * 3)) }
            let pipeline = H3Pipeline(modelDirectory: root)
            let first = try pipeline.encodePrompt("x", keyframes: pictures, quantization: .int4)
            let swapped = try pipeline.encodePrompt("x", keyframes: pictures.reversed(), quantization: .int4)
            #expect(first.tags.filter { $0 == H3Constants.videoTag }.count == 6)
            #expect(first.embeds.shape == [1, first.tags.count, 64])
            let values = first.embeds.asType(.float32).asArray(Float.self)
            #expect(values.allSatisfy { $0.isFinite })
            #expect(values != swapped.embeds.asType(.float32).asArray(Float.self))
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func quantizedVisionEncodesWideFirstFrame() {
        Device.withDefaultDevice(.gpu) {
            var config = Qwen3VLVisionConfig()
            config.depth = 1
            config.numHeads = 2
            config.hiddenSize = 128
            config.intermediateSize = 128
            config.outHiddenSize = 128
            config.numPositionEmbeddings = 16
            config.deepstackVisualIndexes = [0]
            let tower = Qwen3VLVisionTower(config: config)
            quantize(model: tower, groupSize: 64, bits: 8, filter: { path, module in
                path != "patch_embed" && module is Linear
            })
            let image = H3KeyframeImage(width: 704, height: 384,
                                        pixels: Array(repeating: 127, count: 704 * 384 * 3))
            let (patches, gridH, gridW) = image.visionPatches()
            let (embeds, taps) = tower(patches, gridH: gridH, gridW: gridW)
            #expect(embeds.shape == [264, 128])
            #expect(embeds.asArray(Float.self).allSatisfy { $0.isFinite })
            #expect(taps.count == 1)
            #expect(taps.first?.asArray(Float.self).allSatisfy { $0.isFinite } == true)
        }
    }

    private func makeTransformer(_ root: URL, component: String = "transformer") throws {
        let directory = root.appending(path: component)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var config = H3TransformerConfig()
        config.numAttentionHeads = 1
        config.hiddenSize = 64
        config.numLayers = 1
        config.numRefinerLayers = 1
        config.ffnDim = 128
        config.textDim = 64
        config.timeEmbedHiddenDim = 64
        config.timeEmbedDim = 64
        try JSONEncoder().encode(config).write(to: directory.appending(path: "config.json"))
        let weights = H3Transformer(config: config).parameters().flattened().map { key, value in
            let name = key.replacingOccurrences(of: ".to_out.", with: ".to_out.0.")
                .replacingOccurrences(of: ".ff.proj.", with: ".ff.net.0.proj.")
                .replacingOccurrences(of: ".ff.out.", with: ".ff.net.2.")
            return (name, value)
        }
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: weights), url: directory.appending(path: "model.safetensors"))
        try H3WeightLoader.exportQ4(modelDirectory: root, component: component)
    }

    private func makeConditioner(_ root: URL) throws {
        let directory = root.appending(path: "text_encoder")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var text = Qwen3VLTextConfig()
        text.hiddenSize = 64
        text.numAttentionHeads = 1
        text.numKeyValueHeads = 1
        text.intermediateSize = 64
        text.vocabSize = 16
        var vision = Qwen3VLVisionConfig()
        vision.depth = 1
        vision.numHeads = 1
        vision.hiddenSize = 64
        vision.intermediateSize = 64
        vision.outHiddenSize = 64
        vision.numPositionEmbeddings = 16
        vision.deepstackVisualIndexes = [0]
        struct Config: Encodable {
            let text_config: Qwen3VLTextConfig
            let vision_config: Qwen3VLVisionConfig
        }
        try JSONEncoder().encode(Config(text_config: text, vision_config: vision))
            .write(to: directory.appending(path: "config.json"))
        let encoder = Qwen3VLTextEncoder(config: text)
        let tower = Qwen3VLVisionTower(config: vision)
        var weights = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened().map {
            ("model.language_model." + $0.0, $0.1.asType(.bfloat16))
        })
        for (key, value) in tower.parameters().flattened() {
            let name = key.replacingOccurrences(of: "patch_embed.", with: "patch_embed.proj.")
            weights["model.visual." + name] = value
        }
        let original = directory.appending(path: "model.safetensors")
        try MLX.save(arrays: weights, url: original)
        try H3WeightLoader.exportVision(modelDirectory: root)
        try H3WeightLoader.exportQ4(modelDirectory: root, component: "text_encoder")
        try FileManager.default.removeItem(at: original)
        let tokenizer = root.appending(path: "tokenizer")
        try FileManager.default.createDirectory(at: tokenizer, withIntermediateDirectories: true)
        let json = #"{"model":{"type":"BPE","vocab":{"<|vision_start|>":1,"<|vision_end|>":2,"<|image_pad|>":3,"<|video_pad|>":7,"x":4,"1":5,"2":6,"?":0},"unk_token":"?"}}"#
        try Data(json.utf8).write(to: tokenizer.appending(path: "tokenizer.json"))
    }

    @Test(.enabled(if: H3Tests.metalReady)) func temporalRGBConversionPreservesDecodedFrames() {
        Device.withDefaultDevice(.gpu) {
            var config = H3VideoVAEConfig()
            config.decoderNumLayers = 1
            config.decoderNumAttentionHeads = 1
            let vae = H3VideoVAE(config: config)
            let latents = MLXArray.ones([1, 24, 12, 2, 2])
            let mean = MLXArray(H3Constants.pixelMean).reshaped(1, 3, 1, 1, 1)
            let std = MLXArray(H3Constants.pixelStd).reshaped(1, 3, 1, 1, 1)
            func convert(_ chunk: MLXArray) -> MLXArray {
                (clip(chunk.asType(.float32) * std + mean, min: 0.0, max: 1.0) * 255).round().asType(.uint8)
            }
            let original = convert(vae.decode(latents))
            eval(original)
            var processed = 0
            let incremental = vae.decode(latents) { chunk in
                processed += 1
                return convert(chunk)
            }
            #expect(processed > 1)
            #expect(incremental.shape == [1, 3, 39, 32, 32])
            #expect(incremental.asArray(UInt8.self) == original.asArray(UInt8.self))
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func referenceEncoderProcessesFramesInBoundedChunks() throws {
        try Device.withDefaultDevice(.gpu) {
            var config = H3VideoVAEConfig()
            config.blockOutChannels = [32, 32, 32, 32, 32, 32]
            config.layersPerBlock = 1
            let vae = H3VideoVAE(config: config, includeEncoder: true, includeDecoder: false)
            let input = MLXArray.ones([1, 3, 22, 32, 32])
            // Recreate the original whole-tensor padding for an independent comparison.
            let last = input[0..., 0..., 21..<22, 0..., 0...]
            let padded = concatenated([input] + Array(repeating: last, count: 12), axis: 2)
            let expected = try concatenated([
                vae.encodeClip(padded[0..., 0..., 0..<17, 0..., 0...]),
                vae.encodeClip(padded[0..., 0..., 17..<34, 0..., 0...])
            ], axis: 2)[0..., 0..., 0..<7, 0..., 0...]
            var ranges = [Range<Int>]()
            let result = try vae.encodeVideo(frameCount: 22) { range in
                ranges.append(range)
                return input[0..., 0..., range, 0..., 0...]
            }
            #expect(ranges == [0..<17, 17..<22])
            #expect(result.shape == expected.shape)
            #expect(max(abs(result - expected)).item(Float.self) < 0.00001)
        }
    }

    private func makeVAEs(_ root: URL, includeAudioEncoder: Bool = false) throws {
        let videoFolder = root.appending(path: "vae")
        try FileManager.default.createDirectory(at: videoFolder, withIntermediateDirectories: true)
        var video = H3VideoVAEConfig()
        video.decoderNumLayers = 1
        video.decoderNumAttentionHeads = 1
        video.blockOutChannels = [32, 32, 32, 32, 32, 32]
        video.layersPerBlock = 1
        video.latentsMean = Array(repeating: 0, count: 24)
        video.latentsStd = Array(repeating: 1, count: 24)
        try JSONEncoder().encode(video).write(to: videoFolder.appending(path: "config.json"))
        let vae = H3VideoVAE(config: video, includeEncoder: true)
        var weights: [String: MLXArray] = [:]
        for (key, value) in vae.parameters().flattened() {
            weights[key] = value.ndim == 5 ? value.transposed(0, 4, 1, 2, 3) : value
        }
        try MLX.save(arrays: weights, url: videoFolder.appending(path: "test.safetensors"))

        let audioFolder = root.appending(path: "audio_vae")
        try FileManager.default.createDirectory(at: audioFolder, withIntermediateDirectories: true)
        var audio = H3AudioVAEConfig()
        audio.latentDim = 32
        audio.encoderDim = 2
        audio.numAttentionHeads = 1
        audio.decoderDim = 32
        audio.decoderRates = [10, 10, 8]
        audio.decoderKernelSizes = [20, 20, 16]
        audio.resblockKernelSizes = [3]
        audio.resblockDilationSizes = [[1]]
        audio.latentsMean = Array(repeating: 0, count: 32)
        audio.latentsStd = Array(repeating: 1, count: 32)
        try JSONEncoder().encode(audio).write(to: audioFolder.appending(path: "config.json"))
        weights = [:]
        for (path, value) in H3AudioVAE(config: audio, includeEncoder: includeAudioEncoder).parameters().flattened() {
            // Diffusers wraps each transposed convolution in a single-element ModuleList.
            let key = path.hasPrefix("decoder.ups.") ? path.replacingOccurrences(of: #"\.(weight|bias)$"#,
                with: ".0.$1", options: .regularExpression) : path
            if key.hasSuffix(".weight"), value.ndim == 3 {
                weights[key] = key.contains(".ups.") ? value.transposed(2, 0, 1) : value.transposed(0, 2, 1)
            } else {
                weights[key] = value
            }
        }
        try MLX.save(arrays: weights, url: audioFolder.appending(path: "test.safetensors"))
    }

    @Test(.enabled(if: H3Tests.metalReady), arguments: [22, 124])
    func syntheticFL2VAWithKeyframes(requestedFrames: Int) async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let movie = root.appending(path: "synthetic.mp4")
        // The 22-frame run reproduces the reported first-frame-only, 704 × 384 request.
        let width = requestedFrames == 22 ? 704 : 256
        let height = requestedFrames == 22 ? 384 : 256
        try Device.withDefaultDevice(.gpu) {
            try makeTransformer(root)
            try makeConditioner(root)
            #expect(!ModelLocator.isComplete(root, family: .h3))
            try makeVAEs(root)
            #expect(ModelLocator.isComplete(root, family: .h3))
            let first = root.appending(path: "first.png"), last = root.appending(path: "last.png")
            try picture(first, red: true)
            try picture(last, red: false)
            let h3 = try H3VideoModel(folder: root)
            var request = FamilyRequest(prompt: "x", seed: 42, width: width, height: height, steps: 1, guidance: 1,
                                        flattenAlpha: false, frames: requestedFrames, fps: 24, imagePaths: [first.path])
            if requestedFrames == 124 { request.lastImagePath = last.path }
            var writer: VideoOutput?
            var count = 0, steps = 0, samples = 0
            let clip = try h3.generateVideo(request, phase: { _ in }, progress: { step, _ in steps = step },
                                            isCancelled: { false }, audio: { waveform, rate in
                let sound = try #require(waveform)
                #expect(rate == 32_000 && sound.dim(0) == 2)
                samples = sound.dim(1)
                writer = try VideoOutput(url: movie, width: width, height: height, fps: 24, audio: sound, sampleRate: rate)
            }, frames: { batch in
                #expect(samples > 0)
                #expect(batch.shape.dropFirst() == [height, width, 3])
                #expect(batch.dtype == .uint8)
                #expect(batch.dim(0) <= 8)
                try writer?.append(frames: batch)
                count += batch.dim(0)
            })
            #expect(steps == 1 && count == requestedFrames && clip.frames == count && clip.fps == 24)
            #expect(samples == H3Geometry.audioLatentNumFrames(requestedFrames) * 800)
            let finished = try #require(writer)
            try finished.finish()
            // The engine also evaluates the first frame after writing the MP4, when it
            // creates its poster. This catches deferred indexing failures during finalization.
            let poster = movie.deletingPathExtension().appendingPathExtension("png")
            try ImageOutput.writePNG(try #require(finished.firstFrame), to: poster,
                                     source: .compositeWithTrainedAlgorithmicMedia, metadata: [:])
            #expect(FileManager.default.fileExists(atPath: poster.path))
        }
        let asset = AVURLAsset(url: movie)
        let video = try await asset.loadTracks(withMediaType: .video)
        let audio = try await asset.loadTracks(withMediaType: .audio)
        #expect(video.count == 1 && audio.count == 1)
    }

    @Test func referenceLimitsAndFrameExclusion() throws {
        var request = FamilyRequest(prompt: "x", seed: 42, width: 256, height: 256, steps: 1,
                                    guidance: 1, flattenAlpha: false)
        for paths in [[], ["only.wav"], ["a.png", "unknown.bin"], Array(repeating: "a.png", count: 10),
                      Array(repeating: "a.mov", count: 4), ["a.jpg"] + Array(repeating: "a.mp3", count: 4),
                      Array(repeating: "a.png", count: 9) + ["a.mov", "b.mov", "a.wav", "b.wav"]] {
            request.references = paths
            #expect(throws: H3Error.self) { try H3VideoModel.prepare(request, ref2va: true) }
        }
        request.references = ["a.png"]
        #expect(throws: H3Error.self) { try H3VideoModel.prepare(request) }
        request.lastImagePath = "last.png"
        #expect(throws: H3Error.self) { try H3VideoModel.prepare(request, ref2va: true) }
        let size = try H3ReferenceNormalizer.referenceImageSize(width: 320, height: 240)
        #expect(size.width == 2720 && size.height == 2048)
        #expect(throws: H3Error.self) { try H3ReferenceVideoProcessor.sampleConditionFrames(frameCount: 12) }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func engineFinishesH3WithPoster() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try Device.withDefaultDevice(.gpu) {
            try makeTransformer(root)
            try makeConditioner(root)
            try makeVAEs(root)
            let first = root.appending(path: "first.png")
            try picture(first, red: true)
            let movie = root.appending(path: "engine.mp4")
            let poster = movie.deletingPathExtension().appendingPathExtension("png")
            let data = try JSONSerialization.data(withJSONObject: [
                "cmd": "generate", "id": "h3-poster",
                "model": ["family": "minimax-h3-fl2va", "path": root.path, "low_ram": true],
                "params": ["prompt": "x", "seed": 42, "width": 704, "height": 384,
                           "steps": 1, "guidance": 1, "frames": 22, "fps": 24,
                           "image": first.path, "output": movie.path],
            ] as [String: Any])
            let command = try Wire.command(from: String(decoding: data, as: UTF8.self))
            Engine().generate(id: try #require(command.id), spec: try #require(command.model),
                              params: try #require(command.params))
            #expect(FileManager.default.fileExists(atPath: movie.path))
            let source = try #require(CGImageSourceCreateWithURL(poster as CFURL, nil))
            let image = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
            #expect(image.width == 704 && image.height == 384)
            #expect(Provenance.sourceType(of: poster) == .compositeWithTrainedAlgorithmicMedia)
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func ref2vaMixedMediaAndPartition() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        try Device.withDefaultDevice(.gpu) {
            try makeTransformer(root, component: "transformer_ref")
            try makeConditioner(root)
            try makeVAEs(root, includeAudioEncoder: true)
            #expect(ModelLocator.isComplete(root, family: .h3Ref))
            #expect(!ModelLocator.isComplete(root, family: .h3))
            #expect(throws: H3Error.self) { try H3VideoModel(folder: root) }
            let model = try H3VideoModel(folder: root, ref2va: true)
            #expect(model.bits == 4)
            let transformer = try H3WeightLoader.loadTransformer(modelDirectory: root, quantization: .int4,
                                                                  component: "transformer_ref")
            #expect(transformer.projIn.weight.dtype == .float32)
            #expect(transformer.blocks[0].ff.proj.weight.dtype == .uint32)
            let image = H3KeyframeImage(width: 64, height: 64, pixels: Array(repeating: 25, count: 64 * 64 * 3))
            let mono = H3AudioBuffer(channels: 1, frameCount: 1600, samples: Array(repeating: 0.1, count: 1600),
                                     sampleRate: 16_000)
            let sound = try H3ReferenceNormalizer.normalizeAudio(mono, maxDuration: 1)
            #expect(sound.channels == 2 && sound.frameCount == 3200)
            // Small, already prepared canvases keep the GPU test independent of real weights.
            var input = H3GenerationRequest(prompt: "x")
            input.references = [.audio(.init(audio: sound)), .image(.init(image: image)),
                                .video(.init(frames: Array(repeating: image, count: 22), audio: sound))]
            input.height = 64
            input.width = 64
            input.numInferenceSteps = 2
            let pipeline = H3Pipeline(modelDirectory: root)
            let encoded = try pipeline.encodeReferences(input.references, patchSize: (1, 2, 2), isCancelled: { false })
            #expect(encoded.blocks.map(\.kind) == [.audio, .image, .video])
            #expect(encoded.blocks.map(\.audioRows) == [8, 0, 8])
            let layout = try H3Packing.buildRef2VAPackedSequence(textTokenTags: [1], blocks: encoded.blocks,
                numLatentFrames: 2, latentHeight: 4, latentWidth: 4, numAudioLatents: 1, patchSize: (1, 2, 2))
            #expect(layout.packedGatherOrder != nil)
            #expect(layout.numConditionAudioRows == 16)
            #expect(layout.videoIndexValues.prefix(4) == [9, 10, 11, 12])
            let positions = layout.positionIds.asArray(Float.self)
            #expect(positions[13 * 3] == positions[21 * 3])
            var steps = 0
            let output = try pipeline.generate(input, phase: { _ in }, progress: { step, _ in steps = step },
                                               isCancelled: { false })
            #expect(steps == 1 && output.videoFrames.shape == [124, 64, 64, 3])
            #expect(output.audioWaveform.shape == [2, 207 * 800])

            var streamedWaveform: MLXArray?
            var batches = [MLXArray]()
            let streamed = try pipeline.generateStreaming(&input, phase: { _ in }, progress: { _, _ in },
                isCancelled: { false }, audio: { waveform, rate in
                    #expect(rate == 32_000)
                    streamedWaveform = waveform
                }, frames: { batch in
                    #expect(streamedWaveform != nil)
                    #expect(batch.dim(0) <= 8)
                    batches.append(batch)
                })
            #expect(input.references.isEmpty)
            #expect(streamed == 124)
            #expect(concatenated(batches, axis: 0).asArray(UInt8.self) == output.videoFrames.asArray(UInt8.self))
            let streamedSound = try #require(streamedWaveform)
            #expect(max(abs(streamedSound - output.audioWaveform)).item(Float.self) < 0.00001)
        }
    }

    @Test(.enabled(if: H3Tests.metalReady)) func referenceFilesKeepOrderAndRates() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let movie = root.appending(path: "motion.mp4")
        let image = root.appending(path: "subject.png")
        let voice = root.appending(path: "voice.wav")
        try picture(image, red: true)
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1600))
        buffer.frameLength = 1600
        buffer.floatChannelData?[0].initialize(repeating: 0.1, count: 1600)
        do {
            let file = try AVAudioFile(forWriting: voice, settings: format.settings)
            try file.write(from: buffer)
        }
        try Device.withDefaultDevice(.gpu) {
            let writer = try VideoOutput(url: movie, width: 256, height: 256, fps: 30,
                                         audio: .zeros([2, 32_000]), sampleRate: 32_000)
            try writer.append(frames: MLXArray.zeros([30, 256, 256, 3], dtype: .uint8))
            try writer.finish()
        }
        var request = FamilyRequest(prompt: "x", seed: 1, width: 320, height: 256, steps: 1,
                                    guidance: 1, flattenAlpha: false, frames: 124, fps: 24)
        request.references = [voice.path, movie.path, image.path]
        let input = try H3VideoModel.prepare(request, ref2va: true)
        #expect(input.references.map(\.kind) == [.audio, .video, .image])
        #expect(input.width == 320 && input.height == 256)
        #expect(input.references.first?.audioBuffer?.frameCount == 3200)
        guard case .video(let clip) = input.references[1], case .image(let picture) = input.references[2] else {
            Issue.record("Reference order changed")
            return
        }
        #expect(clip.frames.count == 22 && clip.fps == 24)
        #expect(clip.audio?.frameCount == 29_333)
        #expect(clip.audio?.sampleRate == 32_000 && clip.audio?.channels == 2)
        #expect(clip.frames.first?.width == 768)
        #expect(picture.image.width == 4096 && picture.image.height == 2048)
    }
}
