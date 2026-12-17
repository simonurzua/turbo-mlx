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
        #expect(clip.frames.count == 24 && clip.fps == 24)
        #expect(clip.audio?.sampleRate == 32_000 && clip.audio?.channels == 2)
        #expect(clip.frames.first?.width == 768)
        #expect(picture.image.width == 4096 && picture.image.height == 2048)
    }
}
