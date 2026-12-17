// H3Pipeline.swift - FL2VA generation pipeline with strict sequential stage loading
// Copyright 2026 Vincent Gourbin
//
// Load each Q4 component separately, releasing the previous stage before the next one.

import Foundation
import MLX
import MLXNN

public struct H3GenerationRequest: Sendable {
    public var prompt: String
    /// fl2va: keyframe the video starts from. Stretched onto the canvas, which by default
    /// adopts this image's aspect ratio.
    public var image: H3KeyframeImage?
    /// fl2va: keyframe the video ends on. Alone it anchors "last" (and sets the canvas aspect);
    /// combined with `image` it follows that canvas and is cover-cropped onto it.
    public var lastImage: H3KeyframeImage?
    /// Ordered media, normalized to the model rates and canvases by H3MediaDecoder.
    var references: [H3Reference] = []
    /// nil -> canvas resolved from the first keyframe's aspect ratio, else from
    /// `aspectWidth:aspectHeight` (default 16:9, short edge 768). References never bind it.
    public var height: Int?
    public var width: Int?
    public var aspectWidth: Double = 16
    public var aspectHeight: Double = 9
    public var numFrames = 124
    /// Sigma grid points; drives numInferenceSteps - 1 transformer evaluations.
    public var numInferenceSteps = 50
    public var seed: UInt64 = 0
    public var flowShift: Float = 12.0
    public var audioFlowShift: Float = 3.0
    var anchors: [(name: String, image: H3KeyframeImage)] {
        var anchors = [(String, H3KeyframeImage)]()
        if let image { anchors.append(("first", image)) }
        if let lastImage { anchors.append(("last", lastImage)) }
        return anchors
    }

    public init(prompt: String) { self.prompt = prompt }
}

public struct H3GenerationResult {
    /// (frames, height, width, 3) uint8 RGB.
    public let videoFrames: MLXArray
    /// (2, samples) float32 in [-1, 1] at 32 kHz.
    public let audioWaveform: MLXArray
    public let fps: Int
    public let sampleRate: Int
}

public final class H3Pipeline {
    public let modelDirectory: URL
    public init(modelDirectory: URL) {
        self.modelDirectory = modelDirectory
    }

    // MARK: - Stage 1: text encoding

    /// Encode the presentation: the verbatim prompt for t2va; per-keyframe `"<Picture i>: "`
    /// labels + vision blocks first for fl2va (keyframes already prepared onto the canvas).
    /// The vision tower (0.4B, bf16 to match the release — see `loadVisionTower`) runs and is
    /// freed before the Q4 text stack loads.
    func encodePrompt(
        _ prompt: String, keyframes: [H3KeyframeImage] = [], quantization: H3Quantization
    ) throws -> (embeds: MLXArray, tags: [Int32]) {
        let tokenizer = try BPETokenizer(
            folder: H3CompactCheckpoint.tokenizerFolder(modelDirectory)
        )

        var imageEmbeds: MLXArray?
        var deepstack = [MLXArray]()
        var imageGrids = [(h: Int, w: Int)]()
        if !keyframes.isEmpty {
            var tower: Qwen3VLVisionTower? = try H3WeightLoader.loadVisionTower(
                modelDirectory: modelDirectory)
            var embedsPerImage = [MLXArray]()
            var deepstackPerImage = [[MLXArray]]()
            for keyframe in keyframes {
                let (patches, gridH, gridW) = keyframe.visionPatches()
                let (embeds, taps) = tower!(patches, gridH: gridH, gridW: gridW)
                embedsPerImage.append(embeds)
                deepstackPerImage.append(taps)
                imageGrids.append((gridH, gridW))
            }
            imageEmbeds = concatenated(embedsPerImage, axis: 0)
            deepstack = (0..<deepstackPerImage[0].count).map { level in
                concatenated(deepstackPerImage.map { $0[level] }, axis: 0)
            }
            eval([imageEmbeds!] + deepstack)
            tower = nil
            Memory.clearCache()
        }

        let presentation = try H3Presentation(
            prompt: prompt, imageGrids: imageGrids, tokenizer: tokenizer)
        let layout = try presentation.multimodalLayout()

        if H3CompactCheckpoint.exists(modelDirectory) {
            var weights = try H3CompactCheckpoint.tensors(modelDirectory, file: "text_encoder", format: "qwen3-vl-conditioner")
                .filter { $0.key.hasPrefix("model.") }
            let encoder = Qwen3VLTextEncoder(config: Qwen3VLTextConfig(), numLayers: 0)
            let embeds = try encoder.encodeCompact(MLXArray(presentation.tokenIds).expandedDimensions(axis: 0),
                imageEmbeds: imageEmbeds, deepstack: deepstack, layout: layout, weights: &weights)
            return (embeds, presentation.tokenTags)
        }
        let encoder = try H3WeightLoader.loadTextEncoder(
            modelDirectory: modelDirectory, quantization: quantization)

        let embeds = encoder(
            MLXArray(presentation.tokenIds).expandedDimensions(axis: 0),
            imageEmbeds: imageEmbeds,
            deepstack: deepstack,
            layout: layout
        )
        eval(embeds)
        return (embeds, presentation.tokenTags)
    }

    // MARK: - Stage 1b: keyframe VAE encoding (fl2va)

    /// Encode prepared keyframes into packed conditioning rows (before noise augmentation).
    ///
    /// Reference contract (`MiniMaxH3KeyframeVaeEncoderStep.encode_keyframes`): single frames go
    /// through the spatial encoder alone; the posterior is *sampled* under a fresh seed-42
    /// generator per keyframe (independent of the request seed; torch and MLX RNGs differ, so
    /// the draw is MLX-local); the sampled latent is rounded through float16 BEFORE normalization
    /// — ~11 bits of every conditioning latent, part of the released model's conditioning.
    func encodeKeyframes(
        _ keyframes: [H3KeyframeImage], patchSize: (t: Int, h: Int, w: Int)
    ) throws -> MLXArray {
        // Encoder only: this stage never decodes, and the ViT decoder is ~5 GB of dead weight
        // here — the decode stage loads its own copy once the transformer is gone.
        var vae: H3VideoVAE? = try H3WeightLoader.loadVideoVAE(
            modelDirectory: modelDirectory, includeEncoder: true, includeDecoder: false)
        let latentsMean = MLXArray(vae!.config.latentsMean).reshaped(1, -1, 1, 1, 1)
        let latentsStd = MLXArray(vae!.config.latentsStd).reshaped(1, -1, 1, 1, 1)
        let pixelMean = MLXArray(H3Constants.pixelMean).reshaped(1, -1, 1, 1, 1)
        let pixelStd = MLXArray(H3Constants.pixelStd).reshaped(1, -1, 1, 1, 1)

        var rows = [MLXArray]()
        for keyframe in keyframes {
            var pixels = MLXArray(keyframe.pixels, [keyframe.height, keyframe.width, 3])
                .asType(.float32)
                .transposed(2, 0, 1)
                .reshaped(1, 3, 1, keyframe.height, keyframe.width)
            pixels = (pixels / 255.0 - pixelMean) / pixelStd
            let moments = try vae!.encodeClip(pixels)  // (1, 2C, 1, hLat, wLat)
            let channels = moments.dim(1) / 2
            let mean = moments[0..., ..<channels]
            let logvar = clip(moments[0..., channels...], min: -30.0, max: 20.0)
            MLXRandom.seed(H3Constants.keyframeEncodeSeed)
            let sampled = mean + exp(0.5 * logvar) * MLXRandom.normal(mean.shape, type: Float.self)
            let latents = sampled.asType(.float16).asType(.float32)
            rows.append(
                H3Packing.patchifyVideoLatents((latents - latentsMean) / latentsStd, patchSize: patchSize))
        }
        let conditionRows = concatenated(rows, axis: 0)
        eval(conditionRows)
        vae = nil
        Memory.clearCache()
        return conditionRows
    }

    // MARK: - Stage 1c: ref2va conditioning

    /// Encode the `ref2va` presentation: one label per reference, numbered per modality in request
    /// order, then the prompt verbatim. Image references go through the vision tower at their own
    /// 2048-edge resolution; a video reference contributes one timestamped vision block per merged
    /// frame pair; an audio reference contributes a label and nothing else — a waveform never
    /// reaches the conditioner.
    ///
    /// Every vision block is an independent tower call. That is not an approximation: Qwen3-VL
    /// segments its vision attention per temporal group and its rotary table has no temporal axis,
    /// so a `grid_t = N` call and N `grid_t = 1` calls are the same tensor (checked against the
    /// checkpoint by the `video-condition` parity probe, which measured max|Δ| 0).
    func encodeRef2VAPrompt(
        _ prompt: String, references: [H3Reference], quantization: H3Quantization, isCancelled: () -> Bool
    ) throws -> (embeds: MLXArray, tags: [Int32]) {
        let tokenizer = try BPETokenizer(
            folder: H3CompactCheckpoint.tokenizerFolder(modelDirectory))

        // Keep the vision tower resident once, consuming one reference block at a time.
        // Only the outputs needed by Qwen's presentation and deepstack survive each block.
        var presentationReferences = [H3PresentationReference]()
        var imageEmbeds: MLXArray?
        var deepstack = [MLXArray]()
        do {
            var tower: Qwen3VLVisionTower?
            var embedsPerBlock = [MLXArray]()
            var deepstackPerBlock = [[MLXArray]]()
            func encodeBlock(_ patches: MLXArray, _ gridH: Int, _ gridW: Int) throws {
                if isCancelled() { throw GenerationError.cancelled }
                if tower == nil {
                    tower = try H3WeightLoader.loadVisionTower(modelDirectory: modelDirectory)
                }
                let (embeds, taps) = tower!(patches, gridH: gridH, gridW: gridW, materializeBlocks: true)
                eval([embeds] + taps)
                embedsPerBlock.append(embeds)
                deepstackPerBlock.append(taps)
            }

            for reference in references {
                if isCancelled() { throw GenerationError.cancelled }
                switch reference {
                case .image(let entry):
                    let (patches, gridH, gridW) = entry.image.visionPatches()
                    try encodeBlock(patches, gridH, gridW)
                    presentationReferences.append(.image(gridH: gridH, gridW: gridW))
                case .video(let entry):
                    let prepared = try H3ReferenceVideoProcessor.visitBlocks(frames: entry.frames, consume: encodeBlock)
                    presentationReferences.append(
                        entry.audio == nil
                            ? .video(gridH: prepared.gridH, gridW: prepared.gridW, blockTimestamps: prepared.blockTimestamps)
                            : .videoWithAudio(gridH: prepared.gridH, gridW: prepared.gridW, blockTimestamps: prepared.blockTimestamps))
                case .audio:
                    presentationReferences.append(.audio)
                }
            }
            tower = nil
            if !embedsPerBlock.isEmpty {
                imageEmbeds = concatenated(embedsPerBlock, axis: 0)
                deepstack = (0..<deepstackPerBlock[0].count).map { level in
                    concatenated(deepstackPerBlock.map { $0[level] }, axis: 0)
                }
                eval([imageEmbeds!] + deepstack)
            }
        }
        Memory.clearCache()

        let presentation = try H3Presentation.ref2va(
            prompt: prompt, references: presentationReferences, tokenizer: tokenizer)
        let layout = try presentation.multimodalLayout()

        if H3CompactCheckpoint.isRef(modelDirectory) {
            var weights = try H3CompactCheckpoint.tensors(modelDirectory, file: "text_encoder", format: "qwen3-vl-conditioner")
                .filter { $0.key.hasPrefix("model.") }
            let encoder = Qwen3VLTextEncoder(config: Qwen3VLTextConfig(), numLayers: 0)
            let embeds = try encoder.encodeCompact(MLXArray(presentation.tokenIds).expandedDimensions(axis: 0),
                imageEmbeds: imageEmbeds, deepstack: deepstack, layout: layout, weights: &weights, bits: 4)
            return (embeds, presentation.tokenTags)
        }
        let encoder = try H3WeightLoader.loadTextEncoder(
            modelDirectory: modelDirectory, quantization: quantization)

        let embeds = encoder(
            MLXArray(presentation.tokenIds).expandedDimensions(axis: 0),
            imageEmbeds: imageEmbeds,
            deepstack: deepstack,
            layout: layout)
        eval(embeds)
        return (embeds, presentation.tokenTags)
    }

    /// What the reference encoders produced, in packed order.
    struct H3EncodedReferences {
        /// One `(1, 24, F, H, W)` normalized conditioning latent per image and video reference.
        var conditionLatents: [MLXArray]
        /// One `(latents * 2, 32)` channel-major row block per audio-bearing reference.
        var audioRows: [MLXArray]
        /// The block geometry the packed layout is built from.
        var blocks: [H3ReferenceBlockGeometry]
    }

    /// Encode the references: images and videos through the video VAE, soundtracks and audio
    /// references through the audio VAE.
    ///
    /// The visual recipe is the keyframe one (`encode_vae_condition`): ImageNet-normalized pixels,
    /// a posterior *sampled* under a fresh seed-42 generator per reference, the sample rounded
    /// through float16 BEFORE normalization. Soundtracks take the posterior **mean** and are never
    /// sampled — no seed is involved in conditioning on audio.
    func encodeReferences(
        _ references: [H3Reference], patchSize: (t: Int, h: Int, w: Int), isCancelled: () -> Bool
    ) throws -> H3EncodedReferences {

        var conditionLatents = [MLXArray]()
        var audioRows = [MLXArray]()
        var blocks = [H3ReferenceBlockGeometry]()

        // Visual side first, then the audio VAE: never two model stacks resident.
        if references.contains(where: { $0.kind != .audio }) {
            var vae: H3VideoVAE? = try H3WeightLoader.loadVideoVAE(
                modelDirectory: modelDirectory, includeEncoder: true, includeDecoder: false)
            let latentsMean = MLXArray(vae!.config.latentsMean).reshaped(1, -1, 1, 1, 1)
            let latentsStd = MLXArray(vae!.config.latentsStd).reshaped(1, -1, 1, 1, 1)
            let pixelMean = MLXArray(H3Constants.pixelMean).reshaped(1, -1, 1, 1, 1)
            let pixelStd = MLXArray(H3Constants.pixelStd).reshaped(1, -1, 1, 1, 1)

            for reference in references {
                if isCancelled() { throw GenerationError.cancelled }
                let frames: [H3KeyframeImage]
                switch reference {
                case .audio: continue
                case .image(let entry): frames = [entry.image]
                case .video(let entry):
                    guard entry.frames.count >= H3Constants.framesPerChunk + H3Constants.latentsPerChunk,
                          entry.frames.count % H3Constants.framesPerChunk == H3Constants.latentsPerChunk else {
                        throw H3Error.invalidInput("Reference video must be normalized to 17n + 5 frames before encoding.")
                    }
                    frames = entry.frames
                }
                let (height, width) = (frames[0].height, frames[0].width)
                let moments = try vae!.encodeVideo(frameCount: frames.count) { range in
                    if isCancelled() { throw GenerationError.cancelled }
                    let pixels = MLXArray(frames[range].flatMap(\.pixels), [range.count, height, width, 3])
                        .asType(.float32)
                        .transposed(3, 0, 1, 2)
                        .expandedDimensions(axis: 0)  // (1, 3, T, H, W)
                    return (pixels / 255.0 - pixelMean) / pixelStd
                }
                let channels = moments.dim(1) / 2
                let mean = moments[0..., ..<channels]
                let logvar = clip(moments[0..., channels...], min: -30.0, max: 20.0)
                MLXRandom.seed(H3Constants.keyframeEncodeSeed)
                let sampled = mean + exp(0.5 * logvar) * MLXRandom.normal(mean.shape, type: Float.self)
                let latents = sampled.asType(.float16).asType(.float32)
                let normalized = (latents - latentsMean) / latentsStd
                eval(normalized)
                conditionLatents.append(normalized)
            }
            vae = nil
            Memory.clearCache()
        }

        if references.contains(where: \.hasAudio) {
            let vae = try H3WeightLoader.loadAudioVAE(
                modelDirectory: modelDirectory, includeEncoder: true, includeDecoder: false)
            let mean = MLXArray(vae.config.latentsMean).reshaped(1, 1, -1)
            let std = MLXArray(vae.config.latentsStd).reshaped(1, 1, -1)
            for reference in references {
                if isCancelled() { throw GenerationError.cancelled }
                guard let buffer = reference.audioBuffer else { continue }
                // Stereo as two batch items of the mono VAE; the posterior MODE, never a sample.
                let waveform = MLXArray(buffer.samples, [buffer.channels, buffer.frameCount])
                let (posteriorMean, _) = try vae.encode(waveform)
                let latents = posteriorMean.transposed(0, 2, 1)  // (2, T, 32)
                let normalized = ((latents - mean) / std).reshaped(-1, vae.config.latentChannels)
                eval(normalized)
                audioRows.append(normalized)
            }
            Memory.clearCache()
        }

        // Walk the references once more to assemble the geometry, consuming the two lists in the
        // order they were filled — they skip the references they do not apply to.
        var nextVisual = 0
        var nextAudio = 0
        for reference in references {
            var block = H3ReferenceBlockGeometry(kind: reference.kind)
            if reference.kind != .audio {
                let latents = conditionLatents[nextVisual]
                nextVisual += 1
                block.latentFrames = latents.dim(2)
                block.latentHeight = latents.dim(3)
                block.latentWidth = latents.dim(4)
                // Caught here rather than 50 layers deep: a latent grid the patch does not divide
                // surfaces in the reference as an `index_copy` shape error inside the transformer,
                // which says nothing about which reference caused it.
                guard block.latentHeight % patchSize.h == 0, block.latentWidth % patchSize.w == 0
                else {
                    throw H3Error.invalidInput(
                        "Reference \(blocks.count + 1) encodes to "
                            + "\(block.latentHeight)x\(block.latentWidth) latents, which the "
                            + "\(patchSize.h)x\(patchSize.w) patch does not divide.")
                }
            }
            if reference.hasAudio {
                block.audioRows = audioRows[nextAudio].dim(0)
                nextAudio += 1
            }
            blocks.append(block)
        }
        return H3EncodedReferences(
            conditionLatents: conditionLatents, audioRows: audioRows, blocks: blocks)
    }

    // MARK: - Generation
    func generate(
        _ request: H3GenerationRequest, phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void, isCancelled: () -> Bool
    ) throws -> H3GenerationResult {
        var waveform: MLXArray?
        var sampleRate = H3Constants.audioSampleRate
        var chunks = [MLXArray]()
        var ownedRequest = request
        _ = try generateStreaming(&ownedRequest, phase: phase, progress: progress, isCancelled: isCancelled,
                                  audio: { samples, rate in waveform = samples; sampleRate = rate },
                                  frames: { chunks.append($0) })
        let video = concatenated(chunks, axis: 0)
        eval(video)
        return H3GenerationResult(videoFrames: video, audioWaveform: waveform!,
                                  fps: H3Constants.fps, sampleRate: sampleRate)
    }

    /// Consumes the request's media after encoding it, freeing decoded source frames
    /// before the transformer loads. The collecting helper above preserves its caller's request.
    func generateStreaming(
        _ request: inout H3GenerationRequest, phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void, isCancelled: () -> Bool,
        audio: (MLXArray, Int) throws -> Void, frames: (MLXArray) throws -> Void
    ) throws -> Int {
        let previousCacheLimit = Memory.cacheLimit
        if H3CompactCheckpoint.exists(modelDirectory) { Memory.cacheLimit = min(previousCacheLimit, 1 << 30) }
        defer { Memory.cacheLimit = previousCacheLimit }
        // 1. Geometry. The first keyframe (if any) is the geometry anchor: it sets the canvas
        // aspect and is stretched onto it; a second keyframe follows and is cover-cropped.
        var keyframes = request.anchors.map(\.image)
        let keyframeAnchors = request.anchors.map(\.name)

        let (height, width): (Int, Int)
        if let h = request.height, let w = request.width {
            guard h % 32 == 0, w % 32 == 0 else {
                throw H3Error.invalidInput("height/width must be multiples of 32, got \(h)x\(w).")
            }
            (height, width) = (h, w)
        } else if let anchor = keyframes.first {
            (height, width) = try H3Geometry.resolveCanvasSize(
                aspectWidth: Double(anchor.width), aspectHeight: Double(anchor.height))
        } else {
            (height, width) = try H3Geometry.resolveCanvasSize(
                aspectWidth: request.aspectWidth, aspectHeight: request.aspectHeight)
        }
        keyframes = keyframes.enumerated().map { index, keyframe in
            keyframe.prepared(canvasWidth: width, canvasHeight: height, stretch: index == 0)
        }
        request.image = nil
        request.lastImage = nil
        let numFrames = try H3Geometry.alignNumFrames(request.numFrames)
        let duration = Double(numFrames) / Double(H3Constants.fps)
        if !(H3Constants.minDuration...H3Constants.maxDuration).contains(duration) {
            throw H3Error.invalidInput(
                "Duration \(duration)s outside 22/24-15 s (frames snapped to \(numFrames)).")
        }
        let latentFrames = try H3Geometry.videoLatentNumFrames(numFrames)
        let spatialRatio = 16
        let (latentHeight, latentWidth) = (height / spatialRatio, width / spatialRatio)
        let audioLatents = H3Geometry.audioLatentNumFrames(numFrames)
        let patch = (t: 1, h: 2, w: 2)
        H3Debug.log(
            "canvas \(width)x\(height), \(numFrames) frames -> latents \(latentFrames)x\(latentHeight)x\(latentWidth), "
                + "\(audioLatents) audio latents/channel")

        if isCancelled() { throw GenerationError.cancelled }
        let isRef2VA = !request.references.isEmpty
        if isRef2VA && !keyframes.isEmpty {
            throw H3Error.invalidInput("Ref2VA and first/last frames cannot be combined.")
        }
        let (promptEmbeds, textTags) = isRef2VA
            ? try encodeRef2VAPrompt(
                request.prompt, references: request.references, quantization: .int4, isCancelled: isCancelled)
            : try encodePrompt(
                request.prompt, keyframes: keyframes,
                quantization: .int4)
        Memory.clearCache()

        if isCancelled() { throw GenerationError.cancelled }
        // 2b. Conditioning latents (before noise augmentation).
        var conditionRows: MLXArray?
        var encodedReferences: H3EncodedReferences?
        let layout: H3PackedSequence
        if isRef2VA {
            let encoded = try encodeReferences(request.references, patchSize: patch, isCancelled: isCancelled)
            request.references.removeAll()
            encodedReferences = encoded
            layout = try H3Packing.buildRef2VAPackedSequence(
                textTokenTags: textTags,
                blocks: encoded.blocks,
                numLatentFrames: latentFrames,
                latentHeight: latentHeight,
                latentWidth: latentWidth,
                numAudioLatents: audioLatents,
                patchSize: patch)
        } else {
            conditionRows = keyframes.isEmpty ? nil : try encodeKeyframes(keyframes, patchSize: patch)
            // 3. Packed layout and schedules.
            layout = try H3Packing.buildPackedSequence(
                textTokenTags: textTags,
                numLatentFrames: latentFrames,
                latentHeight: latentHeight,
                latentWidth: latentWidth,
                numAudioLatents: audioLatents,
                patchSize: patch,
                keyframeAnchors: keyframeAnchors
            )
        }
        keyframes.removeAll()
        Memory.clearCache()
        H3Debug.log("packed sequence: \(layout.sequenceLength) rows "
            + "(\(layout.numConditionVideoRows) condition video, "
            + "\(layout.numConditionAudioRows) condition audio)")

        let videoScheduler = H3Scheduler(shift: request.flowShift)
        let audioScheduler = H3Scheduler(shift: request.audioFlowShift)
        try videoScheduler.setTimesteps(numInferenceSteps: request.numInferenceSteps)
        try audioScheduler.setTimesteps(numInferenceSteps: request.numInferenceSteps)
        let stepCount = min(videoScheduler.timesteps.count, audioScheduler.timesteps.count)

        // 4. Noise, off the request seed. Draw order is part of the reproducibility contract
        // (torch and MLX RNGs differ, so seeds are MLX-local): condition noise per keyframe
        // FIRST, then the video latent tensor, then the audio rows. Condition rows are mixed to
        // the constant conditioning level (`scale_noise`: t·x0 + (1−t)·noise at t = 0.999) once,
        // and never touched again — they anchor the whole denoising loop.
        MLXRandom.seed(request.seed)
        let aug = H3Constants.keyframeNoiseAug
        if let encoded = encodedReferences {
            // One draw per VISUAL condition, in packed order, each at its own shape — `ref2va`
            // references are encoded at their own resolutions and never share one. Soundtracks are
            // never noised: a reference waveform conditions clean, at t = 1.0.
            var packed = [MLXArray]()
            for condition in encoded.conditionLatents {
                let noise = MLXRandom.normal(condition.shape, type: Float.self)
                let noised = aug * condition + (1 - aug) * noise
                packed.append(H3Packing.patchifyVideoLatents(noised, patchSize: patch))
            }
            if !packed.isEmpty {
                conditionRows = concatenated(packed, axis: 0)
                eval(conditionRows!)
                guard conditionRows!.dim(0) == layout.numConditionVideoRows else {
                    throw H3Error.generationFailed(
                        "The layout reserved \(layout.numConditionVideoRows) conditioning rows but the "
                            + "encoded references pack into \(conditionRows!.dim(0)).")
                }
            }
        } else if let rows = conditionRows {
            var noiseRows = [MLXArray]()
            for _ in keyframeAnchors {
                let noise = MLXRandom.normal([1, 24, 1, latentHeight, latentWidth], type: Float.self)
                noiseRows.append(H3Packing.patchifyVideoLatents(noise, patchSize: patch))
            }
            let noise = concatenated(noiseRows, axis: 0)
            conditionRows = aug * rows + (1 - aug) * noise
            eval(conditionRows!)
        }
        let videoNoise = MLXRandom.normal([1, 24, latentFrames, latentHeight, latentWidth], type: Float.self)
        var videoRows = H3Packing.patchifyVideoLatents(videoNoise, patchSize: patch)
        var audioRows = MLXRandom.normal([audioLatents * H3Constants.audioChannels, 32], type: Float.self)
        // ref2va: the reference soundtracks sit in front of the generated audio rows and ride
        // through every step unchanged, exactly as the visual conditioning does on the video side.
        // Kept apart from `audioRows`, which stays the generated rows the scheduler steps.
        var audioConditionRows: MLXArray?
        if let referenceAudioBlocks = encodedReferences?.audioRows, !referenceAudioBlocks.isEmpty {
            let rows = referenceAudioBlocks.count == 1
                ? referenceAudioBlocks[0] : concatenated(referenceAudioBlocks, axis: 0)
            guard rows.dim(0) == layout.numConditionAudioRows else {
                throw H3Error.generationFailed(
                    "The layout reserved \(layout.numConditionAudioRows) reference audio rows but the "
                        + "encoded soundtracks pack into \(rows.dim(0)).")
            }
            audioConditionRows = rows
            eval(rows)
        }
        encodedReferences = nil
        eval(videoRows, audioRows)

        if isCancelled() { throw GenerationError.cancelled }
        var transformer: H3Transformer? = try H3WeightLoader.loadTransformer(
            modelDirectory: modelDirectory, quantization: .int4,
            component: isRef2VA ? "transformer_ref" : "transformer")
        Memory.clearCache()

        phase(.denoising)
        for step in 0..<stepCount {
            if isCancelled() { throw GenerationError.cancelled }
            let videoT = videoScheduler.timesteps[step]
            let audioT = audioScheduler.timesteps[step]
            let (timesteps, timestepIndices) = H3Packing.buildRowTimesteps(
                layout: layout,
                videoTimestep: videoT,
                audioTimestep: audioT,
                conditionVideoTimestep: max(videoT, H3Constants.keyframeNoiseAug),
                conditionAudioTimestep: 1.0
            )
            let packedVideoRows = conditionRows.map { concatenated([$0, videoRows], axis: 0) }
                ?? videoRows
            let packedAudioRows = audioConditionRows.map { concatenated([$0, audioRows], axis: 0) }
                ?? audioRows
            let (videoVelocity, audioVelocity) = transformer!(
                videoRows: packedVideoRows,
                audioRows: packedAudioRows,
                textEmbeds: promptEmbeds,
                timesteps: timesteps,
                timestepIndices: timestepIndices,
                layout: layout
            )
            // Only the generated rows step; the conditioning rows are never updated.
            let generatedVelocity = conditionRows == nil
                ? videoVelocity : videoVelocity[layout.numConditionVideoRows...]
            let generatedAudioVelocity = audioConditionRows == nil
                ? audioVelocity : audioVelocity[layout.numConditionAudioRows...]
            videoRows = try videoScheduler.step(
                modelOutput: generatedVelocity, timestep: videoT, sample: videoRows)
            audioRows = try audioScheduler.step(
                modelOutput: generatedAudioVelocity, timestep: audioT, sample: audioRows)
            eval(videoRows, audioRows)
            guard all(isFinite(videoRows)).item(Bool.self), all(isFinite(audioRows)).item(Bool.self) else {
                throw H3Error.generationFailed("H3 produced invalid latents at step \(step + 1).")
            }
            progress(step + 1, stepCount)
            if (step + 1) % 5 == 0 { Memory.clearCache() }
        }
        // Free the transformer before anything else loads.
        transformer = nil
        conditionRows = nil
        audioConditionRows = nil
        Memory.clearCache()

        if isCancelled() { throw GenerationError.cancelled }
        phase(.decoding)
        // Decode sound first so the MP4 writer can begin before visual decoding.
        // The audio and video VAEs are independent and use no random sampling here.
        do {
            let audioVAE = try H3WeightLoader.loadAudioVAE(modelDirectory: modelDirectory)
            var audioLatentTensor = H3Packing.unpackAudioTokens(audioRows, numAudioLatents: audioLatents)
                .asType(.float32)
            let aMean = MLXArray(audioVAE.config.latentsMean).reshaped(1, -1, 1)
            let aStd = MLXArray(audioVAE.config.latentsStd).reshaped(1, -1, 1)
            audioLatentTensor = audioLatentTensor * aStd + aMean
            let waveform = try audioVAE.decode(audioLatentTensor)
            eval(waveform)
            guard all(isFinite(waveform)).item(Bool.self) else {
                throw H3Error.generationFailed("H3 audio decoder produced invalid samples.")
            }
            try audio(waveform, audioVAE.config.samplingRate)
        }
        Memory.clearCache()
        if isCancelled() { throw GenerationError.cancelled }

        // Stream finalized RGB blocks straight to the writer instead of retaining the clip.
        let videoVAE = try H3WeightLoader.loadVideoVAE(modelDirectory: modelDirectory)
        var latents = H3Packing.unpatchifyVideoTokens(
            videoRows, numLatentFrames: latentFrames, latentHeight: latentHeight,
            latentWidth: latentWidth, channels: 24, patchSize: patch
        ).asType(.float32)
        let vMean = MLXArray(videoVAE.config.latentsMean).reshaped(1, -1, 1, 1, 1)
        let vStd = MLXArray(videoVAE.config.latentsStd).reshaped(1, -1, 1, 1, 1)
        latents = latents * vStd + vMean
        let pMean = MLXArray(H3Constants.pixelMean).reshaped(1, -1, 1, 1, 1)
        let pStd = MLXArray(H3Constants.pixelStd).reshaped(1, -1, 1, 1, 1)
        var delivered = 0
        try videoVAE.decodeChunks(latents) { chunk in
            if isCancelled() { throw GenerationError.cancelled }
            guard all(isFinite(chunk)).item(Bool.self) else {
                throw H3Error.generationFailed("H3 video decoder produced invalid pixels.")
            }
            let rgb = clip(chunk.asType(.float32) * pStd + pMean, min: 0.0, max: 1.0)
            let batch = (rgb * 255.0).round().asType(.uint8).squeezed(axis: 0).transposed(1, 2, 3, 0)
            eval(batch)
            let count = min(batch.dim(0), numFrames - delivered)
            for start in stride(from: 0, to: count, by: 8) {
                if isCancelled() { throw GenerationError.cancelled }
                try frames(batch[start..<min(start + 8, count)])
            }
            delivered += count
        }
        guard delivered == numFrames else {
            throw H3Error.generationFailed("H3 decoded \(delivered) frames instead of \(numFrames).")
        }
        return delivered
    }
}
