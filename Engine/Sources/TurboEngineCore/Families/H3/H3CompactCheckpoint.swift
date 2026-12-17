// Reader for Sawfwair's prequantized FL2VA release. No weights are requantized.
import Foundation
import MLX
import MLXNN

enum H3CompactCheckpoint {
    static func exists(_ root: URL) -> Bool {
        if FileManager.default.fileExists(atPath: root.appending(path: "adaln_cache.safetensors").path) {
            return true
        }
        // A partially downloaded compact package should report the missing compact file,
        // instead of falling through to the unrelated legacy export layout.
        guard let data = try? Data(contentsOf: root.appending(path: "config.json")),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return config["model_type"] as? String == "minimax_h3" && ["fl2va", "ref2va"].contains(config["partition"] as? String ?? "")
    }

    static func isRef(_ root: URL) -> Bool {
        guard let data = try? Data(contentsOf: root.appending(path: "config.json")),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return config["model_type"] as? String == "minimax_h3" && config["partition"] as? String == "ref2va"
    }

    static func validateFolder(_ root: URL, ref2va: Bool = false) throws {
        var files = ["config.json", "transformer.safetensors", "text_encoder.safetensors",
                     "video_vae.safetensors", "audio_vae.safetensors", "tokenizer.json", "tokenizer_config.json"]
        if !ref2va { files.append("adaln_cache.safetensors") }
        for file in files {
            let url = root.appending(path: file)
            guard FileManager.default.isReadableFile(atPath: url.path) else {
                throw H3Error.modelNotFound("Missing compact H3 file at \(url.path)")
            }
        }
        let data = try Data(contentsOf: root.appending(path: "config.json"))
        guard let config = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              config["model_type"] as? String == "minimax_h3",
              config["partition"] as? String == (ref2va ? "ref2va" : "fl2va") else {
            throw H3Error.invalidConfiguration("Unexpected compact H3 partition")
        }
        // The transformer and cached modulations reside together. The Q8 text encoder
        // is streamed one layer at a time, so its full file size is not a RAM requirement.
        let resident = try (ref2va ? ["transformer.safetensors"] : ["transformer.safetensors", "adaln_cache.safetensors"]).reduce(0) { total, file in
            total + (try root.appending(path: file).resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
        }
        try H3WeightLoader.checkResidentSize(resident, component: "compact transformer and AdaLN cache")
    }

    static func tokenizerFolder(_ root: URL) -> URL {
        exists(root) ? root : root.appending(path: "tokenizer")
    }

    static func tensors(_ root: URL, file: String, format: String) throws -> [String: MLXArray] {
        let (arrays, metadata) = try loadArraysAndMetadata(url: root.appending(path: file + ".safetensors"))
        if isRef(root) {
            let valid: Bool
            switch file {
            case "transformer": valid = metadata["quantization"] == "affine 4-bit g64"
            case "text_encoder": valid = metadata["quantization"] == "language trunk affine 4-bit g64; vision BF16"
            case "video_vae": valid = metadata["minimax_h3_video_vae"] != nil
            case "audio_vae": valid = metadata["minimax_h3_audio_vae"] != nil
            default: valid = false
            }
            guard valid else { throw H3Error.weightLoadingFailed("Unexpected Ref2VA Q4 format for \(file)") }
            return arrays
        }
        guard metadata["format"] == "mere.run.minimax-h3-" + format,
              metadata["source_revision"] == "ec19cc6daf5d8add9417c18e86b6b58cc6c55027" else {
            throw H3Error.weightLoadingFailed("Unexpected compact H3 format for \(file)")
        }
        return arrays
    }

    /// The package's quantized row slabs split directly, including scales and biases.
    static func transformerWeights(_ source: [String: MLXArray]) throws -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (original, tensor) in source {
            if original == "rope.inv_freq" { continue }
            var key = original
            if key.hasPrefix("blocks.") { key = "transformer_" + key }
            key = key.replacingOccurrences(of: "token_refiner.blocks.", with: "token_refiner.refiner_blocks.")
                .replacingOccurrences(of: "video_patch_proj.", with: "proj_in.")
                .replacingOccurrences(of: "audio_patch_proj.", with: "audio_proj_in.")
                .replacingOccurrences(of: "condition_proj.", with: "context_embedder.")
                .replacingOccurrences(of: "time_embedder.proj_in.", with: "time_embedder.linear_1.")
                .replacingOccurrences(of: "time_embedder.proj_out.", with: "time_embedder.linear_2.")
                .replacingOccurrences(of: "final_layer.norm.", with: "norm_out.norm.")
                .replacingOccurrences(of: "final_layer.adaln_proj.linear.", with: "norm_out.linear.")
                .replacingOccurrences(of: "final_layer.video_out.", with: "proj_out.")
                .replacingOccurrences(of: "final_layer.audio_out.", with: "audio_proj_out.")
                .replacingOccurrences(of: ".attn.q_norm.", with: ".attn.norm_q.")
                .replacingOccurrences(of: ".attn.k_norm.", with: ".attn.norm_k.")
                .replacingOccurrences(of: ".attn.out_proj.", with: ".attn.to_out.")
                .replacingOccurrences(of: ".mlp.fc1.", with: ".ff.proj.")
                .replacingOccurrences(of: ".mlp.fc2.", with: ".ff.out.")
            if key.contains(".attn.qkv_proj.") {
                guard tensor.dim(0) % 3 == 0 else {
                    throw H3Error.weightLoadingFailed("Invalid QKV tensor \(original)")
                }
                for (name, part) in zip(["to_q", "to_k", "to_v"], tensor.split(parts: 3, axis: 0)) {
                    result[key.replacingOccurrences(of: "qkv_proj", with: name)] = part
                }
            } else {
                result[key] = tensor
            }
        }
        return result
    }

    /// Only replace linears that have packed tensors in the published file.
    static func configureQuantized(_ model: Module, weights: [String: MLXArray], bits: Int) {
        quantize(model: model) { path, module in
            guard module is Linear, weights[path + ".scales"] != nil else { return nil }
            return (groupSize: 64, bits: bits, mode: .affine)
        }
    }
}

/// The released cache stores three timestep slots (video, audio, keyframe), with three
/// modality rows in each block's slot. Map the pipeline's sorted distinct timesteps to
/// these slots; interpolate when a request uses a different number of steps.
final class H3CompactModulation {
    struct Sample {
        let time: Float
        let step: Int
        let slot: Int
    }

    let blocks: [MLXArray]
    let final: MLXArray
    let samples: [Sample]

    init(root: URL, config: H3TransformerConfig) throws {
        let arrays = try H3CompactCheckpoint.tensors(root, file: "adaln_cache", format: "adaln-cache")
        guard let video = arrays["video_sigmas"], let audio = arrays["audio_sigmas"],
              video.shape == [31], audio.shape == [31],
              let final = arrays["final_modulations"],
              final.shape == [30, 3, 2 * config.hiddenSize] else {
            throw H3Error.weightLoadingFailed("Invalid compact H3 modulation schedule")
        }
        self.final = final
        blocks = try (0..<config.numLayers).map { index in
            guard let block = arrays["blocks.\(index).modulations"],
                  block.shape == [30, 9, 6 * config.hiddenSize] else {
                throw H3Error.weightLoadingFailed("Invalid compact H3 modulation block \(index)")
            }
            return block
        }
        let v = video.asArray(Float.self), a = audio.asArray(Float.self)
        var points = [Sample]()
        for step in 0..<30 {
            let videoTime = 1 - v[step]
            points.append(Sample(time: videoTime, step: step, slot: 0))
            points.append(Sample(time: 1 - a[step], step: step, slot: 1))
            points.append(Sample(time: max(videoTime, H3Constants.keyframeNoiseAug), step: step, slot: 2))
        }
        samples = points.sorted { $0.time < $1.time }
        eval(blocks + [final])
    }

    private func value(at time: Float, slice: (Sample) -> MLXArray) -> MLXArray {
        let upper = samples.firstIndex { $0.time >= time - 0.000001 } ?? samples.count - 1
        let next = samples[upper]
        if upper == 0 || abs(next.time - time) < 0.000001 { return slice(next) }
        let previous = samples[upper - 1]
        let fraction = min(1, max(0, (time - previous.time) / (next.time - previous.time)))
        let low = slice(previous)
        let high = slice(next)
        return (low.asType(.float32) * (1 - fraction) + high.asType(.float32) * fraction).asType(low.dtype)
    }

    func block(_ index: Int, times: [Float]) -> [MLXArray] {
        let table = concatenated(times.map { time in
            value(at: time) { sample in
                blocks[index][sample.step..<(sample.step + 1), (sample.slot * 3)..<(sample.slot * 3 + 3)]
                    .squeezed(axis: 0)
            }
        }, axis: 0)
        return table.split(parts: 6, axis: -1)
    }

    func output(times: [Float]) -> MLXArray {
        stacked(times.map { time in
            value(at: time) { sample in
                final[sample.step..<(sample.step + 1), sample.slot..<(sample.slot + 1)]
                    .squeezed(axes: [0, 1])
            }
        }, axis: 0)
    }
}
