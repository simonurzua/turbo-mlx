// WeightLoader.swift - Sharded safetensors loading with key remapping and diagnostics
// Copyright 2026 Vincent Gourbin
//
// Loads diffusers-layout checkpoints from a local model directory. Arrays from
// `loadArrays` are lazy/memory-mapped; we
// materialize them with an explicit eval after the update so the denoising loop never faults
// pages back in from the external SSD.

import Foundation
import MLX
import MLXNN

public enum H3WeightLoader {
    // MARK: - Generic sharded loading

    /// Load every `*.safetensors` in a directory, remap keys, and return the merged dictionary.
    /// Keys for which `remap` returns nil are dropped (dead weight, e.g. truncated layers).
    static func loadShardedWeights(
        directory: URL,
        remap: (String) -> String?
    ) throws -> [String: MLXArray] {
        let shards = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shards.isEmpty else {
            throw H3Error.modelNotFound("No .safetensors shards in \(directory.path)")
        }

        var merged = [String: MLXArray]()
        for shard in shards {
            let arrays = try loadArrays(url: shard)
            for (key, value) in arrays {
                guard let mappedKey = remap(key) else { continue }
                guard merged.updateValue(value, forKey: mappedKey) == nil else {
                    throw H3Error.weightLoadingFailed("Duplicate tensor: \(mappedKey)")
                }
            }
        }
        return merged
    }

    /// Apply weights to a module and report both directions of key mismatch.
    /// - Parameter allowMissing: model parameter key prefixes that may legitimately stay
    ///   at their initialized values (must be empty for H3 components — every key must load).
    static func apply(
        weights: [String: MLXArray],
        to model: Module,
        component: String,
        allowMissing: [String] = []
    ) throws {
        let modelKeys = Set(model.parameters().flattened().map(\.0))
        let weightKeys = Set(weights.keys)

        let missing = modelKeys.subtracting(weightKeys)
            .filter { key in !allowMissing.contains { key.hasPrefix($0) } }
        let unused = weightKeys.subtracting(modelKeys)
        guard missing.isEmpty else {
            throw H3Error.weightLoadingFailed(
                "\(component): \(missing.count) parameters have no checkpoint tensor, e.g. "
                    + missing.sorted().prefix(5).joined(separator: ", ")
            )
        }
        guard unused.isEmpty else {
            throw H3Error.weightLoadingFailed(
                "\(component): \(unused.count) checkpoint tensors matched no parameter, e.g. "
                    + unused.sorted().prefix(5).joined(separator: ", ")
            )
        }

        for (name, parameter) in model.parameters().flattened() {
            guard let tensor = weights[name], tensor.shape == parameter.shape else {
                throw H3Error.weightLoadingFailed("\(component): incompatible shape for \(name)")
            }
        }
        model.update(parameters: ModuleParameters.unflattened(weights))
        eval(model.parameters())
        H3Debug.log("\(component): loaded \(weights.count) tensors")
    }

    /// The inference path accepts only the Swift port's int4 exports. Missing files
    /// must never trigger an implicit load of the original full-precision checkpoint.
    static func loadTransformer(modelDirectory: URL, quantization: H3Quantization, component: String = "transformer") throws -> H3Transformer {
        if H3CompactCheckpoint.exists(modelDirectory) {
            let ref = H3CompactCheckpoint.isRef(modelDirectory)
            guard (component == "transformer_ref") == ref else { throw H3Error.invalidConfiguration("Wrong H3 partition") }
            let config = H3TransformerConfig()
            let raw = try H3CompactCheckpoint.tensors(modelDirectory, file: "transformer", format: "inference-transformer")
            let frequencies = raw["rope.inv_freq"]
            if ref {
                guard let frequencies, frequencies.shape == [config.ropeFreqDim],
                      frequencies.dtype == .float32 else {
                    throw H3Error.weightLoadingFailed("Missing or invalid Ref2VA rotary frequencies")
                }
            }
            let model = H3Transformer(config: config, compact: !ref, packedGateFirst: ref,
                                      rotaryInverseFrequencies: ref ? frequencies : nil)
            let weights = try H3CompactCheckpoint.transformerWeights(raw)
            H3CompactCheckpoint.configureQuantized(model, weights: weights, bits: 4)
            try apply(weights: weights, to: model, component: "compact transformer")
            if !ref { model.compactModulation = try H3CompactModulation(root: modelDirectory, config: config) }
            return model
        }
        let config = try H3TransformerConfig.load(from: modelDirectory.appending(path: component + "/config.json"))
        let model = H3Transformer(config: config)
        try loadQ4(model, root: modelDirectory, component: component, quantization: quantization)
        return model
    }

    static func loadTextEncoder(modelDirectory: URL, quantization: H3Quantization) throws -> Qwen3VLTextEncoder {
        let config = try Qwen3VLTextConfig.load(from: modelDirectory.appending(path: "text_encoder/config.json"))
        let model = Qwen3VLTextEncoder(config: config, numLayers: H3Constants.textEncoderLayer)
        try loadQ4(model, root: modelDirectory, component: "text_encoder", quantization: quantization)
        return model
    }

    static func loadQ4(_ model: Module, root: URL, component: String, quantization: H3Quantization) throws {
        let exclusions = component == "text_encoder" ? [] : H3QuantizationFilter.transformerExclusions
        H3QuantizationFilter.apply(quantization, to: model, exclusions: exclusions)
        let file = H3PrequantizedCheckpoint.url(modelDirectory: root, component: component, quantization: quantization)
        try H3PrequantizedCheckpoint.load(into: model, from: file, component: component, quantization: quantization)
    }

    /// Export one component at a time. Evaluate each quantized matrix separately,
    /// releasing its dense source before reading the next one.
    public static func exportQ4(modelDirectory: URL, component: String) throws {
        let directory = modelDirectory.appending(path: component)
        let config = directory.appending(path: "config.json")
        let model: Module
        let remap: (String) -> String?
        switch component {
        case "transformer", "transformer_ref":
            model = H3Transformer(config: try H3TransformerConfig.load(from: config))
            remap = { key in
                key.replacingOccurrences(of: ".to_out.0.", with: ".to_out.")
                    .replacingOccurrences(of: ".ff.net.0.proj.", with: ".ff.proj.")
                    .replacingOccurrences(of: ".ff.net.2.", with: ".ff.out.")
            }
        case "text_encoder":
            model = Qwen3VLTextEncoder(config: try Qwen3VLTextConfig.load(from: config),
                                      numLayers: H3Constants.textEncoderLayer)
            remap = { key in
                let prefix = "model.language_model."
                guard key.hasPrefix(prefix) else { return nil }
                let stripped = String(key.dropFirst(prefix.count))
                if stripped == "norm.weight" { return nil }
                if stripped.hasPrefix("layers.") {
                    guard let part = stripped.split(separator: ".").dropFirst().first, let index = Int(part),
                          index < H3Constants.textEncoderLayer else { return nil }
                }
                return stripped
            }
        default:
            throw H3Error.invalidInput("Expected transformer, transformer_ref or text_encoder.")
        }
        var source = try loadShardedWeights(directory: directory, remap: remap)
        try exportQ4(model: model, source: &source, root: modelDirectory, component: component)
    }

    // This is a lower bound. The exporter keeps a complete packed component until
    // MLX.save finishes, and inference evaluates a whole component before using it.
    static func checkResidentSize(_ bytes: Int, component: String) throws {
        guard UInt64(bytes) < ProcessInfo.processInfo.physicalMemory else {
            let size = ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .memory)
            throw H3Error.invalidConfiguration("H3 \(component) alone needs \(size). Use a Mac with more memory.")
        }
    }

    static func exportQ4(model: Module, source: inout [String: MLXArray], root: URL, component: String) throws {
        let exclusions = component == "text_encoder" ? [] : H3QuantizationFilter.transformerExclusions
        H3QuantizationFilter.apply(.int4, to: model, exclusions: exclusions)
        let expected = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        let descriptor = H3Quantization.int4.descriptor
        let bytes = source.reduce(0) { sum, entry in
            let (key, value) = entry
            if key.hasSuffix(".weight"), expected[String(key.dropLast(6)) + "scales"] != nil {
                return sum + value.size / 2 + 2 * (value.size / descriptor.groupSize) * value.itemSize
            }
            return sum + value.nbytes
        }
        try checkResidentSize(bytes, component: component)
        var packed = [String: MLXArray]()
        for key in source.keys.sorted() {
            guard let value = source.removeValue(forKey: key) else { continue }
            let prefix = String(key.dropLast("weight".count))
            if key.hasSuffix(".weight"), let shape = expected[prefix + "scales"] {
                guard value.ndim == 2, value.dtype.isFloatingPoint,
                      [value.dim(0), value.dim(1)] == [shape[0], shape[1] * descriptor.groupSize] else {
                    throw H3Error.weightLoadingFailed("Invalid dense matrix for \(key)")
                }
                let q = MLX.quantized(value, groupSize: descriptor.groupSize, bits: descriptor.bits, mode: descriptor.mode)
                guard let biases = q.biases else { throw H3Error.invalidConfiguration("Missing affine biases.") }
                eval(q.wq, q.scales, biases)
                packed[key] = q.wq
                packed[prefix + "scales"] = q.scales
                packed[prefix + "biases"] = biases
            } else {
                packed[key] = value
            }
        }
        try apply(weights: packed, to: model, component: component)
        try H3PrequantizedCheckpoint.export(model: model, modelDirectory: root, component: component, quantization: .int4)
    }
}

extension H3WeightLoader {
    /// Keep only the bf16 vision tower alongside the two Q4 components. A portable
    /// FL2VA folder then needs no original language-model shards at inference time.
    public static func exportVision(modelDirectory: URL) throws {
        let tower = try loadVisionTower(modelDirectory: modelDirectory, preferExport: false)
        let file = H3PrequantizedCheckpoint.url(modelDirectory: modelDirectory, component: "vision", quantization: .int4)
        try H3PrequantizedCheckpoint.save(Dictionary(uniqueKeysWithValues: tower.parameters().flattened()),
                                          metadata: ["component": "vision", "precision": "bf16"], to: file)
    }

    /// Load the Qwen3-VL vision tower (fl2va keyframes) from `<modelDir>/text_encoder`.
    /// The full-patch conv3d patch embedding is reshaped into its equivalent Linear.
    /// - Parameter dtype: **bf16 by default, to match the released pipeline**, which loads the
    ///   whole conditioner in bf16. Running the tower in fp32 is more accurate *in isolation*
    ///   (27 pre-LN blocks compound bf16 rounding into ~5 % outliers on the merged embeds) but
    ///   it feeds the text stack a different trajectory: measured end to end, the fp32 tower
    ///   drives one image token into a massive activation at decoder layer 43 (18 176 where the
    ///   reference carries 161) and the conditioning ends at cosine 0.67 from the reference,
    ///   while the bf16 tower tracks it at cosine 0.9997. Fidelity to the release wins over
    ///   component-wise accuracy: the diffusion transformer was trained on bf16 conditioning.
    ///   Pass `.float32` to reproduce the isolated-accuracy measurement (`parity vision-tower`,
    ///   whose reference dump is fp32).
    public static func loadVisionTower(
        modelDirectory: URL, dtype: DType = .bfloat16, preferExport: Bool = true
    ) throws -> Qwen3VLVisionTower {
        if H3CompactCheckpoint.exists(modelDirectory) {
            let model = Qwen3VLVisionTower(config: Qwen3VLVisionConfig())
            let raw = try H3CompactCheckpoint.tensors(modelDirectory, file: "text_encoder", format: "qwen3-vl-conditioner")
            var weights = Dictionary(uniqueKeysWithValues: raw.compactMap { key, value in
                key.hasPrefix("visual.") ? (String(key.dropFirst(7)).replacingOccurrences(of: "patch_embed.proj.", with: "patch_embed."), value) : nil
            })
            if let patch = weights["patch_embed.weight"] {
                weights["patch_embed.weight"] = patch.reshaped(patch.dim(0), -1)
            }
            H3CompactCheckpoint.configureQuantized(model, weights: weights, bits: 8)
            try apply(weights: weights, to: model, component: "compact vision tower")
            return model
        }
        let directory = modelDirectory.appendingPathComponent("text_encoder")
        let config = try Qwen3VLVisionConfig.load(from: directory.appendingPathComponent("config.json"))
        let model = Qwen3VLVisionTower(config: config)

        let file = H3PrequantizedCheckpoint.url(modelDirectory: modelDirectory, component: "vision", quantization: .int4)
        if preferExport, FileManager.default.fileExists(atPath: file.path) {
            let weights = try MLX.loadArrays(url: file).mapValues { $0.asType(dtype) }
            try apply(weights: weights, to: model, component: "vision_tower")
            return model
        }
        let prefix = "model.visual."
        var weights = try loadShardedWeights(directory: directory) { key in
            guard key.hasPrefix(prefix) else { return nil }
            return String(key.dropFirst(prefix.count))
                .replacingOccurrences(of: "patch_embed.proj.", with: "patch_embed.")
        }
        if let pe = weights["patch_embed.weight"] {
            weights["patch_embed.weight"] = pe.reshaped(pe.dim(0), -1)
        }
        for (key, value) in weights { weights[key] = value.asType(dtype) }
        try apply(weights: weights, to: model, component: "vision_tower")
        return model
    }
}
