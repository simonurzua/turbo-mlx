// PrequantizedCheckpoint.swift - Export/load quantized weights (flux-2-swift-mlx pattern)
// Copyright 2026 Vincent Gourbin
//
// On-the-fly quantization still reads the full bf16 checkpoint (62 GB for the transformer)
// before shrinking it. Exporting the quantized parameters once to
// `<modelDir>/mlx-prequantized/<quant>/<component>.safetensors` cuts every later load to the
// quantized size. The loaders pick these files up automatically when the
// requested quantization matches; metadata + strict two-way key checks guard against stale or
// mismatched exports.

import Foundation
import MLX
import MLXNN

enum H3PrequantizedCheckpoint {
    static func url(modelDirectory: URL, component: String, quantization: H3Quantization) -> URL {
        modelDirectory
            .appendingPathComponent("mlx-prequantized")
            .appendingPathComponent(quantization.rawValue)
            .appendingPathComponent("\(component).safetensors")
    }

    /// Save a quantized model's parameters, atomically, with identifying metadata.
    static func export(
        model: Module,
        modelDirectory: URL,
        component: String,
        quantization: H3Quantization
    ) throws {
        let destination = url(
            modelDirectory: modelDirectory, component: component, quantization: quantization)
        var arrays = [String: MLXArray]()
        for (key, value) in model.parameters().flattened() { arrays[key] = value }

        let descriptor = quantization.descriptor
        try save(arrays, metadata: [
            "format": "minimax-h3-swift-mlx-prequantized-v1",
            "component": component,
            "quantization": quantization.rawValue,
            "bits": "\(descriptor.bits)",
            "group_size": "\(descriptor.groupSize)",
        ], to: destination)
    }

    static func save(_ arrays: [String: MLXArray], metadata: [String: String], to destination: URL) throws {
        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)

        let temporary = destination.deletingLastPathComponent()
            .appendingPathComponent(".tmp-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: temporary) }
        try MLX.save(arrays: arrays, metadata: metadata, url: temporary)
        if FileManager.default.fileExists(atPath: destination.path) {
            _ = try FileManager.default.replaceItemAt(destination, withItemAt: temporary)
        } else {
            try FileManager.default.moveItem(at: temporary, to: destination)
        }
    }

    /// Load a prequantized file into a model whose structure has already been quantized with the
    /// SAME filter. Verifies metadata and both directions of the key set.
    static func load(
        into model: Module,
        from fileURL: URL,
        component: String,
        quantization: H3Quantization
    ) throws {
        let (arrays, metadata) = try loadArraysAndMetadata(url: fileURL)
        guard metadata["format"] == "minimax-h3-swift-mlx-prequantized-v1",
              metadata["component"] == component,
              metadata["quantization"] == quantization.rawValue,
              metadata["bits"] == "4", metadata["group_size"] == "64" else {
            throw H3Error.weightLoadingFailed(
                "\(fileURL.lastPathComponent): metadata mismatch (\(metadata))")
        }
        for (name, parameter) in model.parameters().flattened() where parameter.dtype == .uint32 {
            guard arrays[name]?.dtype == .uint32 else {
                throw H3Error.weightLoadingFailed("Expected packed uint32 weights for \(name)")
            }
        }
        try H3WeightLoader.apply(weights: arrays, to: model, component: "\(component) [prequantized]")
    }

}
