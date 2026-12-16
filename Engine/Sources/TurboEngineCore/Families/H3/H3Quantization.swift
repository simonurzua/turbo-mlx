// QuantizationConfig.swift - Quantization presets (flux-2-swift-mlx pattern)
// Copyright 2026 Vincent Gourbin
//
// A single `descriptor` switch wires every property of a preset so a new case cannot be
// half-implemented. Module exclusions follow MiniMax's own int8 deployment recipe (diffusers
// docs): the mixed-precision fp32 modules, the token refiner and the output norm stay at full
// precision; AdaLN projections ARE quantized.

import Foundation
import MLX
import MLXNN

enum H3Quantization: String {
    case int4

    var descriptor: (bits: Int, groupSize: Int, mode: QuantizationMode) {
        (4, 64, .affine)
    }
}

enum H3QuantizationFilter {
    /// Transformer modules kept at full precision (MiniMax's published int8 recipe).
    static let transformerExclusions = [
        "proj_in", "audio_proj_in", "context_embedder", "time_embedder",
        "token_refiner", "norm_out", "proj_out", "audio_proj_out",
    ]

    /// Quantize every Linear except the excluded prefixes. Embeddings stay full precision
    /// (the text encoder recipe excludes embed_tokens; the transformer has none).
    static func apply(_ quantization: H3Quantization, to model: Module, exclusions: [String]) {
        let descriptor = quantization.descriptor
        quantize(model: model) { path, module in
            guard module is Linear else { return nil }
            guard !exclusions.contains(where: { path == $0 || path.hasPrefix($0 + ".") }) else {
                return nil
            }
            return (groupSize: descriptor.groupSize, bits: descriptor.bits, mode: descriptor.mode)
        }
    }
}
