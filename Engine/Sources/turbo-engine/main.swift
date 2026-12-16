import Foundation
import MLX
import TurboEngineCore

// turbo-engine: the native engine of Turbo MLX.
//
//   turbo-engine serve             the worker the app talks to (JSON lines on stdin/stdout)
//   turbo-engine verify <fixture>  checks a family's port against mflux's reference outputs; the
//                                  fixture names the family (see Engine/Fixtures/make_*_fixture.py)
//   turbo-engine verify --all [folder]
//                                  every fixture in a folder (build/fixtures by default)
//   turbo-engine compare <a> <b>   how far two images or clips are apart (PSNR, largest difference)
//   turbo-engine verify-tokenizers [corpus.json]
//                                  checks the tokenizers against transformers' ids for a corpus of
//                                  prompts (Engine/Fixtures/tokenizers.json by default)
//   turbo-engine bench [options]   times the catalog's models found in the Hugging Face cache on
//                                  fixed requests, with the peak memory of each (see Bench.swift)
//   turbo-engine bench-idol <fixture> [--steps N]
//                                  times the Idol denoiser over a whole guided run on a recording's
//                                  picture tokens (see BenchIdol.swift)

setvbuf(stdout, nil, _IOLBF, 0)
signal(SIGPIPE, SIG_IGN)
// MLX (0.32) runs a clip's short 3D convolutions as 2D ones over all the frames of a tile, with
// Winograd buffers for as many frames as three quarters of the GPU's working set hold: a
// 5-second LTX clip peaked at 30 GB with Save memory, against 16 before. One frame per Winograd
// step brings it back to 18 GB and decodes faster still (14 s against 27 with MLX 0.31, 17
// without the limit). A still image is one frame: nothing changes for it. MLX reads the
// variable at each convolution; one set in the environment wins.
setenv("MLX_CONV_WINOGRAD_TILE_BATCH", "1", 0)

let arguments = CommandLine.arguments.dropFirst()
switch arguments.first ?? "serve" {
case "serve":
    Server().run()
case "export-h3-q4":
    let flags = Set(arguments.dropFirst(2))
    guard let path = arguments.dropFirst().first, !path.hasPrefix("--"),
          flags.isSubset(of: ["--ref2va", "--transformer-only"]), arguments.count == flags.count + 2 else {
        Emitter.shared.log("usage: turbo-engine export-h3-q4 <H3 Diffusers folder> [--ref2va] [--transformer-only]")
        exit(2)
    }
    do {
        Memory.cacheLimit = 512 << 20
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        let component = flags.contains("--ref2va") ? "transformer_ref" : "transformer"
        guard FileManager.default.isReadableFile(atPath: folder.appending(path: "\(component)/config.json").path) else {
            throw H3Error.modelNotFound("Missing \(component)/config.json in \(folder.path)")
        }
        if !flags.contains("--transformer-only") {
            Emitter.shared.log("Exporting H3 vision tower (bf16)")
            try H3WeightLoader.exportVision(modelDirectory: folder)
            Memory.clearCache()
            Emitter.shared.log("Exporting H3 text_encoder to mlx-prequantized/int4")
            try H3WeightLoader.exportQ4(modelDirectory: folder, component: "text_encoder")
            Memory.clearCache()
        }
        Emitter.shared.log("Exporting H3 \(component) to mlx-prequantized/int4")
        try H3WeightLoader.exportQ4(modelDirectory: folder, component: component)
    } catch {
        Emitter.shared.log(error.localizedDescription)
        exit(1)
    }
case "verify":
    guard let path = arguments.dropFirst().first else {
        Emitter.shared.log("usage: turbo-engine verify <fixture-folder> | verify --all [folder]")
        exit(2)
    }
    if path == "--all" {
        let folder = arguments.dropFirst(2).first ?? "build/fixtures"
        exit(Verify.runAll(folder: URL(fileURLWithPath: folder)) ? 0 : 1)
    }
    exit(Verify.run(fixture: URL(fileURLWithPath: path)) ? 0 : 1)
case "compare":
    let files = Array(arguments.dropFirst())
    guard files.count == 2 else {
        Emitter.shared.log("usage: turbo-engine compare <image-or-clip> <image-or-clip>")
        exit(2)
    }
    exit(Compare.run(URL(fileURLWithPath: files[0]), URL(fileURLWithPath: files[1])) ? 0 : 1)
case "verify-tokenizers":
    let corpus = arguments.dropFirst().first ?? "Engine/Fixtures/tokenizers.json"
    exit(VerifyTokenizers.run(corpus: URL(fileURLWithPath: corpus)) ? 0 : 1)
case "bench":
    exit(Bench.run(arguments: Array(arguments.dropFirst())) ? 0 : 1)
case "bench-idol":
    exit(BenchIdol.run(arguments: Array(arguments.dropFirst())) ? 0 : 1)
default:
    Emitter.shared.log("usage: turbo-engine [serve | verify <fixture-folder> | verify --all [folder] | verify-tokenizers [corpus.json] | compare <a> <b> | bench [options] | bench-idol <fixture> [--steps N]]")
    exit(2)
}
