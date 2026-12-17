// H3MediaDecoder.swift - reference media ingestion (AVFoundation, replacing the reference's PyAV)
// Copyright 2026 Vincent Gourbin
//
// Resolve video rotation and sample presentation timestamps onto the 24 fps reference canvas.
// A soundtrack is aligned to the first video frame before its rate is normalized.
//
// Pixel-level parity note: RGB comes out of VideoToolbox's colour conversion, not swscale's, so a
// decoded frame can differ from PyAV's by a few LSBs. That is the same out-of-contract boundary the
// keyframe path already documents; parity probes feed decoded pixels rather than files.

import AVFoundation
import CoreVideo
import Foundation

public enum H3MediaDecoder {
    // MARK: - Display-matrix rotation

    /// The clockwise quarter turns that put a decoded frame upright, from an
    /// `AVAssetTrack.preferredTransform`.
    ///
    /// AVFoundation's preferred transform maps the stored raster into display orientation.
    /// In the raster's top-down coordinates its angle is the clockwise rotation to apply.
    public static func quarterTurns(fromPreferredTransform transform: CGAffineTransform) -> Int {
        let rotation = atan2(Double(transform.b), Double(transform.a)) * 180.0 / Double.pi
        guard rotation.isFinite else { return 0 }
        let turns = Int((rotation / 90.0).rounded(.toNearestOrAwayFromZero))
        return ((turns % 4) + 4) % 4
    }

    // MARK: - Video

    /// Decode on the asset's presentation timeline. Hold each frame until the next frame's
    /// timestamp; soundtrack samples use the first frame as the same time origin.
    /// `fpsOverride` deliberately ignores timestamps for malformed constant-rate media.
    public static func decodeVideo(
        at url: URL, maxDuration: Double? = nil, fpsOverride: Double? = nil
    ) async throws -> H3VideoReference {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw H3Error.invalidInput("No video stream to decode in \(url.lastPathComponent).")
        }
        let (nominalRate, transform, trackRange) = try await track.load(.nominalFrameRate, .preferredTransform, .timeRange)
        if let fpsOverride, !fpsOverride.isFinite || fpsOverride <= 0 {
            throw H3Error.invalidInput("Reference fps must be positive.")
        }
        let turns = quarterTurns(fromPreferredTransform: transform)

        let reader = try AVAssetReader(asset: asset)
        if let maxDuration {
            // One extra second of slack: the last output slot may read a frame just past the cut.
            let start = trackRange.start.isNumeric && trackRange.start.seconds > 0 ? trackRange.start : .zero
            reader.timeRange = CMTimeRange(
                start: start, duration: CMTime(seconds: maxDuration + 1.0, preferredTimescale: 600))
        }
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw H3Error.invalidInput("Cannot read the video stream of \(url.lastPathComponent).")
        }
        reader.add(output)
        guard reader.startReading() else {
            throw H3Error.invalidInput(
                "Cannot start reading \(url.lastPathComponent): \(reader.error?.localizedDescription ?? "unknown").")
        }

        // Only one decoded source frame is retained while its duration is established.
        let target = Double(H3Constants.fps)
        let limit = maxDuration.map { max(0, Int(($0 * target).rounded())) } ?? Int.max
        var frames = [H3KeyframeImage]()
        var previous: H3KeyframeImage?
        var origin: CMTime?
        var lastTime = 0.0
        var lastDuration = 0.0
        var sourceIndex = 0
        while frames.count < limit, let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            let pts = CMSampleBufferGetPresentationTimeStamp(sample)
            guard pts.isNumeric else { throw H3Error.invalidInput("Reference video has an invalid frame timestamp.") }
            if origin == nil { origin = pts }
            let elapsed = fpsOverride.map { Double(sourceIndex) / $0 } ?? CMTimeGetSeconds(pts - origin!)
            guard elapsed.isFinite, elapsed >= 0, sourceIndex == 0 || elapsed >= lastTime else {
                throw H3Error.invalidInput("Reference video timestamps are out of order.")
            }
            if let previous {
                let end = min(limit, max(frames.count, Int((elapsed * target + 0.5).rounded(.down))))
                if end > frames.count { frames.append(contentsOf: repeatElement(previous, count: end - frames.count)) }
            }
            if frames.count >= limit { break }
            let image = try rgbFrame(from: buffer).rotatedClockwise(quarterTurns: turns)
            let size = try H3Geometry.resolveCanvasSize(aspectWidth: Double(image.width), aspectHeight: Double(image.height))
            previous = image.resizedLanczos(toWidth: size.width, toHeight: size.height)
            lastTime = elapsed
            let duration = CMTimeGetSeconds(CMSampleBufferGetDuration(sample))
            lastDuration = duration.isFinite && duration > 0 ? duration : 0
            sourceIndex += 1
        }
        if reader.status == .failed {
            throw H3Error.invalidInput(
                "Decoding \(url.lastPathComponent) failed: \(reader.error?.localizedDescription ?? "unknown").")
        }
        if let previous, frames.count < limit, let origin {
            let trackEnd = CMTimeGetSeconds(trackRange.end - origin)
            let fallback = fpsOverride ?? (nominalRate > 0 ? Double(nominalRate) : target)
            let frameEnd = lastTime + (fpsOverride.map { 1 / $0 } ?? (lastDuration > 0 ? lastDuration : 1 / fallback))
            let endTime = fpsOverride == nil && trackEnd.isFinite ? max(frameEnd, trackEnd) : frameEnd
            let end = min(limit, max(frames.count + 1, Int((endTime * target + 0.5).rounded(.down))))
            frames.append(contentsOf: repeatElement(previous, count: end - frames.count))
        }
        guard !frames.isEmpty, let origin else {
            throw H3Error.invalidInput("No video frames to decode in \(url.lastPathComponent).")
        }

        if reader.status == .reading { reader.cancelReading() }
        let soundtrack = try await decodeAudioIfPresent(asset: asset, maxDuration: maxDuration, timelineStart: origin)
        return H3VideoReference(frames: frames, fps: target, audio: soundtrack)
    }

    /// One BGRA pixel buffer as interleaved RGB. Throws rather than yielding a black frame if
    /// the buffer cannot be mapped: the frame count would still line up, so a silently black
    /// frame would be conditioned on with nothing downstream able to notice.
    private static func rgbFrame(from buffer: CVImageBuffer) throws -> H3KeyframeImage {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else {
            throw H3Error.invalidInput("A decoded video frame could not be mapped into memory.")
        }
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        do {
            let source = base.assumingMemoryBound(to: UInt8.self)
            pixels.withUnsafeMutableBufferPointer { destination in
                for y in 0..<height {
                    let row = source + y * stride
                    var write = y * width * 3
                    for x in 0..<width {
                        let pixel = row + x * 4  // BGRA
                        destination[write] = pixel[2]
                        destination[write + 1] = pixel[1]
                        destination[write + 2] = pixel[0]
                        write += 3
                    }
                }
            }
        }
        return H3KeyframeImage(width: width, height: height, pixels: pixels)
    }

    // MARK: - Audio

    /// Whether a container carries an audio stream, without decoding any of it. The prompt
    /// rewriter needs this: a video reference that carries a soundtrack takes an `"<Audio j>"`
    /// label as well as its `"<Video k>"`, and the labels have to match what the presentation
    /// will emit.
    public static func hasAudioTrack(at url: URL) async throws -> Bool {
        try await !AVURLAsset(url: url).loadTracks(withMediaType: .audio).isEmpty
    }

    /// Decode an audio file (or a video file's soundtrack) at the sample rate and channel layout
    /// its container reports, float32.
    public static func decodeAudio(at url: URL, maxDuration: Double? = nil) async throws -> H3AudioBuffer {
        let asset = AVURLAsset(url: url)
        guard let buffer = try await decodeAudioIfPresent(asset: asset, maxDuration: maxDuration) else {
            throw H3Error.invalidInput("No audio stream to decode in \(url.lastPathComponent).")
        }
        return buffer
    }

    static func decodeAudioIfPresent(asset: AVURLAsset, maxDuration: Double?, timelineStart: CMTime? = nil) async throws -> H3AudioBuffer? {
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else { return nil }
        let descriptions = try await track.load(.formatDescriptions)
        guard let format = descriptions.first,
              let basic = CMAudioFormatDescriptionGetStreamBasicDescription(format)?.pointee
        else {
            throw H3Error.invalidInput("Cannot read the audio format of the reference.")
        }
        let sampleRate = Int(basic.mSampleRate.rounded())
        let channels = Int(basic.mChannelsPerFrame)
        guard sampleRate > 0, channels > 0 else {
            throw H3Error.invalidInput("The reference soundtrack reports no sample rate or channels.")
        }

        let reader = try AVAssetReader(asset: asset)
        if let maxDuration {
            let offset = timelineStart.map { max(0, CMTimeGetSeconds($0)) } ?? 0
            reader.timeRange = CMTimeRange(
                start: .zero, duration: CMTime(seconds: offset + maxDuration + 1.0, preferredTimescale: 600))
        }
        // Native rate and channel layout: the reference's PyAV resampler converts the *format*
        // only, and a mono soundtrack is upmixed later, by the normalization — not here.
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw H3Error.invalidInput("Cannot read the audio stream of the reference.")
        }
        reader.add(output)
        guard reader.startReading() else {
            throw H3Error.invalidInput(
                "Cannot start reading the reference soundtrack: \(reader.error?.localizedDescription ?? "unknown").")
        }

        var interleaved = [Float]()
        while let sample = output.copyNextSampleBuffer() {
            guard let block = CMSampleBufferGetDataBuffer(sample) else { continue }
            let length = CMBlockBufferGetDataLength(block)
            var chunk = [Float](repeating: 0, count: length / MemoryLayout<Float>.size)
            chunk.withUnsafeMutableBytes { destination in
                _ = CMBlockBufferCopyDataBytes(
                    block, atOffset: 0, dataLength: length, destination: destination.baseAddress!)
            }
            if let timelineStart {
                let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                guard pts.isNumeric else { throw H3Error.invalidInput("Reference audio has an invalid timestamp.") }
                let start = Int((CMTimeGetSeconds(pts - timelineStart) * Double(sampleRate)).rounded())
                let chunkFrames = chunk.count / channels
                let skip = min(chunkFrames, max(0, -start))
                let destination = max(0, start)
                let current = interleaved.count / channels
                if destination > current {
                    // A late audio track or a discontinuity is silence on the shared timeline.
                    let gap = destination - current
                    let maxGap = maxDuration.map { Int(($0 + 1) * Double(sampleRate)) } ?? sampleRate * 60
                    guard gap <= maxGap else { throw H3Error.invalidInput("Reference audio has an excessive timestamp gap.") }
                    interleaved.append(contentsOf: repeatElement(0, count: gap * channels))
                }
                let overlap = max(0, current - destination)
                let first = min(chunkFrames, skip + overlap)
                if first < chunkFrames { interleaved.append(contentsOf: chunk[(first * channels)..<(chunkFrames * channels)]) }
            } else {
                interleaved.append(contentsOf: chunk)
            }
        }
        if reader.status == .failed {
            throw H3Error.invalidInput(
                "Decoding the reference soundtrack failed: \(reader.error?.localizedDescription ?? "unknown").")
        }
        guard !interleaved.isEmpty else { return nil }

        let frameCount = interleaved.count / channels
        var planar = [Float](repeating: 0, count: frameCount * channels)
        for channel in 0..<channels {
            for frame in 0..<frameCount {
                planar[channel * frameCount + frame] = interleaved[frame * channels + channel]
            }
        }
        // Beyond stereo, MiniMax-H3 has no convention: keep the first two channels, which is what a
        // stereo reference would have carried.
        if channels > 2 {
            return H3AudioBuffer(
                channels: 2, frameCount: frameCount,
                samples: Array(planar[0..<(2 * frameCount)]), sampleRate: sampleRate)
        }
        return H3AudioBuffer(
            channels: channels, frameCount: frameCount, samples: planar, sampleRate: sampleRate)
    }
}

extension H3MediaDecoder {
    /// AVFoundation loads metadata asynchronously. Wait on Turbo's synchronous
    /// engine worker only, and keep all MLX work on that worker's stream.
    static func references(paths: [String], frames: Int, isCancelled: () -> Bool) throws -> [H3Reference] {
        if let problem = H3MediaKind.problem(paths) { throw H3Error.invalidInput(problem) }
        let done = DispatchSemaphore(value: 0)
        let result = DecodedReferences()
        let task = Task.detached {
            defer { done.signal() }
            do {
                let seconds = Double(frames) / Double(H3Constants.fps)
                var decoded = [H3Reference]()
                for path in paths {
                    try Task.checkCancellation()
                    let url = URL(fileURLWithPath: path)
                    switch H3MediaKind(filename: path) {
                    case .image:
                        decoded.append(.image(.init(image: try H3KeyframeImage.load(from: url))))
                    case .video:
                        decoded.append(.video(try await decodeVideo(at: url, maxDuration: seconds)))
                    case .audio:
                        decoded.append(.audio(.init(audio: try await decodeAudio(at: url, maxDuration: seconds))))
                    case nil:
                        throw H3Error.invalidInput("Unsupported reference \(url.lastPathComponent).")
                    }
                }
                result.value = .success(try H3ReferenceNormalizer.normalize(decoded, numFrames: frames))
            } catch {
                result.value = .failure(error)
            }
        }
        while done.wait(timeout: .now() + 0.1) == .timedOut {
            if isCancelled() { task.cancel() }
        }
        if isCancelled() { throw GenerationError.cancelled }
        return try result.value.get()
    }

    // The task writes exactly once before signaling. The worker reads only after waiting.
    private final class DecodedReferences: @unchecked Sendable {
        var value: Result<[H3Reference], Error> = .failure(GenerationError.cancelled)
    }
}
