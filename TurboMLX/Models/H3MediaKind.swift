import Foundation

/// Ref2VA consumes a single list. Its order determines both the prompt labels
/// and the positions of the reference tokens in the transformer.
public nonisolated enum H3MediaKind: String, Sendable {
    case image, video, audio

    public static let maxImages = 9
    public static let maxVideos = 3
    public static let maxAudios = 3
    public static let maxReferences = 12

    public init?(filename: String) {
        switch (filename as NSString).pathExtension.lowercased() {
        case "png", "jpg", "jpeg", "webp", "heic", "heif", "bmp", "tif", "tiff", "gif": self = .image
        case "mp4", "mov", "m4v", "avi", "mkv", "webm": self = .video
        case "wav", "mp3", "m4a", "aac", "flac", "aiff", "aif", "caf", "ogg", "opus": self = .audio
        default: return nil
        }
    }

    public static func problem(_ paths: [String], allowAudioOnly: Bool = false) -> String? {
        let kinds = paths.compactMap { H3MediaKind(filename: $0) }
        guard kinds.count == paths.count else { return "Choose a supported image, video or audio file." }
        return problem(kinds, allowAudioOnly: allowAudioOnly)
    }

    public static func problem(_ kinds: [Self], allowAudioOnly: Bool = false) -> String? {
        if kinds.count > maxReferences { return "H3 accepts up to 12 references in total." }
        for (kind, limit) in [(Self.image, maxImages), (.video, maxVideos), (.audio, maxAudios)] {
            if kinds.filter({ $0 == kind }).count > limit {
                return "H3 accepts up to \(limit) \(kind.rawValue) references."
            }
        }
        if !allowAudioOnly && !kinds.contains(where: { $0 != .audio }) {
            return "H3 Ref2VA needs at least one image or video. Audio is optional."
        }
        return nil
    }
}
