import Foundation
import Observation

/// Downloads Hugging Face models into the hub cache, in the app's own process, so a model can be
/// fetched before (or without) any engine.
@Observable
final class DownloadCenter {
    struct Progress: Equatable {
        var bytes: Int64 = 0
        var total: Int64 = 0
        var bytesPerSecond: Double = 0
        let startedAt = Date()

        var fraction: Double? { total > 0 ? min(1, Double(bytes) / Double(total)) : nil }

        var secondsRemaining: Double? {
            guard bytesPerSecond > 1, total > bytes else { return nil }
            return Double(total - bytes) / bytesPerSecond
        }
    }

    private(set) var active: [String: Progress] = [:]
    private(set) var failures: [String: String] = [:]
    /// Called on the main actor when a download ends, successfully or not (not when cancelled).
    var onFinish: ((ModelDescriptor) -> Void)?
    /// The same for a model's Quality files (`startQuality`).
    var onQualityFinish: ((ModelDescriptor) -> Void)?
    /// The same for a helper model (`start(helper:)`).
    var onHelperFinish: ((ModelFamily.Companion) -> Void)?

    private var tasks: [String: Task<Void, Never>] = [:]
    private var samples: [String: (date: Date, bytes: Int64)] = [:]
    /// Companions being fetched. The LTX-2 packs share one: two downloads of a file would write
    /// into the same partial file, so the second waits and then finds it cached.
    private var companionsInFlight: Set<String> = []
    /// Asleep, the Mac would drop the connection of a download that takes the better part of an hour.
    @ObservationIgnored private let awake = KeepAwake(reason: "Downloading a model")

    private struct Part {
        let downloader: HubDownloader
        let patterns: [String]
        /// The companion's repository, for a part other models share.
        let companion: String?
    }

    /// Why a download stopped although Hugging Face answered.
    nonisolated enum Problem: LocalizedError {
        case notEnoughSpace(needed: Int64, free: Int64)
        case incomplete(family: String)
        case exportFailed(String)

        var errorDescription: String? {
            switch self {
            case .notEnoughSpace(let needed, let free):
                "It needs \(Self.bytes(needed)) more, but only \(Self.bytes(free)) are free. Free up some space and try again: what was already downloaded is kept."
            case .incomplete(let family):
                "The files arrived, but they don’t make a complete \(family) model: the repository may not be in mflux format."
            case .exportFailed(let detail):
                "It downloaded, but exporting it to Q4 on this Mac failed: \(detail)"
            }
        }

        private static func bytes(_ value: Int64) -> String {
            ByteCountFormatter.string(fromByteCount: value, countStyle: .file)
        }
    }

    func isDownloading(_ model: ModelDescriptor) -> Bool { active[model.id] != nil }

    /// Forgets why the model's last download failed (its files went to the Trash since).
    func clearFailure(_ model: ModelDescriptor) {
        failures[model.id] = nil
    }

    /// Downloads the model's repository and, for a family that needs one, its companion (LTX-2's
    /// text encoder), as one download: the files already in the cache count as done. A catalog
    /// model comes at the commit it was checked with. Stops before starting when the disk cannot
    /// take what is missing, and fails when what arrived is not a model `locator` recognizes.
    func start(_ model: ModelDescriptor, locator: ModelLocator) {
        guard let repo = model.repo, tasks[model.id] == nil else { return }
        failures[model.id] = nil
        active[model.id] = Progress(total: model.sizeBytes ?? 0)
        let hubCache = locator.hubCache
        var parts = [Part(downloader: HubDownloader(repo: repo, hubCache: hubCache, revision: model.revision ?? "main"),
                          patterns: model.downloadPatterns, companion: nil)]
        if let companion = model.family.companion {
            parts.append(Part(downloader: HubDownloader(repo: companion.repo, hubCache: hubCache, revision: companion.revision),
                              patterns: companion.patterns, companion: companion.repo))
        }
        tasks[model.id] = Task { [weak self] in
            do {
                var listings: [(part: Part, listing: HubDownloader.Listing)] = []
                for part in parts {
                    listings.append((part, try await part.downloader.list(matching: part.patterns)))
                }
                self?.update(model, total: listings.reduce(0) { $0 + $1.listing.totalBytes })
                // H3's Q4 export lands beside the bf16 files it was made from: about 40 GB more
                // (the int4 transformer and text encoder), counted before anything downloads.
                let exportHeadroom: Int64 = model.family.isH3 && !model.isCompactH3 ? Int64(40) << 30 : 0
                try Self.checkSpace(for: listings.reduce(0) { $0 + $1.part.downloader.bytesMissing(from: $1.listing) } + exportHeadroom,
                                    in: hubCache)
                var done: Int64 = 0
                var snapshot: URL?
                for (part, listing) in listings {
                    let base = done
                    if let companion = part.companion {
                        while self?.companionsInFlight.contains(companion) == true { try await Task.sleep(for: .seconds(1)) }
                        self?.companionsInFlight.insert(companion)
                    }
                    defer { if let companion = part.companion { self?.companionsInFlight.remove(companion) } }
                    // Its own weak capture: the Sendable closure may not read the task's `self` var.
                    let folder = try await part.downloader.download(listing) { [weak self] bytes in
                        Task { @MainActor [weak self] in self?.update(model, bytes: base + bytes) }
                    }
                    if snapshot == nil { snapshot = folder }
                    done += listing.totalBytes
                }
                // H3 downloads as bf16 diffusers folders, which the engine does not read: the
                // bundled engine exports their int4 Q4 components in the snapshot first. A
                // snapshot that already holds them (the other H3 entry's download made them)
                // is recognized complete and skips the exporter.
                if model.family.isH3, !model.isCompactH3, locator.installedLocation(of: model) == nil {
                    guard let snapshot else { throw Problem.incomplete(family: model.family.displayName) }
                    try await Self.exportH3(snapshot, ref2va: model.family == .h3Ref)
                }
                // Files renamed upstream, or a repository added by hand that is not an mflux
                // checkpoint, would otherwise end in silence, with the model still not downloaded.
                if locator.installedLocation(of: model) == nil {
                    throw Problem.incomplete(family: model.family.displayName)
                }
            } catch {
                if !Task.isCancelled { self?.failures[model.id] = error.localizedDescription }
            }
            self?.finished(model)
        }
        awake.isOn = true
    }

    /// Runs the bundled engine's H3 Q4 exporter on a downloaded snapshot: the int4
    /// transformer (or transformer_ref) and text encoder the engine reads, written under
    /// `mlx-prequantized/int4/` beside the bf16 files they came from. When the snapshot
    /// already holds the shared text and vision exports (the other H3 entry made them),
    /// only the transformer is exported. Runs detached: it takes as long as it takes, and
    /// cancelling the download does not kill an export already under way.
    private static func exportH3(_ folder: URL, ref2va: Bool) async throws {
        guard let engine = BackendController.engineURL else {
            throw Problem.exportFailed("the bundled engine is missing from this copy of Turbo MLX")
        }
        let int4 = folder.appending(path: "mlx-prequantized/int4")
        let sharedExported = FileManager.default.fileExists(atPath: int4.appending(path: "text_encoder.safetensors").path)
            && FileManager.default.fileExists(atPath: int4.appending(path: "vision.safetensors").path)
        var arguments = ["export-h3-q4", folder.path]
        if ref2va { arguments.append("--ref2va") }
        if sharedExported { arguments.append("--transformer-only") }
        let result = await Task.detached(priority: .userInitiated) { () -> (status: Int32, log: String) in
            let process = Process()
            process.executableURL = engine
            process.arguments = arguments
            let errors = Pipe()
            process.standardError = errors
            process.standardOutput = FileHandle.nullDevice
            do {
                try process.run()
            } catch {
                return (1, error.localizedDescription)
            }
            let log = String(data: errors.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            process.waitUntilExit()
            return (process.terminationStatus, log)
        }.value
        guard result.status == 0 else {
            let lines = result.log.split(separator: "\n", omittingEmptySubsequences: true).suffix(2)
            throw Problem.exportFailed(lines.isEmpty ? "exit code \(result.status)" : lines.joined(separator: " "))
        }
    }

    func cancel(_ model: ModelDescriptor) {
        guard let task = tasks.removeValue(forKey: model.id) else { return }
        task.cancel()
        active[model.id] = nil
        samples[model.id] = nil
        awake.isOn = !tasks.isEmpty
    }

    func cancelAll() {
        for task in tasks.values { task.cancel() }
        tasks.removeAll()
        active.removeAll()
        samples.removeAll()
        awake.isOn = false
    }

    /// Stops before a download that would fill the disk, leaving 2 GB to the system.
    private static func checkSpace(for needed: Int64, in folder: URL) throws {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        guard needed > 0,
              let free = freeSpace(in: folder),
              free < needed + (2 << 30)
        else { return }
        throw Problem.notEnoughSpace(needed: needed, free: free)
    }

    /// Free bytes on the folder's volume, or nil when the volume does not say.
    /// macOS only works out the "important usage" figure on APFS: on ExFAT and other
    /// external formats it reads 0, so the plain figure stands in there.
    private static func freeSpace(in folder: URL) -> Int64? {
        let values = try? folder.resourceValues(forKeys: [
            .volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey,
        ])
        if let important = values?.volumeAvailableCapacityForImportantUsage, important > 0 {
            return important
        }
        return values?.volumeAvailableCapacity.map(Int64.init)
    }

    private func update(_ model: ModelDescriptor, total: Int64) { update(key: model.id, total: total) }
    private func update(_ model: ModelDescriptor, bytes: Int64) { update(key: model.id, bytes: bytes) }
    private func finished(_ model: ModelDescriptor) { finished(model, key: model.id) }

    private func update(key: String, total: Int64) {
        guard var progress = active[key] else { return }
        progress.total = total
        active[key] = progress
    }

    private func update(key: String, bytes: Int64) {
        guard var progress = active[key] else { return }
        let now = Date()
        if let previous = samples[key] {
            let elapsed = now.timeIntervalSince(previous.date)
            if elapsed >= 1 {
                let instant = Double(bytes - previous.bytes) / elapsed
                // Smooth the rate so the remaining time does not jump around.
                progress.bytesPerSecond = progress.bytesPerSecond == 0 ? instant : progress.bytesPerSecond * 0.8 + instant * 0.2
                samples[key] = (now, bytes)
            }
        } else {
            samples[key] = (now, bytes)
        }
        progress.bytes = bytes
        active[key] = progress
    }

    private func finished(_ model: ModelDescriptor, key: String) {
        // A cancelled download was already removed.
        guard tasks[key] != nil else { return }
        tasks[key] = nil
        active[key] = nil
        samples[key] = nil
        awake.isOn = !tasks.isEmpty
        if key == model.id { onFinish?(model) } else { onQualityFinish?(model) }
    }

    // MARK: Quality files

    /// The key the Quality mode's files of a model download under, apart from the model's own.
    static func qualityKey(_ model: ModelDescriptor) -> String { model.id + "#quality" }

    func qualityProgress(_ model: ModelDescriptor) -> Progress? { active[Self.qualityKey(model)] }
    func qualityFailure(_ model: ModelDescriptor) -> String? { failures[Self.qualityKey(model)] }

    /// Downloads the files only the Quality mode needs (`ModelFamily.qualityFiles`) into the
    /// installed model's snapshot, at the model's commit.
    func startQuality(_ model: ModelDescriptor, locator: ModelLocator) {
        let key = Self.qualityKey(model)
        let files = model.family.qualityFiles
        guard let repo = model.repo, tasks[key] == nil, !files.isEmpty else { return }
        failures[key] = nil
        active[key] = Progress(total: model.qualitySizeBytes ?? 0)
        let hubCache = locator.hubCache
        let downloader = HubDownloader(repo: repo, hubCache: hubCache, revision: model.revision ?? "main")
        tasks[key] = Task { [weak self] in
            do {
                let listing = try await downloader.list(matching: files)
                self?.update(key: key, total: listing.totalBytes)
                try Self.checkSpace(for: downloader.bytesMissing(from: listing), in: hubCache)
                _ = try await downloader.download(listing) { [weak self] bytes in
                    Task { @MainActor [weak self] in self?.update(key: key, bytes: bytes) }
                }
            } catch {
                if !Task.isCancelled { self?.failures[key] = error.localizedDescription }
            }
            self?.finished(model, key: key)
        }
        awake.isOn = true
    }

    func cancelQuality(_ model: ModelDescriptor) {
        let key = Self.qualityKey(model)
        guard let task = tasks.removeValue(forKey: key) else { return }
        task.cancel()
        active[key] = nil
        samples[key] = nil
        awake.isOn = !tasks.isEmpty
    }

    // MARK: Helper models

    func progress(of helper: ModelFamily.Companion) -> Progress? { active[helper.repo] }
    func failure(of helper: ModelFamily.Companion) -> String? { failures[helper.repo] }

    /// Downloads a model the app runs beside the catalog's (Describe Image's describer), under its repository's name,
    /// at the commit it was checked with.
    func start(helper: ModelFamily.Companion, bytes: Int64, locator: ModelLocator) {
        let key = helper.repo
        guard tasks[key] == nil else { return }
        failures[key] = nil
        active[key] = Progress(total: bytes)
        let hubCache = locator.hubCache
        let downloader = HubDownloader(repo: helper.repo, hubCache: hubCache, revision: helper.revision)
        tasks[key] = Task { [weak self] in
            do {
                let listing = try await downloader.list(matching: helper.patterns)
                self?.update(key: key, total: listing.totalBytes)
                try Self.checkSpace(for: downloader.bytesMissing(from: listing), in: hubCache)
                _ = try await downloader.download(listing) { [weak self] bytes in
                    Task { @MainActor [weak self] in self?.update(key: key, bytes: bytes) }
                }
            } catch {
                if !Task.isCancelled { self?.failures[key] = error.localizedDescription }
            }
            self?.finished(helper: helper)
        }
        awake.isOn = true
    }

    func cancel(helper: ModelFamily.Companion) {
        guard let task = tasks.removeValue(forKey: helper.repo) else { return }
        task.cancel()
        active[helper.repo] = nil
        samples[helper.repo] = nil
        awake.isOn = !tasks.isEmpty
    }

    private func finished(helper: ModelFamily.Companion) {
        guard tasks[helper.repo] != nil else { return }
        tasks[helper.repo] = nil
        active[helper.repo] = nil
        samples[helper.repo] = nil
        awake.isOn = !tasks.isEmpty
        onHelperFinish?(helper)
    }
}
