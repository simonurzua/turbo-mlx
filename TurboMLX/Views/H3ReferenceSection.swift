import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// One list preserves interleaving. A movie's soundtrack also has an audio label.
struct H3ReferenceSection: View {
    @Environment(AppModel.self) private var app
    @Binding var names: [String]
    @State private var picking = false
    @State private var importing = false
    @State private var failure: String?
    @State private var soundtracks = Set<String>()

    var body: some View {
        Section("References") {
            ForEach(Array(names.enumerated()), id: \.element) { index, name in
                row(name, index: index)
            }
            HStack {
                Button("Add Files…", systemImage: "plus") { picking = true }
                Menu("From History") {
                    ForEach(app.history.items.filter { $0.kind != .model3D }) { item in
                        Button("#\(app.history.number(of: item) ?? 0) · \(item.request.prompt.prefix(40))") {
                            add([app.url(for: item)])
                        }
                    }
                }
                .disabled(app.history.items.isEmpty)
                if importing { ProgressView().controlSize(.small) }
            }
            .disabled(importing || names.count >= H3MediaKind.maxReferences)
            Text("Drop files here or add them in prompt order. Use labels like <Picture 1> in your prompt. Up to 9 images, 3 videos and 3 audio files, 12 total. A video includes its sound and takes much longer.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let message = failure ?? H3MediaKind.problem(names) {
                Text(message).font(.caption).foregroundStyle(.orange)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !urls.isEmpty, !importing, urls.allSatisfy(\.isFileURL) else { return false }
            add(urls)
            return true
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.image, .movie, .audio], allowsMultipleSelection: true) { result in
            switch result {
            case .success(let urls): add(urls)
            case .failure(let error): failure = error.localizedDescription
            }
        }
        .task(id: names) {
            var found = Set<String>()
            for name in names where H3MediaKind(filename: name) == .video {
                let tracks = try? await AVURLAsset(url: HistoryStore.referenceURL(name)).loadTracks(withMediaType: .audio)
                if tracks?.isEmpty == false { found.insert(name) }
            }
            if !Task.isCancelled { soundtracks = found }
        }
    }

    private func label(_ name: String, index: Int) -> String {
        let previous = names.prefix(index)
        let types = previous.compactMap { H3MediaKind(filename: $0) }
        let audio = types.filter { $0 == .audio }.count + previous.filter(soundtracks.contains).count + 1
        switch H3MediaKind(filename: name) {
        case .image: return "<Picture \(types.filter { $0 == .image }.count + 1)>"
        case .audio: return "<Audio \(audio)>"
        case .video:
            let video = "<Video \(types.filter { $0 == .video }.count + 1)>"
            return soundtracks.contains(name) ? "<Audio \(audio)> \(video)" : video
        case nil: return "Unknown file"
        }
    }

    private func row(_ name: String, index: Int) -> some View {
        HStack {
            if H3MediaKind(filename: name) == .image {
                FileImage(url: HistoryStore.referenceURL(name), maxPixelSize: 128)
                    .aspectRatio(contentMode: .fit).frame(width: 42, height: 42)
            } else {
                Image(systemName: H3MediaKind(filename: name) == .video ? "film" : "waveform")
                    .frame(width: 42)
            }
            VStack(alignment: .leading) {
                Text(verbatim: label(name, index: index)).font(.callout.bold())
                Text(verbatim: String(name.dropFirst(37))).font(.caption).foregroundStyle(.secondary)
                    .lineLimit(1).truncationMode(.middle)
            }
            Spacer()
            Button("Move up", systemImage: "chevron.up") { names.swapAt(index, index - 1) }
                .disabled(index == 0)
            Button("Move down", systemImage: "chevron.down") { names.swapAt(index, index + 1) }
                .disabled(index + 1 >= names.count)
            Button("Remove", systemImage: "xmark.circle") {
                names.remove(at: index)
                failure = nil
            }
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.borderless)
        .disabled(importing)
    }

    private func add(_ urls: [URL]) {
        guard !importing else { return }
        failure = H3MediaKind.problem(names + urls.map(\.lastPathComponent), allowAudioOnly: true)
        guard failure == nil else { return }
        importing = true
        let original = names
        let model = app.selectedModelID
        Task {
            defer { importing = false }
            var imported = [String]()
            do {
                for url in urls {
                    imported.append(try await HistoryStore.importH3Reference(from: url))
                }
                guard names == original, model == app.selectedModelID else { return }
                names.append(contentsOf: imported)
            } catch {
                failure = error.localizedDescription
            }
        }
    }
}
