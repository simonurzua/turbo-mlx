import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

/// The list stays in presentation order: the model numbers each kind in that order.
struct H3ReferenceSection: View {
    @Environment(AppModel.self) private var app
    @Binding var names: [String]
    @State private var picking = false
    @State private var pickingKind: H3MediaKind = .image
    @State private var importing = false
    @State private var failure: String?
    @State private var soundtracks = Set<String>()
    @State private var checkingSounds = false

    var body: some View {
        Section("References") {
            HStack(spacing: 12) {
                addButton(.image, title: "Image", icon: "photo", limit: H3MediaKind.maxImages)
                addButton(.video, title: "Video", icon: "film", limit: H3MediaKind.maxVideos)
                addButton(.audio, title: "Audio", icon: "waveform", limit: H3MediaKind.maxAudios)
            }
            .disabled(importing || names.count >= H3MediaKind.maxReferences)

            ForEach(Array(names.enumerated()), id: \.element) { index, name in
                row(name, index: index)
            }
            HStack {
                Menu("From History") {
                    ForEach(app.history.items.filter { $0.kind != .model3D }) { item in
                        Button("#\(app.history.number(of: item) ?? 0) · \(item.request.prompt.prefix(40))") {
                            add([app.url(for: item)])
                        }
                    }
                }
                .disabled(importing || names.count >= H3MediaKind.maxReferences || app.history.items.isEmpty)
                if importing || checkingSounds { ProgressView().controlSize(.small) }
                Spacer()
                Text("\(names.count)/\(H3MediaKind.maxReferences) total")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Drop files here. Drag a label into the prompt, or click it to add it at the beginning. References are numbered in order; moving or removing one can change its label. A video's sound gets its own audio label.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if let message = failure ?? (names.isEmpty ? nil : H3MediaKind.problem(names)) {
                Text(message).font(.caption).foregroundStyle(.orange)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard !urls.isEmpty, !importing, urls.allSatisfy(\.isFileURL) else { return false }
            add(urls)
            return true
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [contentType(pickingKind)], allowsMultipleSelection: true) { result in
            switch result {
            case .success(let urls): add(urls)
            case .failure(let error): failure = error.localizedDescription
            }
        }
        .task(id: names) {
            checkingSounds = true
            var found = Set<String>()
            for name in names where H3MediaKind(filename: name) == .video {
                let tracks = try? await AVURLAsset(url: HistoryStore.referenceURL(name)).loadTracks(withMediaType: .audio)
                if tracks?.isEmpty == false { found.insert(name) }
            }
            if !Task.isCancelled {
                soundtracks = found
                checkingSounds = false
            }
        }
    }

    private func contentType(_ kind: H3MediaKind) -> UTType {
        switch kind {
        case .image: .image
        case .video: .movie
        case .audio: .audio
        }
    }

    private func addButton(_ kind: H3MediaKind, title: String, icon: String, limit: Int) -> some View {
        let count = names.filter { H3MediaKind(filename: $0) == kind }.count
        return Button {
            pickingKind = kind
            picking = true
        } label: {
            Label("\(title) \(count)/\(limit)", systemImage: icon)
        }
        .disabled(count >= limit)
        .help("Add \(title.lowercased()) references (\(count) of \(limit))")
    }

    private func labels(_ name: String, index: Int) -> [String] {
        let previous = names.prefix(index)
        let types = previous.compactMap { H3MediaKind(filename: $0) }
        let audio = types.filter { $0 == .audio }.count + previous.filter(soundtracks.contains).count + 1
        switch H3MediaKind(filename: name) {
        case .image: return ["<Picture \(types.filter { $0 == .image }.count + 1)>"]
        case .audio: return ["<Audio \(audio)>"]
        case .video:
            let video = "<Video \(types.filter { $0 == .video }.count + 1)>"
            return soundtracks.contains(name) ? [video, "<Audio \(audio)>"] : [video]
        case nil: return []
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
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 4) {
                    ForEach(labels(name, index: index), id: \.self) { label in
                        Button(label) { app.addToPrompt(label) }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .onDrag { NSItemProvider(object: label as NSString) }
                            .help("Drag \(label) into the prompt, or click to add it at the beginning")
                            .disabled(checkingSounds || app.promptWriter.isWriting)
                    }
                }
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
