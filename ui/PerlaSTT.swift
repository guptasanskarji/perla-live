import AVFAudio
import Foundation
import Speech

private func emitJSON(_ object: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: object, options: []),
          var line = String(data: data, encoding: .utf8)
    else {
        return
    }
    line.append("\n")
    if let out = line.data(using: .utf8) {
        FileHandle.standardOutput.write(out)
    }
}

private func normalizeText(_ raw: String) -> String {
    raw.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
}

@available(macOS 26.0, *)
private func resolveInstalledLocale(preferred: String) async -> (Locale?, [String]) {
    let installed = await SpeechTranscriber.installedLocales
    let installedIds = installed.map(\.identifier).sorted()
    guard !installed.isEmpty else {
        return (nil, installedIds)
    }

    let wantedNorm = preferred.replacingOccurrences(of: "-", with: "_").lowercased()
    if let exact = installed.first(where: {
        $0.identifier.replacingOccurrences(of: "-", with: "_").lowercased() == wantedNorm
    }) {
        return (exact, installedIds)
    }

    if let equiv = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: preferred)) {
        let equivNorm = equiv.identifier.replacingOccurrences(of: "-", with: "_").lowercased()
        if let matched = installed.first(where: {
            $0.identifier.replacingOccurrences(of: "-", with: "_").lowercased() == equivNorm
        }) {
            return (matched, installedIds)
        }
    }

    for fallback in ["en_in", "en_us", "en_gb"] {
        if let hit = installed.first(where: {
            $0.identifier.replacingOccurrences(of: "-", with: "_").lowercased() == fallback
        }) {
            return (hit, installedIds)
        }
    }

    if let anyEnglish = installed.first(where: { $0.identifier.lowercased().hasPrefix("en") }) {
        return (anyEnglish, installedIds)
    }

    return (installed.first, installedIds)
}

private func normalizeWords(_ raw: String) -> [String] {
    raw.lowercased()
        .split { !$0.isLetter && !$0.isNumber && $0 != "'" }
        .map(String.init)
}

@available(macOS 26.0, *)
private final class TranscriptAccumulator: @unchecked Sendable {
    private var committed: [String] = []
    private var lastEmitted: String = ""
    private var lastWords: [String] = []
    private var partialTransitions: Int = 0
    private(set) var partialRevisions: Int = 0
    private var finalConfidences: [Double] = []
    private var latestPartialConfidences: [Double] = []

    func ingest(attributed: AttributedString, isFinal: Bool) -> String? {
        var runConfidences: [Double] = []
        for run in attributed.runs {
            if let conf = run[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self],
               conf.isFinite, conf >= 0.0
            {
                runConfidences.append(conf)
            }
        }
        if isFinal {
            if !runConfidences.isEmpty {
                finalConfidences.append(contentsOf: runConfidences)
            }
        } else if !runConfidences.isEmpty {
            latestPartialConfidences = runConfidences
        }

        let cleaned = normalizeText(String(attributed.characters))
        let combined: String
        if isFinal {
            if !cleaned.isEmpty {
                committed.append(cleaned)
            }
            combined = committed.joined(separator: " ")
        } else {
            if cleaned.isEmpty {
                combined = committed.joined(separator: " ")
            } else if committed.isEmpty {
                combined = cleaned
            } else {
                combined = committed.joined(separator: " ") + " " + cleaned
            }
        }
        guard !combined.isEmpty, combined != lastEmitted else {
            return nil
        }

        let newWords = normalizeWords(combined)
        if !lastWords.isEmpty {
            partialTransitions += 1
            // If prior prefix words changed/shrank instead of cleanly extending, count a revision
            let compareLen = min(lastWords.count, newWords.count)
            var revised = newWords.count < lastWords.count
            if !revised && compareLen > 0 {
                // Allow the final in-progress word to grow (e.g. "run" -> "running") without penalizing
                let stablePrefix = max(0, lastWords.count - 1)
                for idx in 0..<stablePrefix {
                    if lastWords[idx] != newWords[idx] {
                        revised = true
                        break
                    }
                }
                if !revised {
                    let prevLast = lastWords[lastWords.count - 1]
                    let currAtPrev = newWords[lastWords.count - 1]
                    if currAtPrev != prevLast && !currAtPrev.hasPrefix(prevLast) {
                        revised = true
                    }
                }
            }
            if revised {
                partialRevisions += 1
            }
        }

        lastEmitted = combined
        lastWords = newWords
        return combined
    }

    var finalText: String {
        let joined = committed.joined(separator: " ")
        return joined.isEmpty ? lastEmitted : joined
    }

    var volatileChurn: Double {
        guard partialTransitions > 0 else { return 0.0 }
        return Double(partialRevisions) / Double(partialTransitions)
    }

    var averageConfidence: Double? {
        let vals = finalConfidences.isEmpty ? latestPartialConfidences : finalConfidences
        guard !vals.isEmpty else { return nil }
        let avg = vals.reduce(0.0, +) / Double(vals.count)
        return avg.isFinite ? avg : nil
    }
}

@available(macOS 26.0, *)
private func runCheck(preferredLocale: String) async -> Int32 {
    let available = SpeechTranscriber.isAvailable
    let (locale, installedIds) = await resolveInstalledLocale(preferred: preferredLocale)
    let ok = available && (locale != nil)
    emitJSON([
        "available": ok,
        "locale": locale?.identifier ?? "",
        "installed_locales": installedIds,
    ])
    return ok ? 0 : 1
}

@available(macOS 26.0, *)
private func runTestWav(wavPath: String, preferredLocale: String) async -> Int32 {
    guard SpeechTranscriber.isAvailable else {
        emitJSON(["type": "error", "error": "SpeechTranscriber unavailable on this Mac"])
        return 1
    }
    let (resolvedLocale, _) = await resolveInstalledLocale(preferred: preferredLocale)
    guard let locale = resolvedLocale else {
        emitJSON(["type": "error", "error": "No installed SpeechTranscriber locales"])
        return 1
    }

    let transcriber = SpeechTranscriber(
        locale: locale,
        transcriptionOptions: [],
        reportingOptions: [.volatileResults, .fastResults],
        attributeOptions: [.transcriptionConfidence]
    )
    let accumulator = TranscriptAccumulator()

    do {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let audioFile = try AVAudioFile(forReading: URL(fileURLWithPath: wavPath))
        let analyzer = SpeechAnalyzer(
            modules: [transcriber],
            options: .init(priority: .userInitiated, modelRetention: .processLifetime)
        )
        try await analyzer.prepareToAnalyze(in: audioFile.processingFormat)
        let prepMs = Int(round(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0))
        emitJSON([
            "type": "ready",
            "locale": locale.identifier,
            "prepare_ms": prepMs,
        ])

        let resultsTask = Task {
            for try await result in transcriber.results {
                if let partial = accumulator.ingest(attributed: result.text, isFinal: result.isFinal) {
                    emitJSON(["type": "partial", "text": partial])
                }
            }
        }

        let lastTime = try await analyzer.analyzeSequence(from: audioFile)
        if let lastTime {
            try await analyzer.finalizeAndFinish(through: lastTime)
        } else {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
        }
        try await resultsTask.value

        let totalMs = Int(round(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0))
        var finalObj: [String: Any] = [
            "type": "final",
            "text": accumulator.finalText,
            "elapsed_ms": totalMs,
            "partial_revisions": accumulator.partialRevisions,
            "volatile_churn": round(accumulator.volatileChurn * 1000.0) / 1000.0,
        ]
        if let conf = accumulator.averageConfidence {
            finalObj["confidence"] = round(conf * 10000.0) / 10000.0
        }
        emitJSON(finalObj)
        return 0
    } catch {
        emitJSON(["type": "error", "error": String(describing: error)])
        return 1
    }
}

@available(macOS 26.0, *)
private func runStdinStream(preferredLocale: String) async -> Int32 {
    guard SpeechTranscriber.isAvailable else {
        emitJSON(["type": "error", "error": "SpeechTranscriber unavailable on this Mac"])
        return 1
    }
    let (resolvedLocale, _) = await resolveInstalledLocale(preferred: preferredLocale)
    guard let locale = resolvedLocale else {
        emitJSON(["type": "error", "error": "No installed SpeechTranscriber locales"])
        return 1
    }

    guard let pcmFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16,
        sampleRate: 16000,
        channels: 1,
        interleaved: true
    ) else {
        emitJSON(["type": "error", "error": "Failed to create 16kHz Int16 PCM AVAudioFormat"])
        return 1
    }

    let transcriber = SpeechTranscriber(
        locale: locale,
        transcriptionOptions: [],
        reportingOptions: [.volatileResults, .fastResults],
        attributeOptions: [.transcriptionConfidence]
    )
    let accumulator = TranscriptAccumulator()

    do {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let analyzer = SpeechAnalyzer(
            modules: [transcriber],
            options: .init(priority: .userInitiated, modelRetention: .processLifetime)
        )
        try await analyzer.prepareToAnalyze(in: pcmFormat)
        let prepMs = Int(round(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0))
        emitJSON([
            "type": "ready",
            "locale": locale.identifier,
            "prepare_ms": prepMs,
        ])

        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        try await analyzer.start(inputSequence: stream)

        let resultsTask = Task {
            for try await result in transcriber.results {
                if let partial = accumulator.ingest(attributed: result.text, isFinal: result.isFinal) {
                    emitJSON(["type": "partial", "text": partial])
                }
            }
        }

        // Read raw 16kHz mono int16 PCM from stdin on a dedicated blocking reader thread.
        let totalFrames: Int = await withCheckedContinuation { done in
            DispatchQueue.global(qos: .userInteractive).async {
                let chunkBytes = 2560 // 1280 Int16 samples = 80ms @ 16kHz
                var readBuf = [UInt8](repeating: 0, count: chunkBytes)
                var leftoverByte: UInt8? = nil
                var framesRead = 0

                while true {
                    let n = Darwin.read(STDIN_FILENO, &readBuf, chunkBytes)
                    if n < 0 {
                        if errno == EINTR {
                            continue
                        }
                        break
                    }
                    if n == 0 {
                        break
                    }

                    var payload: [UInt8]
                    if let prev = leftoverByte {
                        payload = [prev]
                        payload.append(contentsOf: readBuf[0..<n])
                        leftoverByte = nil
                    } else {
                        payload = Array(readBuf[0..<n])
                    }

                    if payload.count % 2 == 1 {
                        leftoverByte = payload.removeLast()
                    }
                    let sampleCount = payload.count / 2
                    guard sampleCount > 0 else { continue }

                    if let pcmBuf = AVAudioPCMBuffer(
                        pcmFormat: pcmFormat,
                        frameCapacity: AVAudioFrameCount(sampleCount)
                    ) {
                        pcmBuf.frameLength = AVAudioFrameCount(sampleCount)
                        if let dst = pcmBuf.int16ChannelData?[0] {
                            payload.withUnsafeBytes { rawPtr in
                                if let base = rawPtr.baseAddress {
                                    memcpy(dst, base, sampleCount * MemoryLayout<Int16>.size)
                                }
                            }
                            continuation.yield(AnalyzerInput(buffer: pcmBuf))
                            framesRead += sampleCount
                        }
                    }
                }
                continuation.finish()
                done.resume(returning: framesRead)
            }
        }

        let tFin = DispatchTime.now().uptimeNanoseconds
        if totalFrames == 0 {
            await analyzer.cancelAndFinishNow()
            resultsTask.cancel()
            emitJSON([
                "type": "final",
                "text": "",
                "finalize_ms": 0,
                "partial_revisions": 0,
                "volatile_churn": 0.0,
            ])
            return 0
        }

        try await analyzer.finalizeAndFinishThroughEndOfInput()
        try await resultsTask.value
        let finMs = Int(round(Double(DispatchTime.now().uptimeNanoseconds - tFin) / 1_000_000.0))
        var finalObj: [String: Any] = [
            "type": "final",
            "text": accumulator.finalText,
            "finalize_ms": finMs,
            "partial_revisions": accumulator.partialRevisions,
            "volatile_churn": round(accumulator.volatileChurn * 1000.0) / 1000.0,
        ]
        if let conf = accumulator.averageConfidence {
            finalObj["confidence"] = round(conf * 10000.0) / 10000.0
        }
        emitJSON(finalObj)
        return 0
    } catch {
        emitJSON(["type": "error", "error": String(describing: error)])
        return 1
    }
}

@main
struct PerlaSTTMain {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        let args = CommandLine.arguments

        var locale = "en_IN"
        var checkMode = false
        var testWavPath: String? = nil

        var i = 1
        while i < args.count {
            switch args[i] {
            case "--locale":
                if i + 1 < args.count {
                    locale = args[i + 1]
                    i += 1
                }
            case "--check":
                checkMode = true
            case "--test-wav":
                if i + 1 < args.count {
                    testWavPath = args[i + 1]
                    i += 1
                }
            default:
                break
            }
            i += 1
        }

        guard #available(macOS 26.0, *) else {
            if checkMode {
                emitJSON(["available": false, "locale": "", "installed_locales": []])
            } else {
                emitJSON(["type": "error", "error": "macOS 26+ required for SpeechAnalyzer"])
            }
            exit(1)
        }

        let code: Int32
        if checkMode {
            code = await runCheck(preferredLocale: locale)
        } else if let wavPath = testWavPath {
            code = await runTestWav(wavPath: wavPath, preferredLocale: locale)
        } else {
            code = await runStdinStream(preferredLocale: locale)
        }
        exit(code)
    }
}
