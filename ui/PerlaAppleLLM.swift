import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

private let defaultContextTokens = 4096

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

private func installSignalHandlers() -> [DispatchSourceSignal] {
    signal(SIGPIPE, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    signal(SIGINT, SIG_IGN)

    var sources: [DispatchSourceSignal] = []
    for sig in [SIGTERM, SIGINT] {
        let src = DispatchSource.makeSignalSource(signal: sig, queue: DispatchQueue.global(qos: .utility))
        src.setEventHandler {
            _exit(0)
        }
        src.resume()
        sources.append(src)
    }
    return sources
}

#if canImport(FoundationModels)
@available(macOS 26.0, *)
private func availabilityInfo() -> (available: Bool, reason: String, contextTokens: Int) {
    let model = SystemLanguageModel.default
    let ctx = model.contextSize > 0 ? model.contextSize : defaultContextTokens
    switch model.availability {
    case .available:
        return (true, "available", ctx)
    case .unavailable(.appleIntelligenceNotEnabled):
        return (false, "appleIntelligenceNotEnabled", ctx)
    case .unavailable(.deviceNotEligible):
        return (false, "deviceNotEligible", ctx)
    case .unavailable(.modelNotReady):
        return (false, "modelNotReady", ctx)
    @unknown default:
        return (false, "unavailable", ctx)
    }
}

@available(macOS 26.0, *)
private func runCheckMacOS26() -> Int32 {
    let info = availabilityInfo()
    emitJSON([
        "available": info.available,
        "reason": info.reason,
        "context_tokens": info.contextTokens,
    ])
    return 0
}

@available(macOS 26.0, *)
private func computeDelta(previous: String, current: String) -> String {
    if current.hasPrefix(previous) {
        return String(current.dropFirst(previous.count))
    }
    let commonPrefix = current.commonPrefix(with: previous)
    if current.count > commonPrefix.count {
        return String(current.dropFirst(commonPrefix.count))
    }
    return ""
}

@available(macOS 26.0, *)
private func runNDJSONLoopMacOS26() async -> Int32 {
    var session: LanguageModelSession? = nil
    var activeInstructions: String = ""

    while let rawLine = readLine(strippingNewline: true) {
        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            continue
        }

        guard let data = trimmed.data(using: .utf8),
              let parsed = try? JSONSerialization.jsonObject(with: data, options: []),
              let obj = parsed as? [String: Any]
        else {
            emitJSON([
                "type": "error",
                "code": "generation_error",
                "error": "Invalid JSON input line",
            ])
            continue
        }

        if let cmd = obj["cmd"] as? String, cmd.lowercased() == "quit" || cmd.lowercased() == "exit" {
            break
        }

        let prompt = (obj["prompt"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let instructions = (obj["instructions"] as? String) ?? (obj["system"] as? String) ?? ""
        let reset = (obj["reset"] as? Bool) ?? false

        if reset {
            session = nil
            activeInstructions = ""
            if prompt.isEmpty {
                emitJSON(["type": "done", "text": ""])
                continue
            }
        }

        if prompt.isEmpty {
            emitJSON(["type": "done", "text": ""])
            continue
        }

        let info = availabilityInfo()
        guard info.available else {
            emitJSON([
                "type": "error",
                "code": "unavailable",
                "error": "Apple FoundationModels unavailable: \(info.reason)",
            ])
            continue
        }

        if session == nil || (!instructions.isEmpty && instructions != activeInstructions) {
            let trimmedInstructions = instructions.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedInstructions.isEmpty {
                session = LanguageModelSession(model: .default)
                activeInstructions = ""
            } else {
                session = LanguageModelSession(model: .default, instructions: trimmedInstructions)
                activeInstructions = trimmedInstructions
            }
        }

        guard let activeSession = session else {
            emitJSON([
                "type": "error",
                "code": "unavailable",
                "error": "Failed to initialize LanguageModelSession",
            ])
            continue
        }

        let t0 = DispatchTime.now().uptimeNanoseconds
        var ttftMs: Double? = nil
        var emittedText = ""

        do {
            let stream = activeSession.streamResponse(to: prompt)
            for try await snapshot in stream {
                let current = snapshot.content
                let delta = computeDelta(previous: emittedText, current: current)
                if !delta.isEmpty {
                    if ttftMs == nil {
                        ttftMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
                    }
                    emitJSON([
                        "type": "delta",
                        "text": delta,
                    ])
                }
                emittedText = current
            }

            let totalMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            var donePayload: [String: Any] = [
                "type": "done",
                "text": emittedText,
                "total_ms": round(totalMs * 10.0) / 10.0,
            ]
            if let first = ttftMs {
                donePayload["ttft_ms"] = round(first * 10.0) / 10.0
            }
            emitJSON(donePayload)
        } catch let genErr as LanguageModelSession.GenerationError {
            switch genErr {
            case .exceededContextWindowSize(let ctx):
                session = nil
                emitJSON([
                    "type": "error",
                    "code": "context_window_exceeded",
                    "error": ctx.debugDescription,
                ])
            case .assetsUnavailable(let ctx):
                emitJSON([
                    "type": "error",
                    "code": "unavailable",
                    "error": ctx.debugDescription,
                ])
            default:
                emitJSON([
                    "type": "error",
                    "code": "generation_error",
                    "error": genErr.localizedDescription,
                ])
            }
        } catch {
            emitJSON([
                "type": "error",
                "code": "generation_error",
                "error": String(describing: error),
            ])
        }
    }

    return 0
}
#endif

@main
struct PerlaAppleLLMMain {
    static func main() async {
        let signalSources = installSignalHandlers()
        defer { _ = signalSources }

        let args = CommandLine.arguments
        let checkMode = args.contains("--check")

        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            if checkMode {
                exit(runCheckMacOS26())
            }
            let code = await runNDJSONLoopMacOS26()
            exit(code)
        }
        #endif

        if checkMode {
            emitJSON([
                "available": false,
                "reason": "unsupported_os",
                "context_tokens": defaultContextTokens,
            ])
            exit(0)
        }

        // Consume stdin gracefully and report unavailability on unsupported SDK/OS.
        while let rawLine = readLine(strippingNewline: true) {
            if rawLine.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                continue
            }
            emitJSON([
                "type": "error",
                "code": "unavailable",
                "error": "Apple FoundationModels requires macOS 26+ with Apple Intelligence",
            ])
        }
        exit(0)
    }
}
