import Foundation
import ImageIO
import Vision

private struct OCRBox: Encodable {
    let text: String
    let x: Double
    let y: Double
    let w: Double
    let h: Double
    let confidence: Double
}

private struct CLIOptions {
    var imagePath: String = ""
    var accurate: Bool = false
    var scale: Double = 1.0
}

private func writeStderr(_ message: String) {
    if let data = message.data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func parseArgs(_ args: [String]) -> CLIOptions? {
    var opts = CLIOptions()
    var i = 1
    while i < args.count {
        let arg = args[i]
        switch arg {
        case "--fast":
            opts.accurate = false
        case "--accurate":
            opts.accurate = true
        case "--scale":
            guard i + 1 < args.count, let val = Double(args[i + 1]), val.isFinite, val > 0.0 else {
                writeStderr("perla-ocr: --scale requires a positive finite number\n")
                return nil
            }
            opts.scale = val
            i += 1
        default:
            if arg.hasPrefix("--scale=") {
                let raw = String(arg.dropFirst("--scale=".count))
                guard let val = Double(raw), val.isFinite, val > 0.0 else {
                    writeStderr("perla-ocr: --scale requires a positive finite number\n")
                    return nil
                }
                opts.scale = val
            } else if arg.hasPrefix("-") {
                writeStderr("perla-ocr: unknown option: \(arg)\n")
                return nil
            } else if opts.imagePath.isEmpty {
                opts.imagePath = arg
            } else {
                writeStderr("perla-ocr: unexpected extra argument: \(arg)\n")
                return nil
            }
        }
        i += 1
    }
    if opts.imagePath.isEmpty {
        writeStderr("Usage: perla-ocr <image_path> [--fast | --accurate] [--scale <float>]\n")
        return nil
    }
    return opts
}

private func runMain() -> Int32 {
    guard let opts = parseArgs(CommandLine.arguments) else {
        return 2
    }

    let fileURL = URL(fileURLWithPath: opts.imagePath)
    guard FileManager.default.isReadableFile(atPath: fileURL.path) else {
        writeStderr("perla-ocr: file not readable: \(opts.imagePath)\n")
        return 1
    }

    guard let source = CGImageSourceCreateWithURL(fileURL as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else {
        writeStderr("perla-ocr: failed to decode image: \(opts.imagePath)\n")
        return 1
    }

    let imgW = Double(cgImage.width)
    let imgH = Double(cgImage.height)
    guard imgW > 0.0, imgH > 0.0 else {
        writeStderr("perla-ocr: image has invalid dimensions\n")
        return 1
    }

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = opts.accurate ? .accurate : .fast
    request.usesLanguageCorrection = opts.accurate

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        writeStderr("perla-ocr: Vision OCR failed: \(error.localizedDescription)\n")
        return 1
    }

    let invScale = 1.0 / opts.scale
    var boxes: [OCRBox] = []
    if let observations = request.results {
        boxes.reserveCapacity(observations.count)
        for obs in observations {
            guard let candidate = obs.topCandidates(1).first else { continue }
            let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { continue }

            let bb = obs.boundingBox
            let x = (Double(bb.origin.x) * imgW) * invScale
            let y = ((1.0 - Double(bb.origin.y) - Double(bb.size.height)) * imgH) * invScale
            let w = (Double(bb.size.width) * imgW) * invScale
            let h = (Double(bb.size.height) * imgH) * invScale
            let conf = Double(candidate.confidence)

            boxes.append(
                OCRBox(
                    text: text,
                    x: (x * 100.0).rounded() / 100.0,
                    y: (y * 100.0).rounded() / 100.0,
                    w: (w * 100.0).rounded() / 100.0,
                    h: (h * 100.0).rounded() / 100.0,
                    confidence: (conf * 10000.0).rounded() / 10000.0
                )
            )
        }
    }

    let encoder = JSONEncoder()
    do {
        let jsonData = try encoder.encode(boxes)
        FileHandle.standardOutput.write(jsonData)
        FileHandle.standardOutput.write(Data([0x0A]))
    } catch {
        writeStderr("perla-ocr: failed to encode JSON: \(error.localizedDescription)\n")
        return 1
    }

    return 0
}

exit(runMain())
