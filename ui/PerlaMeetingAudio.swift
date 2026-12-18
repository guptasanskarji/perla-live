import AVFoundation
import CoreGraphics
import CoreMedia
import Darwin
import Foundation
import ScreenCaptureKit

// Consent-first macOS ScreenCaptureKit system audio capture helper for Perla Meeting Copilot.
// Streams 16 kHz mono signed 16-bit PCM to stdout when explicitly started by the user.
// Usage:
//   perla-meeting-audio --check          # Non-interactive permission & ScreenCaptureKit check
//   perla-meeting-audio                  # Stream system audio until stdin closes or SIGTERM
//   perla-meeting-audio --duration 1.0   # Capture for N seconds and exit cleanly

private let gStopFlag: UnsafeMutablePointer<Int32> = {
    let p = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
    p.initialize(to: 0)
    return p
}()

@inline(__always)
private func requestStop() {
    OSAtomicCompareAndSwap32Barrier(0, 1, gStopFlag)
}

@inline(__always)
private func shouldStop() -> Bool {
    return OSAtomicAdd32Barrier(0, gStopFlag) != 0
}

private func handleSignal(_ sig: Int32) {
    OSAtomicCompareAndSwap32Barrier(0, 1, gStopFlag)
}

@available(macOS 13.0, *)
final class MeetingAudioDelegate: NSObject, SCStreamOutput, SCStreamDelegate {
    private let targetSampleRate: Double = 16000.0

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard !shouldStop() else { return }
        guard type == .audio, sampleBuffer.isValid else { return }
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return
        }
        let asbd = asbdPtr.pointee
        var blockBuffer: CMBlockBuffer?
        var neededSize: Int = 0
        let sizeStatus = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: &neededSize,
            bufferListOut: nil,
            bufferListSize: 0,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: nil
        )
        guard sizeStatus == noErr, neededSize >= MemoryLayout<AudioBufferList>.size else { return }

        let rawABL = UnsafeMutableRawPointer.allocate(
            byteCount: neededSize,
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { rawABL.deallocate() }
        let ablPtr = rawABL.bindMemory(to: AudioBufferList.self, capacity: 1)

        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: neededSize,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }

        let bufferList = UnsafeMutableAudioBufferListPointer(ablPtr)
        guard !bufferList.isEmpty else { return }

        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        let channels = max(1, Int(asbd.mChannelsPerFrame))
        let srcRate = max(8000.0, asbd.mSampleRate)

        var monoFloat: [Float] = []
        if isNonInterleaved && bufferList.count > 1 {
            // Mix all non-interleaved channel buffers cleanly to mono
            let firstBuf = bufferList[0]
            guard firstBuf.mData != nil, firstBuf.mDataByteSize > 0 else { return }
            let sampleSize = isFloat ? MemoryLayout<Float>.size : MemoryLayout<Int16>.size
            let frames = Int(firstBuf.mDataByteSize) / sampleSize
            guard frames > 0 else { return }
            monoFloat = [Float](repeating: 0, count: frames)
            var activeBuffers = 0
            for buf in bufferList {
                guard let data = buf.mData, buf.mDataByteSize > 0 else { continue }
                let count = min(frames, Int(buf.mDataByteSize) / sampleSize)
                if isFloat {
                    let ptr = data.bindMemory(to: Float.self, capacity: count)
                    for i in 0..<count {
                        monoFloat[i] += ptr[i]
                    }
                } else {
                    let ptr = data.bindMemory(to: Int16.self, capacity: count)
                    for i in 0..<count {
                        monoFloat[i] += Float(ptr[i]) / 32768.0
                    }
                }
                activeBuffers += 1
            }
            if activeBuffers > 1 {
                let scale = 1.0 / Float(activeBuffers)
                for i in 0..<frames {
                    monoFloat[i] *= scale
                }
            }
        } else {
            let buf = bufferList[0]
            guard let rawData = buf.mData, buf.mDataByteSize > 0 else { return }
            if isFloat {
                let count = Int(buf.mDataByteSize) / MemoryLayout<Float>.size
                let ptr = rawData.bindMemory(to: Float.self, capacity: count)
                if isNonInterleaved || channels == 1 {
                    monoFloat = Array(UnsafeBufferPointer(start: ptr, count: count))
                } else {
                    let frames = count / channels
                    monoFloat.reserveCapacity(frames)
                    for i in 0..<frames {
                        var sum: Float = 0
                        for ch in 0..<channels {
                            sum += ptr[i * channels + ch]
                        }
                        monoFloat.append(sum / Float(channels))
                    }
                }
            } else {
                let count = Int(buf.mDataByteSize) / MemoryLayout<Int16>.size
                let ptr = rawData.bindMemory(to: Int16.self, capacity: count)
                let frames = count / channels
                monoFloat.reserveCapacity(frames)
                for i in 0..<frames {
                    var sum: Float = 0
                    for ch in 0..<channels {
                        sum += Float(ptr[i * channels + ch]) / 32768.0
                    }
                    monoFloat.append(sum / Float(channels))
                }
            }
        }

        guard !monoFloat.isEmpty else { return }

        // Linear resample to 16 kHz mono int16 PCM
        let ratio = srcRate / targetSampleRate
        let outCount = max(1, Int(Double(monoFloat.count) / ratio))
        var pcm = [Int16](repeating: 0, count: outCount)
        for i in 0..<outCount {
            let srcIdx = min(monoFloat.count - 1, Int(Double(i) * ratio))
            let clamped = max(-1.0, min(1.0, monoFloat[srcIdx]))
            pcm[i] = Int16(clamped * 32767.0)
        }

        pcm.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            let totalBytes = bytes.count
            var written = 0
            while written < totalBytes {
                let n = write(STDOUT_FILENO, base.advanced(by: written), totalBytes - written)
                if n > 0 {
                    written += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    requestStop()
                    return
                }
            }
        }
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fputs("ScreenCaptureKit stream stopped: \(error.localizedDescription)\n", stderr)
        requestStop()
    }
}

@main
struct PerlaMeetingAudioMain {
    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        signal(SIGINT, handleSignal)
        signal(SIGTERM, handleSignal)

        let args = CommandLine.arguments
        let checkOnly = args.contains("--check")
        var maxDuration: Double? = nil
        if let idx = args.firstIndex(of: "--duration"), idx + 1 < args.count {
            maxDuration = Double(args[idx + 1])
        }

        let hasAccess = CGPreflightScreenCaptureAccess()
        if checkOnly {
            if #available(macOS 13.0, *) {
                let status = hasAccess ? "granted" : "denied"
                print("{\"available\": true, \"permission\": \"\(status)\"}")
                exit(hasAccess ? 0 : 2)
            } else {
                print("{\"available\": false, \"permission\": \"unsupported\"}")
                exit(3)
            }
        }

        guard hasAccess else {
            fputs("Screen & System Audio Recording permission not granted\n", stderr)
            exit(2)
        }

        guard #available(macOS 13.0, *) else {
            fputs("ScreenCaptureKit audio requires macOS 13.0+\n", stderr)
            exit(3)
        }

        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first else {
                fputs("No active display found for ScreenCaptureKit audio\n", stderr)
                exit(4)
            }
            let filter = SCContentFilter(display: display, excludingWindows: [])
            let cfg = SCStreamConfiguration()
            cfg.capturesAudio = true
            cfg.excludesCurrentProcessAudio = true
            cfg.sampleRate = 48000
            cfg.channelCount = 1
            cfg.width = 2
            cfg.height = 2
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 1)

            let delegate = MeetingAudioDelegate()
            let stream = SCStream(filter: filter, configuration: cfg, delegate: delegate)
            let queue = DispatchQueue(label: "perla.meeting.audio")
            try stream.addStreamOutput(delegate, type: .audio, sampleHandlerQueue: queue)
            try await stream.startCapture()

            // Monitor stdin EOF in background so parent exit stops capture cleanly
            DispatchQueue.global(qos: .utility).async {
                var byte: UInt8 = 0
                while read(STDIN_FILENO, &byte, 1) > 0 {}
                requestStop()
            }

            let start = Date()
            while !shouldStop() {
                if let limit = maxDuration, Date().timeIntervalSince(start) >= limit {
                    break
                }
                try? await Task.sleep(nanoseconds: 50_000_000)
            }

            try? await stream.stopCapture()
            exit(0)
        } catch {
            fputs("Failed to start ScreenCaptureKit audio capture: \(error.localizedDescription)\n", stderr)
            exit(5)
        }
    }
}
