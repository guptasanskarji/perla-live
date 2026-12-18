import AudioToolbox
import CoreAudio
import Darwin
import Dispatch
import Foundation

// Native macOS Hardware Acoustic Echo Cancellation (VoiceProcessingIO) mic helper for Perla.
// Real-time safe: zero heap allocations and zero blocking I/O inside CoreAudio RT callbacks.
// Uses a pre-allocated lock-free SPSC ring buffer drained by a dedicated stdout writer thread
// and DispatchSource signal handling for clean shutdown.
//
// Usage:
//   perla-aec --check            # Verify VoiceProcessingIO availability and exit cleanly
//   perla-aec                    # Run until stdin closes or SIGTERM/SIGINT
//   perla-aec --duration 0.5     # Capture for N seconds and exit cleanly (for smoke tests)

signal(SIGPIPE, SIG_IGN)
signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)

/// Pre-allocated lock-free Single-Producer Single-Consumer (SPSC) Int16 ring buffer.
/// Producer = CoreAudio RT input callback; Consumer = dedicated stdout writer thread.
final class LockFreePCMRingBuffer {
    let capacity: Int
    private let mask: Int
    private let storage: UnsafeMutablePointer<Int16>
    private var writePos: UInt64 = 0
    private var readPos: UInt64 = 0

    init(powerOfTwoCapacity: Int = 65536) {
        self.capacity = powerOfTwoCapacity
        self.mask = powerOfTwoCapacity - 1
        self.storage = UnsafeMutablePointer<Int16>.allocate(capacity: powerOfTwoCapacity)
        self.storage.initialize(repeating: 0, count: powerOfTwoCapacity)
    }

    deinit {
        storage.deinitialize(count: capacity)
        storage.deallocate()
    }

    /// Real-time safe non-blocking write (drops excess samples if consumer stalls).
    @inline(__always)
    func push(from src: UnsafePointer<Int16>, count: Int) {
        guard count > 0 else { return }
        let w = writePos
        let r = readPos
        OSMemoryBarrier()
        let used = Int(w &- r)
        let freeSpace = capacity - used
        if freeSpace <= 0 { return }
        let toWrite = min(count, freeSpace)
        let startIdx = Int(w) & mask
        let firstPart = min(toWrite, capacity - startIdx)
        memcpy(storage.advanced(by: startIdx), src, firstPart * MemoryLayout<Int16>.stride)
        let secondPart = toWrite - firstPart
        if secondPart > 0 {
            memcpy(storage, src.advanced(by: firstPart), secondPart * MemoryLayout<Int16>.stride)
        }
        OSMemoryBarrier()
        writePos = w &+ UInt64(toWrite)
    }

    /// Consumer read on dedicated writer thread. Returns number of Int16 samples copied.
    @inline(__always)
    func pop(into dst: UnsafeMutablePointer<Int16>, maxCount: Int) -> Int {
        guard maxCount > 0 else { return 0 }
        let r = readPos
        let w = writePos
        OSMemoryBarrier()
        let available = Int(w &- r)
        if available <= 0 { return 0 }
        let toRead = min(available, maxCount)
        let startIdx = Int(r) & mask
        let firstPart = min(toRead, capacity - startIdx)
        memcpy(dst, storage.advanced(by: startIdx), firstPart * MemoryLayout<Int16>.stride)
        let secondPart = toRead - firstPart
        if secondPart > 0 {
            memcpy(dst.advanced(by: firstPart), storage, secondPart * MemoryLayout<Int16>.stride)
        }
        OSMemoryBarrier()
        readPos = r &+ UInt64(toRead)
        return toRead
    }
}

final class CaptureContext {
    let unit: AudioUnit
    let maxRenderFrames: Int = 16384
    let renderBuf: UnsafeMutablePointer<Int16>
    let ring: LockFreePCMRingBuffer
    let stopFlag: UnsafeMutablePointer<Int32>
    let callbackCount: UnsafeMutablePointer<Int32>

    init(_ u: AudioUnit) {
        self.unit = u
        self.renderBuf = UnsafeMutablePointer<Int16>.allocate(capacity: maxRenderFrames)
        self.renderBuf.initialize(repeating: 0, count: maxRenderFrames)
        self.ring = LockFreePCMRingBuffer(powerOfTwoCapacity: 65536)
        self.stopFlag = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
        self.stopFlag.initialize(to: 0)
        self.callbackCount = UnsafeMutablePointer<Int32>.allocate(capacity: 1)
        self.callbackCount.initialize(to: 0)
    }

    deinit {
        renderBuf.deinitialize(count: maxRenderFrames)
        renderBuf.deallocate()
        stopFlag.deinitialize(count: 1)
        stopFlag.deallocate()
        callbackCount.deinitialize(count: 1)
        callbackCount.deallocate()
    }
}

private func queryDefaultOutputDeviceName() -> String {
    var deviceID = AudioDeviceID(kAudioObjectUnknown)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    let st1 = AudioObjectGetPropertyData(
        AudioObjectID(kAudioObjectSystemObject),
        &addr,
        0,
        nil,
        &size,
        &deviceID
    )
    guard st1 == noErr, deviceID != AudioDeviceID(kAudioObjectUnknown) else {
        return ""
    }
    var nameAddr = AudioObjectPropertyAddress(
        mSelector: kAudioObjectPropertyName,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var cfName: Unmanaged<CFString>? = nil
    var nameSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let st2 = AudioObjectGetPropertyData(
        deviceID,
        &nameAddr,
        0,
        nil,
        &nameSize,
        &cfName
    )
    guard st2 == noErr, let retained = cfName else {
        return ""
    }
    return retained.takeRetainedValue() as String
}

private func printCheckJSON(_ payload: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
       let line = String(data: data, encoding: .utf8)
    {
        print(line)
    } else {
        print("{\"available\": true, \"mode\": \"rt-ringbuffer\", \"output_device\": \"\"}")
    }
}

let args = CommandLine.arguments
let checkOnly = args.contains("--check")
var maxDuration: Double? = nil
if let idx = args.firstIndex(of: "--duration"), idx + 1 < args.count {
    maxDuration = Double(args[idx + 1])
}

var desc = AudioComponentDescription(
    componentType: kAudioUnitType_Output,
    componentSubType: kAudioUnitSubType_VoiceProcessingIO,
    componentManufacturer: kAudioUnitManufacturer_Apple,
    componentFlags: 0,
    componentFlagsMask: 0
)

guard let comp = AudioComponentFindNext(nil, &desc) else {
    if checkOnly {
        printCheckJSON([
            "available": false,
            "reason": "VoiceProcessingIO component not found",
            "output_device": queryDefaultOutputDeviceName(),
        ])
    } else {
        fputs("VoiceProcessingIO component not found\n", stderr)
    }
    exit(2)
}

if checkOnly {
    printCheckJSON([
        "available": true,
        "mode": "rt-ringbuffer",
        "output_device": queryDefaultOutputDeviceName(),
    ])
    exit(0)
}

var audioUnitOpt: AudioUnit?
var st = AudioComponentInstanceNew(comp, &audioUnitOpt)
guard st == noErr, let au = audioUnitOpt else {
    fputs("AudioComponentInstanceNew failed: \(st)\n", stderr)
    exit(3)
}

// Enable input bus 1 and output bus 0 (silence rendered) so macOS runs full hardware AEC
var enableIO: UInt32 = 1
st = AudioUnitSetProperty(
    au,
    kAudioOutputUnitProperty_EnableIO,
    kAudioUnitScope_Input,
    1,
    &enableIO,
    UInt32(MemoryLayout<UInt32>.size)
)
guard st == noErr else {
    fputs("EnableIO input failed: \(st)\n", stderr)
    exit(4)
}

var enableOut: UInt32 = 1
st = AudioUnitSetProperty(
    au,
    kAudioOutputUnitProperty_EnableIO,
    kAudioUnitScope_Output,
    0,
    &enableOut,
    UInt32(MemoryLayout<UInt32>.size)
)
guard st == noErr else {
    fputs("EnableIO output failed: \(st)\n", stderr)
    exit(5)
}

// Native 16 kHz mono signed 16-bit PCM format (VoiceProcessingIO resamples & cancels echo in hardware)
var asbd = AudioStreamBasicDescription(
    mSampleRate: 16000.0,
    mFormatID: kAudioFormatLinearPCM,
    mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
    mBytesPerPacket: 2,
    mFramesPerPacket: 1,
    mBytesPerFrame: 2,
    mChannelsPerFrame: 1,
    mBitsPerChannel: 16,
    mReserved: 0
)

st = AudioUnitSetProperty(
    au,
    kAudioUnitProperty_StreamFormat,
    kAudioUnitScope_Output,
    1,
    &asbd,
    UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
)
guard st == noErr else {
    fputs("SetFormat input failed: \(st)\n", stderr)
    exit(6)
}

st = AudioUnitSetProperty(
    au,
    kAudioUnitProperty_StreamFormat,
    kAudioUnitScope_Input,
    0,
    &asbd,
    UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
)
guard st == noErr else {
    fputs("SetFormat output failed: \(st)\n", stderr)
    exit(7)
}

// Ensure voice processing (AEC + AGC + noise suppression) is active
var bypass: UInt32 = 0
AudioUnitSetProperty(
    au,
    kAUVoiceIOProperty_BypassVoiceProcessing,
    kAudioUnitScope_Global,
    0,
    &bypass,
    UInt32(MemoryLayout<UInt32>.size)
)

// Minimize ducking of other macOS audio (macOS 14+) so TTS/music stay full volume
if #available(macOS 14.0, *) {
    var ducking = AUVoiceIOOtherAudioDuckingConfiguration(
        mEnableAdvancedDucking: false,
        mDuckingLevel: .min
    )
    AudioUnitSetProperty(
        au,
        kAUVoiceIOProperty_OtherAudioDuckingConfiguration,
        kAudioUnitScope_Global,
        0,
        &ducking,
        UInt32(MemoryLayout<AUVoiceIOOtherAudioDuckingConfiguration>.size)
    )
}

// Render silence on bus 0 so VPIO keeps its speaker echo reference active cleanly
var outCb = AURenderCallbackStruct(
    inputProc: { _, _, _, _, _, ioData in
        if let abl = ioData {
            let ptr = UnsafeMutableAudioBufferListPointer(abl)
            for buf in ptr {
                if let mData = buf.mData {
                    memset(mData, 0, Int(buf.mDataByteSize))
                }
            }
        }
        return noErr
    },
    inputProcRefCon: nil
)
st = AudioUnitSetProperty(
    au,
    kAudioUnitProperty_SetRenderCallback,
    kAudioUnitScope_Input,
    0,
    &outCb,
    UInt32(MemoryLayout<AURenderCallbackStruct>.size)
)
guard st == noErr else {
    fputs("SetRenderCallback failed: \(st)\n", stderr)
    exit(8)
}

let ctx = CaptureContext(au)
let ctxPtr = Unmanaged.passRetained(ctx).toOpaque()

// Signal handling via DispatchSource (async-signal-safe, zero C-handler UB)
let sigQueue = DispatchQueue(label: "perla.aec.signals")
let sigIntSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
sigIntSrc.setEventHandler {
    OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
}
sigIntSrc.resume()

let sigTermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
sigTermSrc.setEventHandler {
    OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
}
sigTermSrc.resume()

// CoreAudio real-time input callback: strictly lock-free, zero heap allocs, zero blocking syscalls
var inCb = AURenderCallbackStruct(
    inputProc: { inRefCon, ioActionFlags, inTimeStamp, _, inNumberFrames, _ in
        let c = Unmanaged<CaptureContext>.fromOpaque(inRefCon).takeUnretainedValue()
        if OSAtomicAdd32Barrier(0, c.stopFlag) != 0 {
            return noErr
        }
        let frames = Int(inNumberFrames)
        if frames <= 0 || frames > c.maxRenderFrames {
            return noErr
        }
        var abl = AudioBufferList(
            mNumberBuffers: 1,
            mBuffers: AudioBuffer(
                mNumberChannels: 1,
                mDataByteSize: UInt32(frames * 2),
                mData: UnsafeMutableRawPointer(c.renderBuf)
            )
        )
        let status = AudioUnitRender(c.unit, ioActionFlags, inTimeStamp, 1, inNumberFrames, &abl)
        if status == noErr {
            OSAtomicIncrement32Barrier(c.callbackCount)
            c.ring.push(from: c.renderBuf, count: frames)
        }
        return status
    },
    inputProcRefCon: ctxPtr
)

st = AudioUnitSetProperty(
    au,
    kAudioOutputUnitProperty_SetInputCallback,
    kAudioUnitScope_Global,
    0,
    &inCb,
    UInt32(MemoryLayout<AURenderCallbackStruct>.size)
)
guard st == noErr else {
    fputs("SetInputCallback failed: \(st)\n", stderr)
    exit(9)
}

st = AudioUnitInitialize(au)
guard st == noErr else {
    fputs("AudioUnitInitialize failed: \(st)\n", stderr)
    exit(10)
}

// Dedicated non-RT writer thread draining the lock-free ring buffer to stdout
let writerDone = DispatchSemaphore(value: 0)
DispatchQueue(label: "perla.aec.writer", qos: .userInteractive).async {
    let chunkCap = 4096
    let outBuf = UnsafeMutablePointer<Int16>.allocate(capacity: chunkCap)
    defer {
        outBuf.deallocate()
        writerDone.signal()
    }
    while true {
        let count = ctx.ring.pop(into: outBuf, maxCount: chunkCap)
        if count > 0 {
            let totalBytes = count * MemoryLayout<Int16>.stride
            var written = 0
            let rawPtr = UnsafeRawPointer(outBuf)
            while written < totalBytes {
                let n = write(STDOUT_FILENO, rawPtr.advanced(by: written), totalBytes - written)
                if n <= 0 {
                    OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
                    return
                }
                written += n
            }
        } else {
            if OSAtomicAdd32Barrier(0, ctx.stopFlag) != 0 {
                return
            }
            usleep(4_000)  // 4 ms idle poll (~0.1% CPU)
        }
    }
}

st = AudioOutputUnitStart(au)
guard st == noErr else {
    OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
    fputs("AudioOutputUnitStart failed: \(st)\n", stderr)
    exit(11)
}

// Watch CoreAudio default input/output route changes (AirPods, Bluetooth, HDMI, dock)
// so perla-aec exits immediately and AudioCapture restarts cleanly on the new route.
let systemObject = AudioObjectID(kAudioObjectSystemObject)
var defaultInAddr = AudioObjectPropertyAddress(
    mSelector: kAudioHardwarePropertyDefaultInputDevice,
    mScope: kAudioObjectPropertyScopeGlobal,
    mElement: kAudioObjectPropertyElementMain
)
var defaultOutAddr = AudioObjectPropertyAddress(
    mSelector: kAudioHardwarePropertyDefaultOutputDevice,
    mScope: kAudioObjectPropertyScopeGlobal,
    mElement: kAudioObjectPropertyElementMain
)
let routeQueue = DispatchQueue(label: "perla.aec.route")
let routeListener: AudioObjectPropertyListenerBlock = { _, _ in
    fputs("CoreAudio default device changed; exiting for restart\n", stderr)
    OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
}
let inListenerStatus = AudioObjectAddPropertyListenerBlock(
    systemObject,
    &defaultInAddr,
    routeQueue,
    routeListener
)
let outListenerStatus = AudioObjectAddPropertyListenerBlock(
    systemObject,
    &defaultOutAddr,
    routeQueue,
    routeListener
)

// Watch stdin EOF in background so closing stdin from Python shuts down cleanly
if maxDuration == nil {
    DispatchQueue.global(qos: .utility).async {
        var byte: UInt8 = 0
        while read(STDIN_FILENO, &byte, 1) > 0 {}
        OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
    }
}

let startNs = DispatchTime.now().uptimeNanoseconds
let durationNs: UInt64? = maxDuration.map { UInt64(max(0.0, $0) * 1_000_000_000.0) }
let stallLimitNs: UInt64 = 3_000_000_000  // 3.0s monotonic stall threshold
var lastSeenCallbacks: Int32 = OSAtomicAdd32Barrier(0, ctx.callbackCount)
var lastCallbackAdvanceNs: UInt64 = startNs
var exitCode: Int32 = 0
while OSAtomicAdd32Barrier(0, ctx.stopFlag) == 0 {
    let nowNs = DispatchTime.now().uptimeNanoseconds
    if let durNs = durationNs, (nowNs &- startNs) >= durNs {
        OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
        break
    }
    let curCallbacks = OSAtomicAdd32Barrier(0, ctx.callbackCount)
    if curCallbacks != lastSeenCallbacks {
        lastSeenCallbacks = curCallbacks
        lastCallbackAdvanceNs = nowNs
    } else if maxDuration == nil && (nowNs &- lastCallbackAdvanceNs) >= stallLimitNs {
        fputs("CoreAudio input stalled; exiting for restart\n", stderr)
        exitCode = 12
        OSAtomicCompareAndSwap32Barrier(0, 1, ctx.stopFlag)
        break
    }
    usleep(20_000)
}

if inListenerStatus == noErr {
    _ = AudioObjectRemovePropertyListenerBlock(systemObject, &defaultInAddr, routeQueue, routeListener)
}
if outListenerStatus == noErr {
    _ = AudioObjectRemovePropertyListenerBlock(systemObject, &defaultOutAddr, routeQueue, routeListener)
}
routeQueue.sync {}
AudioOutputUnitStop(au)
AudioUnitUninitialize(au)
AudioComponentInstanceDispose(au)
_ = writerDone.wait(timeout: .now() + 0.5)
sigIntSrc.cancel()
sigTermSrc.cancel()
Unmanaged<CaptureContext>.fromOpaque(ctxPtr).release()
exit(exitCode)
