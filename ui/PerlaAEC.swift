import AudioToolbox
import CoreAudio
import Foundation

// Native macOS Hardware Acoustic Echo Cancellation (VoiceProcessingIO) mic helper for Perla.
// Streams clean AEC-processed 16 kHz mono int16 PCM directly to stdout (~3 MB RAM, ~0.3% CPU).
// Usage:
//   perla-aec                    # Run until stdin closes or SIGTERM/SIGINT
//   perla-aec --duration 0.5     # Capture for N seconds and exit cleanly (for smoke tests)

signal(SIGPIPE, SIG_IGN)

final class CaptureContext {
    let unit: AudioUnit
    var buf = [Int16](repeating: 0, count: 4096)
    init(_ u: AudioUnit) { self.unit = u }
}

private var gStopFlag: Int32 = 0

private func handleSignal(_ sig: Int32) {
    gStopFlag = 1
}

signal(SIGINT, handleSignal)
signal(SIGTERM, handleSignal)

let args = CommandLine.arguments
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
    fputs("VoiceProcessingIO component not found\n", stderr)
    exit(2)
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

var inCb = AURenderCallbackStruct(
    inputProc: { inRefCon, ioActionFlags, inTimeStamp, _, inNumberFrames, _ in
        if gStopFlag != 0 {
            return noErr
        }
        let c = Unmanaged<CaptureContext>.fromOpaque(inRefCon).takeUnretainedValue()
        let frames = Int(inNumberFrames)
        if frames <= 0 {
            return noErr
        }
        if c.buf.count < frames {
            c.buf = [Int16](repeating: 0, count: frames)
        }
        var status: OSStatus = noErr
        c.buf.withUnsafeMutableBufferPointer { bp in
            var abl = AudioBufferList(
                mNumberBuffers: 1,
                mBuffers: AudioBuffer(
                    mNumberChannels: 1,
                    mDataByteSize: UInt32(frames * 2),
                    mData: bp.baseAddress
                )
            )
            status = AudioUnitRender(c.unit, ioActionFlags, inTimeStamp, 1, inNumberFrames, &abl)
            if status == noErr, let base = bp.baseAddress {
                let totalBytes = frames * 2
                var written = 0
                let rawPtr = UnsafeRawPointer(base)
                while written < totalBytes {
                    let n = write(STDOUT_FILENO, rawPtr.advanced(by: written), totalBytes - written)
                    if n <= 0 {
                        gStopFlag = 1
                        break
                    }
                    written += n
                }
            }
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

st = AudioOutputUnitStart(au)
guard st == noErr else {
    fputs("AudioOutputUnitStart failed: \(st)\n", stderr)
    exit(11)
}

// Watch stdin EOF in background so closing stdin from Python shuts down cleanly
if maxDuration == nil {
    DispatchQueue.global(qos: .utility).async {
        var byte: UInt8 = 0
        while read(STDIN_FILENO, &byte, 1) > 0 {}
        gStopFlag = 1
    }
}

let startTime = Date()
while gStopFlag == 0 {
    if let dur = maxDuration, Date().timeIntervalSince(startTime) >= dur {
        break
    }
    Thread.sleep(forTimeInterval: 0.05)
}

AudioOutputUnitStop(au)
AudioUnitUninitialize(au)
AudioComponentInstanceDispose(au)
exit(0)
