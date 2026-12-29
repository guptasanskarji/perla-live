import Carbon
import Cocoa
import Foundation

struct HUDUpdate: Decodable {
    let state: String?          // idle, listening, dictating, processing, speaking, screen, action, muted, error
    let title: String?
    let subtitle: String?
    let backend: String?
    let level: Double?          // 0.0..1.0 real-time mic OR TTS speech amplitude
    let latency: String?        // e.g. "STT 280ms · LLM 1.1s · TTS 340ms"
    let voice: String?          // active edge voice name for menu bar checkmark
    let dry_run: Bool?          // desktop safety dry-run state
    let mode: String?           // active voice mode: normal, brief, study, focus
    let speaker_muted: Bool?    // independent Perla speaker output mute state
}

// MARK: - Theme Presets (Pearl / Midnight / Aurora)

enum HUDTheme: String, CaseIterable {
    case pearl = "pearl"
    case midnight = "midnight"
    case aurora = "aurora"

    var displayName: String {
        switch self {
        case .pearl: return "Pearl (Default)"
        case .midnight: return "Midnight (Deep Obsidian)"
        case .aurora: return "Aurora (Luminous Glow)"
        }
    }

    var material: NSVisualEffectView.Material {
        switch self {
        case .pearl: return .hudWindow
        case .midnight: return .underWindowBackground
        case .aurora: return .popover
        }
    }

    var tintOverlayColor: NSColor {
        switch self {
        case .pearl: return NSColor(calibratedWhite: 0.06, alpha: 0.16)
        case .midnight: return NSColor(calibratedRed: 0.04, green: 0.05, blue: 0.10, alpha: 0.52)
        case .aurora: return NSColor(calibratedRed: 0.12, green: 0.06, blue: 0.22, alpha: 0.28)
        }
    }

    func palette(for state: String) -> (primary: NSColor, secondary: NSColor) {
        switch self {
        case .pearl:
            switch state {
            case "listening":
                return (NSColor(calibratedRed: 0.16, green: 0.86, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.08, green: 0.52, blue: 0.98, alpha: 1.0))
            case "dictating":
                return (NSColor(calibratedRed: 0.08, green: 0.92, blue: 0.86, alpha: 1.0),
                        NSColor(calibratedRed: 0.04, green: 0.60, blue: 0.72, alpha: 1.0))
            case "screen":
                return (NSColor(calibratedRed: 0.30, green: 0.72, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.55, green: 0.36, blue: 1.0, alpha: 1.0))
            case "action":
                return (NSColor(calibratedRed: 1.0, green: 0.80, blue: 0.22, alpha: 1.0),
                        NSColor(calibratedRed: 1.0, green: 0.52, blue: 0.14, alpha: 1.0))
            case "processing":
                return (NSColor(calibratedRed: 0.76, green: 0.48, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.42, green: 0.28, blue: 0.96, alpha: 1.0))
            case "speaking":
                return (NSColor(calibratedRed: 0.22, green: 0.94, blue: 0.68, alpha: 1.0),
                        NSColor(calibratedRed: 0.12, green: 0.72, blue: 0.95, alpha: 1.0))
            case "muted":
                return (.systemOrange, NSColor(calibratedRed: 0.75, green: 0.35, blue: 0.05, alpha: 1.0))
            case "error":
                return (.systemRed, NSColor(calibratedRed: 0.68, green: 0.10, blue: 0.15, alpha: 1.0))
            default:
                return (NSColor(calibratedRed: 0.78, green: 0.86, blue: 1.0, alpha: 0.95),
                        NSColor(calibratedRed: 0.55, green: 0.64, blue: 0.90, alpha: 0.90))
            }

        case .midnight:
            switch state {
            case "listening":
                return (NSColor(calibratedRed: 0.24, green: 0.76, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.14, green: 0.34, blue: 0.88, alpha: 1.0))
            case "dictating":
                return (NSColor(calibratedRed: 0.12, green: 0.88, blue: 0.84, alpha: 1.0),
                        NSColor(calibratedRed: 0.06, green: 0.46, blue: 0.68, alpha: 1.0))
            case "screen":
                return (NSColor(calibratedRed: 0.42, green: 0.66, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.32, green: 0.24, blue: 0.86, alpha: 1.0))
            case "action":
                return (NSColor(calibratedRed: 1.0, green: 0.74, blue: 0.26, alpha: 1.0),
                        NSColor(calibratedRed: 0.92, green: 0.42, blue: 0.12, alpha: 1.0))
            case "processing":
                return (NSColor(calibratedRed: 0.62, green: 0.44, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.26, green: 0.18, blue: 0.78, alpha: 1.0))
            case "speaking":
                return (NSColor(calibratedRed: 0.16, green: 0.90, blue: 0.82, alpha: 1.0),
                        NSColor(calibratedRed: 0.10, green: 0.54, blue: 0.86, alpha: 1.0))
            case "muted":
                return (.systemOrange, NSColor(calibratedRed: 0.65, green: 0.28, blue: 0.05, alpha: 1.0))
            case "error":
                return (.systemRed, NSColor(calibratedRed: 0.62, green: 0.08, blue: 0.14, alpha: 1.0))
            default:
                return (NSColor(calibratedRed: 0.56, green: 0.66, blue: 0.96, alpha: 0.92),
                        NSColor(calibratedRed: 0.28, green: 0.34, blue: 0.66, alpha: 0.90))
            }

        case .aurora:
            switch state {
            case "listening":
                return (NSColor(calibratedRed: 0.26, green: 0.92, blue: 0.98, alpha: 1.0),
                        NSColor(calibratedRed: 0.84, green: 0.42, blue: 0.98, alpha: 1.0))
            case "dictating":
                return (NSColor(calibratedRed: 0.14, green: 0.96, blue: 0.90, alpha: 1.0),
                        NSColor(calibratedRed: 0.18, green: 0.70, blue: 0.96, alpha: 1.0))
            case "screen":
                return (NSColor(calibratedRed: 0.48, green: 0.86, blue: 1.0, alpha: 1.0),
                        NSColor(calibratedRed: 0.92, green: 0.46, blue: 0.88, alpha: 1.0))
            case "action":
                return (NSColor(calibratedRed: 1.0, green: 0.82, blue: 0.36, alpha: 1.0),
                        NSColor(calibratedRed: 1.0, green: 0.42, blue: 0.58, alpha: 1.0))
            case "processing":
                return (NSColor(calibratedRed: 0.96, green: 0.46, blue: 0.86, alpha: 1.0),
                        NSColor(calibratedRed: 0.48, green: 0.32, blue: 0.98, alpha: 1.0))
            case "speaking":
                return (NSColor(calibratedRed: 0.34, green: 0.96, blue: 0.72, alpha: 1.0),
                        NSColor(calibratedRed: 0.92, green: 0.54, blue: 0.96, alpha: 1.0))
            case "muted":
                return (.systemOrange, NSColor(calibratedRed: 0.82, green: 0.34, blue: 0.22, alpha: 1.0))
            case "error":
                return (.systemRed, NSColor(calibratedRed: 0.78, green: 0.14, blue: 0.32, alpha: 1.0))
            default:
                return (NSColor(calibratedRed: 0.96, green: 0.76, blue: 0.94, alpha: 0.96),
                        NSColor(calibratedRed: 0.58, green: 0.64, blue: 0.98, alpha: 0.92))
            }
        }
    }
}

// MARK: - Helper: True Circular / Rounded Mask Image (eliminates macOS NSVisualEffectView square corners)

private func makeRoundedMaskImage(size: NSSize, cornerRadius: CGFloat) -> NSImage {
    let img = NSImage(size: size)
    img.lockFocus()
    NSColor.clear.set()
    NSRect(origin: .zero, size: size).fill()
    let path = NSBezierPath(
        roundedRect: NSRect(origin: .zero, size: size),
        xRadius: cornerRadius,
        yRadius: cornerRadius
    )
    NSColor.black.setFill()
    path.fill()
    img.unlockFocus()
    return img
}

// MARK: - Reusable Click-vs-Drag Tracking Helper

private func trackClickOrDrag(
    in window: NSWindow,
    initialEvent: NSEvent,
    onDragBegan: (() -> Void)? = nil,
    onDragEnded: (() -> Void)? = nil,
    onClick: () -> Void
) {
    let startMouse = NSEvent.mouseLocation
    let startOrigin = window.frame.origin
    var didDrag = false

    window.trackEvents(
        matching: [.leftMouseDragged, .leftMouseUp],
        timeout: NSEvent.foreverDuration,
        mode: .eventTracking
    ) { event, stop in
        guard let ev = event else { return }
        switch ev.type {
        case .leftMouseDragged:
            let cur = NSEvent.mouseLocation
            let dx = cur.x - startMouse.x
            let dy = cur.y - startMouse.y
            if !didDrag && hypot(dx, dy) >= 5.0 {
                didDrag = true
                onDragBegan?()
            }
            if didDrag {
                window.setFrameOrigin(NSPoint(x: startOrigin.x + dx, y: startOrigin.y + dy))
            }
        case .leftMouseUp:
            stop.pointee = true
            if didDrag {
                onDragEnded?()
            } else {
                onClick()
            }
        default:
            break
        }
    }
}

// MARK: - Living Pearl Voice Orb (Gemini Live / Siri style + Direct Click Shortcut)

final class LivingPearlOrbView: NSView {
    private let outerRipple1 = CAShapeLayer()
    private let outerRipple2 = CAShapeLayer()
    private let auraLayer = CAShapeLayer()
    private let coreContainer = CALayer()
    private let coreGradient = CAGradientLayer()
    private let innerHighlight = CAShapeLayer()

    private var currentState: String = "idle"
    private var primaryColor: NSColor = NSColor(calibratedRed: 0.72, green: 0.84, blue: 1.0, alpha: 1.0)
    private var secondaryColor: NSColor = NSColor(calibratedRed: 0.50, green: 0.65, blue: 0.98, alpha: 1.0)
    private var phase: Double = 0.0
    private var speechLevel: Double = 0.0
    private var animTimer: Timer?

    var onOrbClicked: (() -> Void)?
    var onDragBegan: (() -> Void)?
    var onDragEnded: (() -> Void)?

    override var mouseDownCanMoveWindow: Bool { false }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        setupOrbLayers()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        wantsLayer = true
        setupOrbLayers()
    }

    override func mouseDown(with event: NSEvent) {
        guard let win = window else { return }
        trackClickOrDrag(
            in: win,
            initialEvent: event,
            onDragBegan: { [weak self] in self?.onDragBegan?() },
            onDragEnded: { [weak self] in self?.onDragEnded?() },
            onClick: { [weak self] in self?.onOrbClicked?() }
        )
    }

    private func setupOrbLayers() {
        guard let root = layer else { return }
        let center = CGPoint(x: bounds.midX, y: bounds.midY)

        for ring in [outerRipple1, outerRipple2] {
            ring.frame = bounds
            ring.path = CGPath(ellipseIn: CGRect(x: center.x - 16, y: center.y - 16, width: 32, height: 32), transform: nil)
            ring.fillColor = NSColor.clear.cgColor
            ring.strokeColor = primaryColor.withAlphaComponent(0.0).cgColor
            ring.lineWidth = 1.8
            root.addSublayer(ring)
        }

        auraLayer.frame = bounds
        auraLayer.path = CGPath(ellipseIn: CGRect(x: center.x - 21, y: center.y - 21, width: 42, height: 42), transform: nil)
        auraLayer.fillColor = primaryColor.withAlphaComponent(0.22).cgColor
        root.addSublayer(auraLayer)

        let coreSize: CGFloat = 30.0
        let coreRect = CGRect(x: center.x - coreSize / 2, y: center.y - coreSize / 2, width: coreSize, height: coreSize)
        coreContainer.frame = coreRect
        coreContainer.cornerRadius = coreSize / 2.0
        coreContainer.masksToBounds = true

        coreGradient.frame = CGRect(origin: .zero, size: coreRect.size)
        coreGradient.colors = [
            NSColor.white.withAlphaComponent(0.95).cgColor,
            primaryColor.cgColor,
            secondaryColor.cgColor,
        ]
        coreGradient.locations = [0.0, 0.45, 1.0]
        coreGradient.startPoint = CGPoint(x: 0.25, y: 0.15)
        coreGradient.endPoint = CGPoint(x: 0.85, y: 0.90)
        coreContainer.addSublayer(coreGradient)
        root.addSublayer(coreContainer)

        innerHighlight.frame = bounds
        innerHighlight.path = CGPath(
            ellipseIn: CGRect(x: center.x - 7.5, y: center.y + 2.5, width: 10, height: 6.5),
            transform: nil
        )
        innerHighlight.fillColor = NSColor.white.withAlphaComponent(0.45).cgColor
        root.addSublayer(innerHighlight)

        startTimer(interval: 1.0 / 10.0)
    }

    private func startTimer(interval: TimeInterval) {
        animTimer?.invalidate()
        animTimer = Timer.scheduledTimer(withTimeInterval: interval, repeats: true) { [weak self] _ in
            self?.tick()
        }
    }

    func setState(_ state: String, primary: NSColor, secondary: NSColor) {
        currentState = state
        primaryColor = primary
        secondaryColor = secondary

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        coreGradient.colors = [
            NSColor.white.withAlphaComponent(state == "muted" ? 0.55 : 0.95).cgColor,
            primary.cgColor,
            secondary.cgColor,
        ]
        auraLayer.fillColor = primary.withAlphaComponent(state == "muted" ? 0.10 : 0.24).cgColor
        outerRipple1.strokeColor = primary.cgColor
        outerRipple2.strokeColor = secondary.cgColor
        CATransaction.commit()

        if state == "muted" {
            animTimer?.invalidate()
            animTimer = nil
            renderOrb(coreScale: 0.86, auraScale: 0.88, r1Scale: 1.0, r1Alpha: 0.0, r2Scale: 1.0, r2Alpha: 0.0, rot: 0.0)
        } else if state == "listening" || state == "dictating" || state == "speaking" || state == "processing" {
            startTimer(interval: 1.0 / 30.0)
        } else {
            startTimer(interval: 1.0 / 10.0)
        }
    }

    func setLevel(_ level: Double) {
        let clamped = max(0.0, min(1.0, level))
        if clamped > speechLevel {
            speechLevel = speechLevel * 0.25 + clamped * 0.75
        } else {
            speechLevel = speechLevel * 0.78 + clamped * 0.22
        }
    }

    private func tick() {
        switch currentState {
        case "speaking":
            phase += 0.22
            let synthPulse = 0.5 + 0.5 * sin(phase * 1.4) * cos(phase * 0.65)
            let amp = max(speechLevel, 0.18 + 0.28 * synthPulse)
            let coreScale = CGFloat(0.94 + 0.34 * amp)
            let auraScale = CGFloat(1.02 + 0.42 * amp)

            let cycle1 = (phase * 0.30).truncatingRemainder(dividingBy: 1.0)
            let cycle2 = (phase * 0.30 + 0.5).truncatingRemainder(dividingBy: 1.0)
            let r1Scale = CGFloat(1.0 + cycle1 * (0.62 + 0.42 * amp))
            let r1Alpha = Float((1.0 - cycle1) * (0.45 + 0.45 * amp))
            let r2Scale = CGFloat(1.0 + cycle2 * (0.62 + 0.42 * amp))
            let r2Alpha = Float((1.0 - cycle2) * (0.35 + 0.40 * amp))
            let rot = CGFloat(phase * 0.35)
            speechLevel *= 0.86
            renderOrb(coreScale: coreScale, auraScale: auraScale, r1Scale: r1Scale, r1Alpha: r1Alpha, r2Scale: r2Scale, r2Alpha: r2Alpha, rot: rot)

        case "listening":
            phase += 0.18
            let amp = max(0.10, speechLevel)
            let coreScale = CGFloat(0.95 + 0.32 * amp + 0.04 * sin(phase))
            let auraScale = CGFloat(1.05 + 0.40 * amp)
            let cycle = (phase * 0.24).truncatingRemainder(dividingBy: 1.0)
            let r1Scale = CGFloat(1.0 + cycle * (0.52 + 0.45 * amp))
            let r1Alpha = Float((1.0 - cycle) * (0.30 + 0.55 * amp))
            speechLevel *= 0.85
            renderOrb(coreScale: coreScale, auraScale: auraScale, r1Scale: r1Scale, r1Alpha: r1Alpha, r2Scale: 1.0, r2Alpha: 0.0, rot: CGFloat(phase * 0.25))

        case "dictating":
            phase += 0.20
            let amp = max(0.14, speechLevel)
            let coreScale = CGFloat(0.96 + 0.30 * amp + 0.05 * sin(phase * 1.2))
            let auraScale = CGFloat(1.06 + 0.38 * amp)
            let cycle1 = (phase * 0.26).truncatingRemainder(dividingBy: 1.0)
            let cycle2 = (phase * 0.26 + 0.5).truncatingRemainder(dividingBy: 1.0)
            let r1Scale = CGFloat(1.0 + cycle1 * (0.56 + 0.40 * amp))
            let r1Alpha = Float((1.0 - cycle1) * (0.36 + 0.50 * amp))
            let r2Scale = CGFloat(1.0 + cycle2 * (0.56 + 0.40 * amp))
            let r2Alpha = Float((1.0 - cycle2) * (0.26 + 0.36 * amp))
            speechLevel *= 0.85
            renderOrb(coreScale: coreScale, auraScale: auraScale, r1Scale: r1Scale, r1Alpha: r1Alpha, r2Scale: r2Scale, r2Alpha: r2Alpha, rot: CGFloat(phase * 0.30))

        case "processing":
            phase += 0.20
            let breathe = 0.5 + 0.5 * sin(phase)
            let coreScale = CGFloat(0.92 + 0.14 * breathe)
            let auraScale = CGFloat(1.0 + 0.20 * breathe)
            renderOrb(coreScale: coreScale, auraScale: auraScale, r1Scale: CGFloat(1.16 + 0.10 * breathe), r1Alpha: Float(0.32 * breathe), r2Scale: 1.0, r2Alpha: 0.0, rot: CGFloat(phase * 1.1))

        default:
            phase += 0.10
            let breathe = 0.5 + 0.5 * sin(phase)
            let coreScale = CGFloat(0.94 + 0.06 * breathe)
            let auraScale = CGFloat(0.96 + 0.08 * breathe)
            renderOrb(coreScale: coreScale, auraScale: auraScale, r1Scale: 1.0, r1Alpha: 0.0, r2Scale: 1.0, r2Alpha: 0.0, rot: CGFloat(phase * 0.12))
        }
    }

    private func renderOrb(
        coreScale: CGFloat,
        auraScale: CGFloat,
        r1Scale: CGFloat,
        r1Alpha: Float,
        r2Scale: CGFloat,
        r2Alpha: Float,
        rot: CGFloat
    ) {
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.05)

        coreContainer.transform = CATransform3DMakeScale(coreScale, coreScale, 1.0)
        coreGradient.transform = CATransform3DMakeRotation(rot, 0, 0, 1)
        auraLayer.transform = CATransform3DMakeScale(auraScale, auraScale, 1.0)
        innerHighlight.transform = CATransform3DMakeScale(coreScale, coreScale, 1.0)

        outerRipple1.transform = CATransform3DMakeScale(r1Scale, r1Scale, 1.0)
        outerRipple1.opacity = r1Alpha
        outerRipple2.transform = CATransform3DMakeScale(r2Scale, r2Scale, 1.0)
        outerRipple2.opacity = r2Alpha

        CATransaction.commit()
    }
}

// MARK: - Mini Live Sound Bars & Thinking Dots (Bubble Header Indicator)

final class MiniWaveIndicatorView: NSView {
    enum Mode {
        case hidden
        case bars
        case dots
    }

    private var barLayers: [CALayer] = []
    private var dotLayers: [CALayer] = []
    private var mode: Mode = .hidden
    private var accentColor: NSColor = NSColor(calibratedRed: 0.35, green: 0.95, blue: 0.74, alpha: 1.0)
    private var level: Double = 0.0
    private var phase: Double = 0.0
    private var animTimer: Timer?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        setupLayers()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        wantsLayer = true
        setupLayers()
    }

    private func setupLayers() {
        guard let root = layer else { return }
        // 4 live voice bars
        let barW: CGFloat = 2.6
        let barGap: CGFloat = 2.8
        let totalBarW = 4 * barW + 3 * barGap
        let barStartX = bounds.width - totalBarW
        for i in 0..<4 {
            let l = CALayer()
            l.frame = CGRect(x: barStartX + CGFloat(i) * (barW + barGap), y: 2, width: barW, height: 6)
            l.cornerRadius = barW / 2.0
            l.backgroundColor = accentColor.cgColor
            l.isHidden = true
            root.addSublayer(l)
            barLayers.append(l)
        }
        // 3 animated thinking dots
        let dotS: CGFloat = 3.6
        let dotGap: CGFloat = 3.4
        let totalDotW = 3 * dotS + 2 * dotGap
        let dotStartX = bounds.width - totalDotW
        for i in 0..<3 {
            let d = CALayer()
            d.frame = CGRect(x: dotStartX + CGFloat(i) * (dotS + dotGap), y: (bounds.height - dotS) / 2.0, width: dotS, height: dotS)
            d.cornerRadius = dotS / 2.0
            d.backgroundColor = accentColor.cgColor
            d.isHidden = true
            root.addSublayer(d)
            dotLayers.append(d)
        }
    }

    func configure(mode: Mode, color: NSColor) {
        if self.mode == mode && self.accentColor == color && (mode == .hidden || animTimer != nil) {
            return
        }
        self.mode = mode
        self.accentColor = color
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for l in barLayers {
            l.backgroundColor = color.cgColor
            l.isHidden = (mode != .bars)
        }
        for d in dotLayers {
            d.backgroundColor = color.cgColor
            d.isHidden = (mode != .dots)
        }
        CATransaction.commit()

        animTimer?.invalidate()
        animTimer = nil
        if mode == .bars || mode == .dots {
            animTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 24.0, repeats: true) { [weak self] _ in
                self?.tick()
            }
            tick()
        }
    }

    func setLevel(_ value: Double) {
        let clamped = max(0.0, min(1.0, value))
        level = level * 0.45 + clamped * 0.55
    }

    private func tick() {
        phase += 0.28
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.05)
        if mode == .bars {
            let maxH = max(10.0, bounds.height)
            let synth = 0.55 + 0.35 * abs(sin(phase * 0.55))
            let baseAmp = max(level, synth)
            let weights: [Double] = [0.68, 1.0, 0.86, 0.58]
            for (idx, l) in barLayers.enumerated() {
                let wave = 0.42 + 0.58 * abs(sin(phase * 1.15 + Double(idx) * 0.95))
                let h = max(4.0, CGFloat(wave * baseAmp * weights[idx]) * maxH)
                let y = (bounds.height - h) / 2.0
                l.frame = CGRect(x: l.frame.minX, y: y, width: l.frame.width, height: h)
                l.opacity = Float(0.72 + 0.28 * wave)
            }
            level *= 0.88
        } else if mode == .dots {
            for (idx, d) in dotLayers.enumerated() {
                let wave = 0.5 + 0.5 * sin(phase * 0.9 - Double(idx) * 1.05)
                let y = (bounds.height - 3.6) / 2.0 + CGFloat(wave * 3.0 - 1.2)
                d.frame = CGRect(x: d.frame.minX, y: y, width: 3.6, height: 3.6)
                d.opacity = Float(0.35 + 0.65 * wave)
            }
        }
        CATransaction.commit()
    }
}

// MARK: - Interactive Hover Glass View (separate hover for Orb vs Speech Bubble)

final class InteractiveGlassView: NSVisualEffectView {
    var onHoverChanged: ((Bool) -> Void)?
    var onClicked: (() -> Void)?
    var onDragBegan: (() -> Void)?
    var onDragEnded: (() -> Void)?
    var handleClickAndDrag: Bool = false

    private var trackingArea: NSTrackingArea?

    override var mouseDownCanMoveWindow: Bool { !handleClickAndDrag }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        var options: NSTrackingArea.Options = [.mouseEnteredAndExited, .activeAlways, .inVisibleRect]
        if let win = window {
            let winPt = win.convertPoint(fromScreen: NSEvent.mouseLocation)
            let localPt = convert(winPt, from: nil)
            if bounds.contains(localPt) {
                options.insert(.assumeInside)
            }
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: options,
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingArea = area
    }

    override func mouseEntered(with event: NSEvent) {
        onHoverChanged?(true)
    }

    override func mouseExited(with event: NSEvent) {
        onHoverChanged?(false)
    }

    override func mouseDown(with event: NSEvent) {
        guard handleClickAndDrag, let win = window else {
            super.mouseDown(with: event)
            return
        }
        trackClickOrDrag(
            in: win,
            initialEvent: event,
            onDragBegan: { [weak self] in self?.onDragBegan?() },
            onDragEnded: { [weak self] in self?.onDragEnded?() },
            onClick: { [weak self] in self?.onClicked?() }
        )
    }
}

// MARK: - Non-Draggable Hover Action Bar & Press-Highlighted Mini Buttons

final class NonDraggableActionBarView: NSView {
    override var mouseDownCanMoveWindow: Bool { false }
}

final class MiniActionButton: NSButton {
    override var mouseDownCanMoveWindow: Bool { false }

    override func highlight(_ flag: Bool) {
        super.highlight(flag)
        CATransaction.begin()
        CATransaction.setAnimationDuration(flag ? 0.05 : 0.14)
        layer?.backgroundColor = NSColor.white.withAlphaComponent(flag ? 0.38 : 0.16).cgColor
        layer?.borderColor = NSColor.white.withAlphaComponent(flag ? 0.55 : 0.0).cgColor
        CATransaction.commit()
    }
}

// MARK: - Carbon Global HotKey Callback

private var gHotKeyDelegate: HUDAppDelegate?

private func hotKeyHandler(
    _ nextHandler: EventHandlerCallRef?,
    _ event: EventRef?,
    _ userData: UnsafeMutableRawPointer?
) -> OSStatus {
    var hotKeyID = EventHotKeyID()
    let status = GetEventParameter(
        event,
        EventParamName(kEventParamDirectObject),
        EventParamType(typeEventHotKeyID),
        nil,
        MemoryLayout<EventHotKeyID>.size,
        nil,
        &hotKeyID
    )
    if status == noErr {
        let eventKind = GetEventKind(event)
        DispatchQueue.main.async {
            if eventKind == UInt32(kEventHotKeyReleased) {
                if hotKeyID.id == 2 {
                    gHotKeyDelegate?.handleOptionSpaceReleased()
                }
                return
            }
            switch hotKeyID.id {
            case 1:
                gHotKeyDelegate?.emitAction("toggle_mute")
            case 2:
                gHotKeyDelegate?.handleOptionSpacePressed()
            case 3:
                gHotKeyDelegate?.emitAction("stop_now")
            case 4:
                gHotKeyDelegate?.emitAction("dictate_toggle")
            default:
                break
            }
        }
    }
    return noErr
}

// MARK: - Main Living Pearl Orb + Pop-Out Website AI Speech Bubble + Smart Menu Bar

final class HUDAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let defaultsPosXKey = "perla.hud.orbCenterX"
    private let defaultsPosYKey = "perla.hud.orbCenterY"
    private let defaultsThemeKey = "perla.hud.theme"

    private var panel: NSPanel!
    private var rootView: NSView!
    private var glassView: InteractiveGlassView!
    private var glassTintLayer: CALayer!
    private var orbView: LivingPearlOrbView!
    private var emojiBadgeBg: NSView!
    private var emojiLabel: NSTextField!
    private var actionBar: NonDraggableActionBarView!
    private var micBtn: NSButton!
    private var speakerBtn: NSButton!

    // Pop-out AI Assistant speech bubble (auto-flips LEFT or RIGHT of the Circle Orb)
    private var bubbleView: InteractiveGlassView!
    private var bubbleTintLayer: CALayer!
    private var bubbleHeaderLabel: NSTextField!
    private var bubbleWaveView: MiniWaveIndicatorView!
    private var bubbleBodyLabel: NSTextField!

    private var statusItem: NSStatusItem?
    private var muteMenuItem: NSMenuItem?
    private var speakerMuteMenuItem: NSMenuItem?
    private var dryRunMenuItem: NSMenuItem?
    private var captionsMenuItem: NSMenuItem?
    private var latencyMenuItem: NSMenuItem?
    private var voiceMenuItems: [String: NSMenuItem] = [:]
    private var themeMenuItems: [HUDTheme: NSMenuItem] = [:]
    private var modeMenuItems: [String: NSMenuItem] = [:]

    private var hotKeyRefs: [EventHotKeyRef] = []
    private var position: String = "top-right"
    private var ephemeral: Bool = false
    private var activeTheme: HUDTheme = .pearl
    private var activeMode: String = "normal"
    private var currentState: String = "idle"
    private var lastSubtitle: String = ""
    private var lastHeaderText: String = "Perla"
    private var isMuted: Bool = false
    private var isSpeakerMuted: Bool = false
    private var isOrbHovered: Bool = false
    private var isBubbleHovered: Bool = false
    private var optionSpaceIsHeld: Bool = false
    private var optionSpacePressedAt: TimeInterval = 0.0
    private let holdToTalkMinDuration: TimeInterval = 0.30
    private var isDryRun: Bool = false
    private var showBubbleEnabled: Bool = true
    private var bubbleActive: Bool = false
    private var activeVoice: String = "en-IN-NeerjaExpressiveNeural"
    private var orbAnchorCenter: NSPoint? = nil
    private var currentOrbLocalCenter: NSPoint = .zero
    private var expandToRight: Bool = false
    private var isProgrammaticMove: Bool = false
    private var isDragging: Bool = false
    private var hoverExitWork: DispatchWorkItem?
    private var bubbleHideWork: DispatchWorkItem?
    private var dragSettleWork: DispatchWorkItem?
    private var copiedFlashWork: DispatchWorkItem?
    private var collapseWork: DispatchWorkItem?
    private var glideTimer: Timer?

    private let orbDiameter: CGFloat = 66.0
    private let badgeSize: CGFloat = 24.0
    private let badgePadTop: CGFloat = 8.0
    private let badgePadSide: CGFloat = 6.0
    private let bubbleWidth: CGFloat = 264.0
    private let bubbleHeight: CGFloat = 84.0
    private let bubbleGap: CGFloat = 10.0
    private let snapThreshold: CGFloat = 64.0
    private let edgeMargin: CGFloat = 18.0

    private let voiceChoices: [(String, String)] = [
        ("Neerja Expressive (Hinglish)", "en-IN-NeerjaExpressiveNeural"),
        ("Ava Multilingual (Conversational)", "en-US-AvaMultilingualNeural"),
        ("Swara (Hindi / Hinglish)", "hi-IN-SwaraNeural"),
        ("Neerja Standard", "en-IN-NeerjaNeural"),
    ]

    private let modeChoices: [(String, String)] = [
        ("Normal", "normal"),
        ("Brief (1-2 lines)", "brief"),
        ("Study (Tutor)", "study"),
        ("Focus (Wake-Only)", "focus"),
    ]

    init(position: String, themeOverride: HUDTheme?, ephemeral: Bool) {
        self.position = position
        self.ephemeral = ephemeral
        super.init()

        if let override = themeOverride {
            self.activeTheme = override
        } else if !ephemeral,
                  let savedTheme = UserDefaults.standard.string(forKey: defaultsThemeKey),
                  let parsed = HUDTheme(rawValue: savedTheme) {
            self.activeTheme = parsed
        }

        if !ephemeral {
            let ud = UserDefaults.standard
            if ud.object(forKey: defaultsPosXKey) != nil && ud.object(forKey: defaultsPosYKey) != nil {
                let pt = NSPoint(x: ud.double(forKey: defaultsPosXKey), y: ud.double(forKey: defaultsPosYKey))
                self.orbAnchorCenter = pt
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupPanel()
        setupMenuBar()
        registerGlobalHotKeys()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(onScreenParametersChanged),
            name: NSApplication.didChangeScreenParametersNotification,
            object: nil
        )
        applyUpdate(
            HUDUpdate(
                state: "idle",
                title: "Perla · Ready",
                subtitle: "",
                backend: "agy",
                level: nil,
                latency: nil,
                voice: activeVoice,
                dry_run: false,
                mode: activeMode,
                speaker_muted: false
            )
        )
        startStdinReader()
    }

    func applicationWillTerminate(_ notification: Notification) {
        NotificationCenter.default.removeObserver(self)
        for ref in hotKeyRefs {
            UnregisterEventHotKey(ref)
        }
        hotKeyRefs.removeAll()
    }

    @objc private func onScreenParametersChanged() {
        if let anchor = orbAnchorCenter, let screen = activeScreen(for: anchor) {
            let vf = screen.visibleFrame
            let half = orbDiameter / 2.0
            orbAnchorCenter = NSPoint(
                x: max(vf.minX + half + 8, min(vf.maxX - half - 8, anchor.x)),
                y: max(vf.minY + half + 8, min(vf.maxY - half - 8, anchor.y))
            )
            saveOrbPosition()
        }
        refreshLayout(animated: true)
    }

    func windowDidMove(_ notification: Notification) {
        guard !isProgrammaticMove else { return }
        let newCenter = NSPoint(
            x: panel.frame.minX + currentOrbLocalCenter.x,
            y: panel.frame.minY + currentOrbLocalCenter.y
        )
        orbAnchorCenter = newCenter
        // Never fight the user's cursor while actively dragging!
        guard !isDragging else { return }
        dragSettleWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.finishDragAndSnap()
        }
        dragSettleWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.14, execute: work)
    }

    private func handleDragBegan() {
        isDragging = true
        stopGlide()
        dragSettleWork?.cancel()
        dragSettleWork = nil
    }

    private func finishDragAndSnap() {
        isDragging = false
        dragSettleWork?.cancel()
        dragSettleWork = nil
        guard let current = orbAnchorCenter else { return }
        let snapped = applyMagneticEdgeSnap(for: current)
        orbAnchorCenter = snapped
        saveOrbPosition()
        refreshLayout(animated: true, glideOrigin: true)
    }

    private func stopGlide() {
        glideTimer?.invalidate()
        glideTimer = nil
    }

    /// Silky 60 FPS cubic ease-out glide for magnetic edge snap and reset position (zero AppKit resize stutter).
    private func glidePanelOrigin(to targetOrigin: NSPoint, duration: TimeInterval = 0.24) {
        stopGlide()
        let startOrigin = panel.frame.origin
        let dx = targetOrigin.x - startOrigin.x
        let dy = targetOrigin.y - startOrigin.y
        if hypot(dx, dy) < 1.0 {
            isProgrammaticMove = true
            panel.setFrameOrigin(targetOrigin)
            isProgrammaticMove = false
            return
        }

        isProgrammaticMove = true
        let startTime = CACurrentMediaTime()
        let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { [weak self] t in
            guard let self = self else {
                t.invalidate()
                return
            }
            let raw = (CACurrentMediaTime() - startTime) / duration
            if raw >= 1.0 {
                t.invalidate()
                self.glideTimer = nil
                self.panel.setFrameOrigin(targetOrigin)
                self.isProgrammaticMove = false
                return
            }
            let p = max(0.0, min(1.0, raw))
            // Smooth cubic ease-out: fast start, pillow-soft deceleration into snapped edge
            let eased = 1.0 - pow(1.0 - p, 3.0)
            let cur = NSPoint(
                x: startOrigin.x + dx * CGFloat(eased),
                y: startOrigin.y + dy * CGFloat(eased)
            )
            self.panel.setFrameOrigin(cur)
        }
        RunLoop.main.add(timer, forMode: .common)
        glideTimer = timer
    }

    private func applyMagneticEdgeSnap(for center: NSPoint) -> NSPoint {
        guard let screen = activeScreen(for: center) else { return center }
        let vf = screen.visibleFrame
        let half = orbDiameter / 2.0
        var sx = center.x
        var sy = center.y

        let leftTarget = vf.minX + edgeMargin + badgePadSide + half
        let rightTarget = vf.maxX - edgeMargin - badgePadSide - half
        let bottomTarget = vf.minY + edgeMargin + half
        let topTarget = vf.maxY - edgeMargin - badgePadTop - half

        if abs(sx - leftTarget) <= snapThreshold || sx < leftTarget {
            sx = leftTarget
        } else if abs(sx - rightTarget) <= snapThreshold || sx > rightTarget {
            sx = rightTarget
        }

        if abs(sy - bottomTarget) <= snapThreshold || sy < bottomTarget {
            sy = bottomTarget
        } else if abs(sy - topTarget) <= snapThreshold || sy > topTarget {
            sy = topTarget
        }

        sx = max(vf.minX + half + 8, min(vf.maxX - half - 8, sx))
        sy = max(vf.minY + half + 8, min(vf.maxY - half - 8, sy))
        return NSPoint(x: sx, y: sy)
    }

    private func saveOrbPosition() {
        guard !ephemeral else { return }
        let ud = UserDefaults.standard
        if let pt = orbAnchorCenter {
            ud.set(Double(pt.x), forKey: defaultsPosXKey)
            ud.set(Double(pt.y), forKey: defaultsPosYKey)
        } else {
            ud.removeObject(forKey: defaultsPosXKey)
            ud.removeObject(forKey: defaultsPosYKey)
        }
    }

    private func saveTheme() {
        guard !ephemeral else { return }
        UserDefaults.standard.set(activeTheme.rawValue, forKey: defaultsThemeKey)
    }

    private func setupPanel() {
        let initialSize = NSSize(width: orbDiameter + badgePadSide, height: orbDiameter + badgePadTop)
        let visibleFrame = activeScreen(for: orbAnchorCenter)?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let initAnchor = orbAnchorCenter ?? defaultOrbCenter(in: visibleFrame)
        let initExpandRight = shouldExpandToRight(orbCenter: initAnchor, in: visibleFrame, extraWidth: 0)
        expandToRight = initExpandRight
        let initOrbLocal = orbLocalCenter(panelSize: initialSize, showBubble: false, toRight: initExpandRight)
        currentOrbLocalCenter = initOrbLocal
        let frame = computeFrame(for: initialSize, orbLocal: initOrbLocal)

        panel = NSPanel(
            contentRect: frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.delegate = self
        panel.level = .floating
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.ignoresMouseEvents = false
        panel.isMovableByWindowBackground = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        rootView = NSView(frame: NSRect(origin: .zero, size: initialSize))
        rootView.wantsLayer = true
        rootView.layer?.backgroundColor = NSColor.clear.cgColor

        // 1. Pop-out Website-Style AI Speech Bubble (separate hover-pause + click-to-copy!)
        let bSize = NSSize(width: bubbleWidth, height: bubbleHeight)
        bubbleView = InteractiveGlassView(frame: NSRect(origin: .zero, size: bSize))
        bubbleView.material = activeTheme.material
        bubbleView.state = .active
        bubbleView.blendingMode = .behindWindow
        bubbleView.wantsLayer = true
        bubbleView.layer?.cornerRadius = 18.0
        bubbleView.layer?.masksToBounds = true
        bubbleView.layer?.borderWidth = 1.2
        bubbleView.layer?.borderColor = NSColor(calibratedRed: 0.22, green: 0.94, blue: 0.68, alpha: 0.48).cgColor
        bubbleView.maskImage = makeRoundedMaskImage(size: bSize, cornerRadius: 18.0)
        bubbleView.handleClickAndDrag = true
        bubbleView.toolTip = "Click to copy reply · Hover to pause"
        bubbleView.onHoverChanged = { [weak self] hovered in
            self?.handleBubbleHover(hovered)
        }
        bubbleView.onClicked = { [weak self] in
            self?.handleBubbleClicked()
        }
        bubbleView.onDragBegan = { [weak self] in
            self?.handleDragBegan()
        }
        bubbleView.onDragEnded = { [weak self] in
            self?.finishDragAndSnap()
        }
        bubbleView.isHidden = true

        bubbleTintLayer = CALayer()
        bubbleTintLayer.frame = NSRect(origin: .zero, size: bSize)
        bubbleTintLayer.backgroundColor = activeTheme.tintOverlayColor.cgColor
        bubbleView.layer?.addSublayer(bubbleTintLayer)

        bubbleHeaderLabel = NSTextField(labelWithString: "Perla")
        bubbleHeaderLabel.frame = NSRect(x: 14, y: bubbleHeight - 23, width: bubbleWidth - 58, height: 15)
        bubbleHeaderLabel.font = NSFont.systemFont(ofSize: 10.5, weight: .semibold)
        bubbleHeaderLabel.textColor = NSColor(calibratedRed: 0.35, green: 0.95, blue: 0.74, alpha: 1.0)
        bubbleView.addSubview(bubbleHeaderLabel)

        bubbleWaveView = MiniWaveIndicatorView(frame: NSRect(x: bubbleWidth - 40, y: bubbleHeight - 23, width: 26, height: 14))
        bubbleView.addSubview(bubbleWaveView)

        bubbleBodyLabel = NSTextField(wrappingLabelWithString: "")
        bubbleBodyLabel.frame = NSRect(x: 14, y: 8, width: bubbleWidth - 28, height: bubbleHeight - 32)
        bubbleBodyLabel.font = NSFont.systemFont(ofSize: 11.5, weight: .regular)
        bubbleBodyLabel.textColor = NSColor.white.withAlphaComponent(0.92)
        bubbleBodyLabel.usesSingleLineMode = false
        bubbleBodyLabel.cell?.wraps = true
        bubbleBodyLabel.cell?.isScrollable = false
        bubbleBodyLabel.lineBreakMode = .byWordWrapping
        bubbleBodyLabel.cell?.truncatesLastVisibleLine = true
        bubbleBodyLabel.maximumNumberOfLines = 3
        bubbleBodyLabel.preferredMaxLayoutWidth = bubbleWidth - 28
        bubbleView.addSubview(bubbleBodyLabel)
        rootView.addSubview(bubbleView)

        // 2. Pure Floating Circle Orb (anchored FIXED; expands only on orb hover for mini buttons)
        let glassSize = NSSize(width: orbDiameter, height: orbDiameter)
        glassView = InteractiveGlassView(frame: NSRect(origin: .zero, size: glassSize))
        glassView.material = activeTheme.material
        glassView.state = .active
        glassView.blendingMode = .behindWindow
        glassView.wantsLayer = true
        glassView.layer?.cornerRadius = orbDiameter / 2.0
        glassView.layer?.masksToBounds = true
        glassView.layer?.borderWidth = 1.8
        glassView.layer?.borderColor = NSColor.white.withAlphaComponent(0.32).cgColor
        glassView.maskImage = makeRoundedMaskImage(size: glassSize, cornerRadius: orbDiameter / 2.0)
        glassView.onHoverChanged = { [weak self] hovered in
            self?.handleOrbHover(hovered)
        }
        rootView.addSubview(glassView)

        glassTintLayer = CALayer()
        glassTintLayer.frame = NSRect(origin: .zero, size: glassSize)
        glassTintLayer.backgroundColor = activeTheme.tintOverlayColor.cgColor
        glassView.layer?.addSublayer(glassTintLayer)

        orbView = LivingPearlOrbView(frame: NSRect(x: 0, y: 0, width: orbDiameter, height: orbDiameter))
        orbView.onOrbClicked = { [weak self] in
            self?.handleOrbClicked()
        }
        orbView.onDragBegan = { [weak self] in
            self?.handleDragBegan()
        }
        orbView.onDragEnded = { [weak self] in
            self?.finishDragAndSnap()
        }
        glassView.addSubview(orbView)

        actionBar = NonDraggableActionBarView(frame: NSRect(x: 10, y: (orbDiameter - 30) / 2, width: 124, height: 30))
        actionBar.isHidden = true
        micBtn = makeMiniButton(symbol: "mic.fill", tip: "Mute / Unmute Mic (⌥⇧M)", action: #selector(onMenuToggleMute), x: 0)
        speakerBtn = makeMiniButton(symbol: "speaker.wave.2.fill", tip: "Mute / Unmute Perla Speaker", action: #selector(onMenuToggleSpeakerMute), x: 32)
        let stopBtn = makeMiniButton(symbol: "stop.fill", tip: "Stop (⌥⇧S)", action: #selector(onMenuStopNow), x: 64)
        let screenBtn = makeMiniButton(symbol: "camera.viewfinder", tip: "Look at Screen", action: #selector(onMenuCaptureScreen), x: 96)
        actionBar.addSubview(micBtn)
        actionBar.addSubview(speakerBtn)
        actionBar.addSubview(stopBtn)
        actionBar.addSubview(screenBtn)
        glassView.addSubview(actionBar)

        // 3. Mirrored Contextual Emoji Status Badge (hidden on Idle!)
        emojiBadgeBg = NSView(frame: NSRect(x: 0, y: 0, width: badgeSize, height: badgeSize))
        emojiBadgeBg.wantsLayer = true
        emojiBadgeBg.layer?.backgroundColor = NSColor(calibratedWhite: 0.12, alpha: 0.92).cgColor
        emojiBadgeBg.layer?.cornerRadius = badgeSize / 2.0
        emojiBadgeBg.layer?.borderWidth = 1.2
        emojiBadgeBg.layer?.borderColor = NSColor.white.withAlphaComponent(0.35).cgColor
        emojiBadgeBg.isHidden = true

        emojiLabel = NSTextField(labelWithString: "")
        emojiLabel.frame = NSRect(x: 0, y: 3, width: badgeSize, height: 18)
        emojiLabel.alignment = .center
        emojiLabel.font = NSFont.systemFont(ofSize: 13.0)
        emojiBadgeBg.addSubview(emojiLabel)
        rootView.addSubview(emojiBadgeBg)

        panel.contentView = rootView
        applyThemeAppearance()
        layoutSubviews(
            panelSize: initialSize,
            glassSize: glassSize,
            showActions: false,
            showBubble: false,
            toRight: expandToRight
        )
        panel.orderFrontRegardless()
    }

    private func applyThemeAppearance() {
        let darkAppearance = NSAppearance(named: .darkAqua)
        glassView.appearance = darkAppearance
        bubbleView.appearance = darkAppearance
        glassView.material = activeTheme.material
        bubbleView.material = activeTheme.material
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        glassTintLayer.backgroundColor = activeTheme.tintOverlayColor.cgColor
        bubbleTintLayer.backgroundColor = activeTheme.tintOverlayColor.cgColor
        CATransaction.commit()
        for (theme, item) in themeMenuItems {
            item.state = (theme == activeTheme) ? .on : .off
        }
    }

    private func makeMiniButton(symbol: String, tip: String, action: Selector, x: CGFloat) -> NSButton {
        let btn = MiniActionButton(frame: NSRect(x: x, y: 1, width: 28, height: 28))
        btn.isBordered = false
        btn.setButtonType(.momentaryPushIn)
        btn.bezelStyle = .inline
        btn.wantsLayer = true
        btn.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.16).cgColor
        btn.layer?.borderWidth = 1.0
        btn.layer?.borderColor = NSColor.clear.cgColor
        btn.layer?.cornerRadius = 14
        btn.toolTip = tip
        btn.target = self
        btn.action = action
        if let img = NSImage(systemSymbolName: symbol, accessibilityDescription: tip) {
            img.isTemplate = true
            btn.image = img
            btn.contentTintColor = .white
        }
        return btn
    }

    private func updateMuteButtonIcon() {
        let sym = isMuted ? "mic.slash.fill" : "mic.fill"
        if let img = NSImage(systemSymbolName: sym, accessibilityDescription: "Mute / Unmute Mic") {
            img.isTemplate = true
            micBtn.image = img
            micBtn.contentTintColor = isMuted
                ? NSColor(calibratedRed: 1.0, green: 0.36, blue: 0.32, alpha: 1.0)
                : .white
        }
    }

    private func updateSpeakerButtonIcon() {
        let sym = isSpeakerMuted ? "speaker.slash.fill" : "speaker.wave.2.fill"
        if let img = NSImage(systemSymbolName: sym, accessibilityDescription: "Mute / Unmute Perla Speaker") {
            img.isTemplate = true
            speakerBtn.image = img
            speakerBtn.contentTintColor = isSpeakerMuted ? .systemOrange : .white
        }
        speakerMuteMenuItem?.title = isSpeakerMuted ? "Unmute Perla Speaker" : "Mute Perla Speaker"
        speakerMuteMenuItem?.state = isSpeakerMuted ? .on : .off
    }

    private func isCursorInsideGlassView(tolerance: CGFloat = 6.0) -> Bool {
        let rectInWindow = glassView.convert(glassView.bounds, to: nil)
        let screenRect = panel.convertToScreen(rectInWindow).insetBy(dx: -tolerance, dy: -tolerance)
        return screenRect.contains(NSEvent.mouseLocation)
    }

    private func collapseOrbHoverImmediately() {
        hoverExitWork?.cancel()
        hoverExitWork = nil
        if isOrbHovered {
            isOrbHovered = false
            refreshLayout(animated: true)
        }
    }

    private func scheduleHoverExitCheck(remainingGraceChecks: Int = 8) {
        hoverExitWork?.cancel()
        hoverExitWork = nil
        let work = DispatchWorkItem { [weak self] in
            guard let self = self else { return }
            self.hoverExitWork = nil
            guard self.isOrbHovered else { return }
            if self.isCursorInsideGlassView(tolerance: 0.0) {
                return
            }
            if remainingGraceChecks > 0 && self.isCursorInsideGlassView(tolerance: 6.0) {
                self.scheduleHoverExitCheck(remainingGraceChecks: remainingGraceChecks - 1)
                return
            }
            self.isOrbHovered = false
            self.refreshLayout(animated: true)
        }
        hoverExitWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25, execute: work)
    }

    private func handleOrbHover(_ hovered: Bool) {
        hoverExitWork?.cancel()
        hoverExitWork = nil
        if hovered {
            if !isOrbHovered {
                isOrbHovered = true
                refreshLayout(animated: true)
            }
        } else {
            scheduleHoverExitCheck()
        }
    }

    private func handleBubbleHover(_ hovered: Bool) {
        isBubbleHovered = hovered
        let (primary, _) = activeTheme.palette(for: currentState)
        if hovered {
            bubbleHideWork?.cancel()
            bubbleHideWork = nil
            bubbleView.layer?.borderColor = primary.withAlphaComponent(0.88).cgColor
            bubbleView.layer?.borderWidth = 1.5
        } else {
            bubbleView.layer?.borderColor = primary.withAlphaComponent(0.55).cgColor
            bubbleView.layer?.borderWidth = 1.2
            if bubbleActive && !isActiveBubbleState() {
                scheduleBubbleAutoTuck(after: 1.5)
            }
        }
    }

    private func handleBubbleClicked() {
        let text = bubbleBodyLabel.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)

        copiedFlashWork?.cancel()
        bubbleHeaderLabel.stringValue = "Copied ✓"
        let work = DispatchWorkItem { [weak self] in
            guard let self = self else { return }
            self.bubbleHeaderLabel.stringValue = self.lastHeaderText
        }
        copiedFlashWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.3, execute: work)
    }

    private func handleOrbClicked() {
        if currentState == "speaking" {
            emitAction("stop_now")
        } else if currentState == "dictating" {
            emitAction("dictate_toggle")
        } else if currentState == "muted" {
            emitAction("toggle_mute")
        } else {
            emitAction("push_to_talk")
        }
    }

    private func activeScreen(for point: NSPoint?) -> NSScreen? {
        if let pt = point {
            for screen in NSScreen.screens {
                if screen.frame.contains(pt) {
                    return screen
                }
            }
            if let nearest = NSScreen.screens.min(by: { a, b in
                let da = hypot(pt.x - a.frame.midX, pt.y - a.frame.midY)
                let db = hypot(pt.x - b.frame.midX, pt.y - b.frame.midY)
                return da < db
            }) {
                return nearest
            }
        }
        if let winScreen = panel?.screen {
            return winScreen
        }
        return NSScreen.main ?? NSScreen.screens.first
    }

    private func defaultOrbCenter(in screenFrame: NSRect) -> NSPoint {
        let cx: CGFloat
        if position.contains("left") {
            cx = screenFrame.minX + edgeMargin + badgePadSide + orbDiameter / 2.0
        } else {
            cx = screenFrame.maxX - edgeMargin - badgePadSide - orbDiameter / 2.0
        }
        let cy: CGFloat
        if position.hasPrefix("bottom") {
            cy = screenFrame.minY + edgeMargin + orbDiameter / 2.0
        } else if position.contains("center") {
            cy = screenFrame.midY
        } else {
            cy = screenFrame.maxY - edgeMargin - badgePadTop - orbDiameter / 2.0
        }
        return NSPoint(x: cx, y: cy)
    }

    private func shouldExpandToRight(orbCenter: NSPoint, in screenFrame: NSRect, extraWidth: CGFloat) -> Bool {
        let spaceLeft = orbCenter.x - screenFrame.minX - orbDiameter / 2.0 - 8.0
        let spaceRight = screenFrame.maxX - orbCenter.x - orbDiameter / 2.0 - 8.0
        var toRight = orbCenter.x < screenFrame.midX
        if extraWidth > 0 {
            if toRight && spaceRight < extraWidth && spaceLeft >= extraWidth {
                toRight = false
            } else if !toRight && spaceLeft < extraWidth && spaceRight >= extraWidth {
                toRight = true
            }
        }
        return toRight
    }

    private func orbLocalCenter(panelSize: NSSize, showBubble: Bool, toRight: Bool) -> NSPoint {
        let glassY: CGFloat
        if showBubble {
            glassY = max(0, min(panelSize.height - badgePadTop - orbDiameter, (panelSize.height - orbDiameter) / 2.0))
        } else {
            glassY = 0
        }
        let orbX = toRight ? badgePadSide : (panelSize.width - badgePadSide - orbDiameter)
        return NSPoint(x: orbX + orbDiameter / 2.0, y: glassY + orbDiameter / 2.0)
    }

    private func computeFrame(for size: NSSize, orbLocal: NSPoint) -> NSRect {
        let screenFrame = activeScreen(for: orbAnchorCenter)?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let anchor = orbAnchorCenter ?? defaultOrbCenter(in: screenFrame)
        let rawX = anchor.x - orbLocal.x
        let rawY = anchor.y - orbLocal.y
        let x = max(screenFrame.minX + 8, min(screenFrame.maxX - size.width - 8, rawX))
        let y = max(screenFrame.minY + 8, min(screenFrame.maxY - size.height - 8, rawY))
        return NSRect(x: x, y: y, width: size.width, height: size.height)
    }

    private func resolveLayout() -> (panelSize: NSSize, glassSize: NSSize, showActions: Bool, showBubble: Bool, toRight: Bool) {
        let screenFrame = activeScreen(for: orbAnchorCenter)?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let anchor = orbAnchorCenter ?? defaultOrbCenter(in: screenFrame)

        if isOrbHovered {
            let extraW: CGFloat = 136.0
            let toRight = shouldExpandToRight(orbCenter: anchor, in: screenFrame, extraWidth: extraW)
            let gs = NSSize(width: orbDiameter + extraW, height: orbDiameter)
            return (NSSize(width: gs.width + badgePadSide, height: gs.height + badgePadTop), gs, true, false, toRight)
        }
        let wantsBubble = showBubbleEnabled && bubbleActive && !bubbleBodyLabel.stringValue.isEmpty
        if wantsBubble {
            let extraW: CGFloat = bubbleWidth + bubbleGap
            let toRight = shouldExpandToRight(orbCenter: anchor, in: screenFrame, extraWidth: extraW)
            let gs = NSSize(width: orbDiameter, height: orbDiameter)
            let totalW = orbDiameter + extraW + badgePadSide
            let totalH = max(bubbleHeight, orbDiameter + badgePadTop)
            return (NSSize(width: totalW, height: totalH), gs, false, true, toRight)
        }
        let toRight = shouldExpandToRight(orbCenter: anchor, in: screenFrame, extraWidth: 0)
        let gs = NSSize(width: orbDiameter, height: orbDiameter)
        return (NSSize(width: gs.width + badgePadSide, height: gs.height + badgePadTop), gs, false, false, toRight)
    }

    private func layoutSubviews(panelSize: NSSize, glassSize: NSSize, showActions: Bool, showBubble: Bool, toRight: Bool) {
        rootView.frame = NSRect(origin: .zero, size: panelSize)

        let gw = glassSize.width
        let gh = glassSize.height
        let glassY: CGFloat
        if showBubble {
            glassY = max(0, min(panelSize.height - badgePadTop - gh, (panelSize.height - gh) / 2.0))
        } else {
            glassY = 0
        }
        let glassX = toRight ? badgePadSide : (panelSize.width - badgePadSide - gw)

        glassView.frame = NSRect(x: glassX, y: glassY, width: gw, height: gh)
        glassView.layer?.cornerRadius = gh / 2.0
        glassView.maskImage = makeRoundedMaskImage(size: glassSize, cornerRadius: gh / 2.0)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        glassTintLayer.frame = NSRect(origin: .zero, size: glassSize)
        CATransaction.commit()

        let orbX = toRight ? 0.0 : (gw - orbDiameter)
        orbView.frame = NSRect(x: orbX, y: 0, width: orbDiameter, height: orbDiameter)

        let badgeX = toRight
            ? max(0, glassX + orbX - 4)
            : (glassX + orbX + orbDiameter - badgeSize + 4)
        emojiBadgeBg.frame = NSRect(
            x: badgeX,
            y: glassY + orbDiameter - badgeSize + 6,
            width: badgeSize,
            height: badgeSize
        )

        let wasActionsHidden = actionBar.isHidden
        let wasBubbleHidden = bubbleView.isHidden

        if showActions {
            let barX = toRight ? (orbDiameter + 4.0) : 10.0
            actionBar.frame = NSRect(x: barX, y: (gh - 30) / 2.0, width: 124, height: 30)
            actionBar.wantsLayer = true
            actionBar.isHidden = false
            bubbleView.isHidden = true
            if wasActionsHidden, let layer = actionBar.layer {
                layer.removeAllAnimations()
                layer.opacity = 1.0
                let slideDx: CGFloat = toRight ? -10.0 : 10.0
                let spring = CASpringAnimation(keyPath: "transform")
                spring.damping = 20.0
                spring.stiffness = 320.0
                spring.mass = 0.75
                spring.fromValue = CATransform3DMakeTranslation(slideDx, 0, 0)
                spring.toValue = CATransform3DIdentity
                spring.duration = spring.settlingDuration
                layer.add(spring, forKey: "actionsSpringIn")

                let fade = CABasicAnimation(keyPath: "opacity")
                fade.fromValue = 0.0
                fade.toValue = 1.0
                fade.duration = 0.16
                layer.add(fade, forKey: "actionsFadeIn")
            }
        } else if showBubble {
            actionBar.isHidden = true
            let bY = max(0, (panelSize.height - bubbleHeight) / 2.0)
            let bX = toRight ? (badgePadSide + orbDiameter + bubbleGap) : 0.0
            bubbleView.frame = NSRect(x: bX, y: bY, width: bubbleWidth, height: bubbleHeight)
            bubbleView.isHidden = false
            if wasBubbleHidden, let layer = bubbleView.layer {
                layer.removeAllAnimations()
                layer.opacity = 1.0
                layer.transform = CATransform3DIdentity
                let slideDx: CGFloat = toRight ? -18.0 : 18.0
                let spring = CASpringAnimation(keyPath: "transform")
                spring.damping = 20.0
                spring.stiffness = 300.0
                spring.mass = 0.80
                spring.fromValue = CATransform3DConcat(
                    CATransform3DMakeScale(0.92, 0.92, 1.0),
                    CATransform3DMakeTranslation(slideDx, 0, 0)
                )
                spring.toValue = CATransform3DIdentity
                spring.duration = spring.settlingDuration
                layer.add(spring, forKey: "bubbleSpringIn")

                let fade = CABasicAnimation(keyPath: "opacity")
                fade.fromValue = 0.0
                fade.toValue = 1.0
                fade.duration = 0.18
                layer.add(fade, forKey: "bubbleFadeIn")
            }
        } else {
            actionBar.isHidden = true
            bubbleView.isHidden = true
        }
    }

    private func refreshLayout(animated: Bool, glideOrigin: Bool = false) {
        collapseWork?.cancel()
        collapseWork = nil

        let (_, _, showActions, showBubble, _) = resolveLayout()
        let wasBubbleVisible = !bubbleView.isHidden

        // Smooth GPU slide-back & fade-out when closing bubble: NEVER shrink window mid-slide (zero orb jump!)
        if animated && !glideOrigin && wasBubbleVisible && !showBubble && !showActions,
           let bLayer = bubbleView.layer {
            let slideDx: CGFloat = expandToRight ? -16.0 : 16.0
            CATransaction.begin()
            CATransaction.setAnimationDuration(0.16)
            CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(name: .easeIn))
            bLayer.opacity = 0.0
            bLayer.transform = CATransform3DConcat(
                CATransform3DMakeScale(0.93, 0.93, 1.0),
                CATransform3DMakeTranslation(slideDx, 0, 0)
            )
            CATransaction.commit()

            let work = DispatchWorkItem { [weak self] in
                guard let self = self else { return }
                self.applyInstantPixelLockedLayout(glideOrigin: false)
            }
            collapseWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.16, execute: work)
            return
        }

        applyInstantPixelLockedLayout(glideOrigin: animated && glideOrigin)
    }

    private func applyInstantPixelLockedLayout(glideOrigin: Bool) {
        let (panelSize, glassSize, showActions, showBubble, toRight) = resolveLayout()
        expandToRight = toRight
        let orbLocal = orbLocalCenter(panelSize: panelSize, showBubble: showBubble, toRight: toRight)
        currentOrbLocalCenter = orbLocal
        let nextFrame = computeFrame(for: panelSize, orbLocal: orbLocal)

        if let bLayer = bubbleView.layer, !showBubble {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            bLayer.opacity = 1.0
            bLayer.transform = CATransform3DIdentity
            CATransaction.commit()
        }

        if glideOrigin && panel.frame.size == nextFrame.size {
            // Pure 60 FPS smooth origin glide (edge snap / reset position) with zero resize stutter!
            layoutSubviews(
                panelSize: panelSize,
                glassSize: glassSize,
                showActions: showActions,
                showBubble: showBubble,
                toRight: toRight
            )
            glidePanelOrigin(to: nextFrame.origin, duration: 0.24)
            return
        }

        // Instant transparent window frame update keeps Circle Orb 100% pixel-locked (0.0px jump!)
        stopGlide()
        isProgrammaticMove = true
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        panel.setFrame(nextFrame, display: false)
        layoutSubviews(
            panelSize: panelSize,
            glassSize: glassSize,
            showActions: showActions,
            showBubble: showBubble,
            toRight: toRight
        )
        CATransaction.commit()
        panel.displayIfNeeded()
        isProgrammaticMove = false
    }

    private func setupMenuBar() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        self.statusItem = item
        updateMenuBarIcon()

        let menu = NSMenu()

        let pttItem = NSMenuItem(title: "Talk Now (⌥Space)", action: #selector(onMenuPushToTalk), keyEquivalent: "")
        pttItem.target = self
        menu.addItem(pttItem)

        let dictateItem = NSMenuItem(title: "Dictate to Cursor (⌥D)", action: #selector(onMenuDictateToggle), keyEquivalent: "")
        dictateItem.target = self
        menu.addItem(dictateItem)

        let muteItem = NSMenuItem(title: "Mute Mic (⌥⇧M)", action: #selector(onMenuToggleMute), keyEquivalent: "")
        muteItem.target = self
        self.muteMenuItem = muteItem
        menu.addItem(muteItem)

        let speakerMuteItem = NSMenuItem(title: "Mute Perla Speaker", action: #selector(onMenuToggleSpeakerMute), keyEquivalent: "")
        speakerMuteItem.target = self
        self.speakerMuteMenuItem = speakerMuteItem
        menu.addItem(speakerMuteItem)

        let stopItem = NSMenuItem(title: "Stop Speaking (⌥⇧S)", action: #selector(onMenuStopNow), keyEquivalent: "")
        stopItem.target = self
        menu.addItem(stopItem)

        let screenItem = NSMenuItem(title: "Look at Screen", action: #selector(onMenuCaptureScreen), keyEquivalent: "")
        screenItem.target = self
        menu.addItem(screenItem)

        menu.addItem(NSMenuItem.separator())

        let voiceParent = NSMenuItem(title: "Voice", action: nil, keyEquivalent: "")
        let voiceMenu = NSMenu()
        for (label, voiceId) in voiceChoices {
            let vi = NSMenuItem(title: label, action: #selector(onMenuSelectVoice(_:)), keyEquivalent: "")
            vi.target = self
            vi.representedObject = voiceId
            vi.state = (voiceId == activeVoice) ? .on : .off
            voiceMenu.addItem(vi)
            voiceMenuItems[voiceId] = vi
        }
        voiceParent.submenu = voiceMenu
        menu.addItem(voiceParent)

        let themeParent = NSMenuItem(title: "Theme", action: nil, keyEquivalent: "")
        let themeMenu = NSMenu()
        for theme in HUDTheme.allCases {
            let ti = NSMenuItem(title: theme.displayName, action: #selector(onMenuSelectTheme(_:)), keyEquivalent: "")
            ti.target = self
            ti.representedObject = theme.rawValue
            ti.state = (theme == activeTheme) ? .on : .off
            themeMenu.addItem(ti)
            themeMenuItems[theme] = ti
        }
        themeParent.submenu = themeMenu
        menu.addItem(themeParent)

        let modeParent = NSMenuItem(title: "Mode", action: nil, keyEquivalent: "")
        let modeMenu = NSMenu()
        for (label, modeId) in modeChoices {
            let mi = NSMenuItem(title: label, action: #selector(onMenuSelectMode(_:)), keyEquivalent: "")
            mi.target = self
            mi.representedObject = modeId
            mi.state = (modeId == activeMode) ? .on : .off
            modeMenu.addItem(mi)
            modeMenuItems[modeId] = mi
        }
        modeParent.submenu = modeMenu
        menu.addItem(modeParent)

        let capItem = NSMenuItem(title: "Pop-Out Reply Bubble", action: #selector(onMenuToggleCaptions), keyEquivalent: "")
        capItem.target = self
        capItem.state = showBubbleEnabled ? .on : .off
        self.captionsMenuItem = capItem
        menu.addItem(capItem)

        let dryItem = NSMenuItem(title: "Desktop Dry-Run Mode", action: #selector(onMenuToggleDryRun), keyEquivalent: "")
        dryItem.target = self
        dryItem.state = isDryRun ? .on : .off
        self.dryRunMenuItem = dryItem
        menu.addItem(dryItem)

        let resetPosItem = NSMenuItem(title: "Reset Orb Position", action: #selector(onMenuResetPosition), keyEquivalent: "")
        resetPosItem.target = self
        menu.addItem(resetPosItem)

        menu.addItem(NSMenuItem.separator())

        let latItem = NSMenuItem(title: "Latency: waiting for turn...", action: nil, keyEquivalent: "")
        latItem.isEnabled = false
        self.latencyMenuItem = latItem
        menu.addItem(latItem)

        item.menu = menu
    }

    private func updateMenuBarIcon() {
        guard let button = statusItem?.button else { return }
        let symbolName = isMuted ? "mic.slash.fill" : "waveform.circle.fill"
        if let img = NSImage(systemSymbolName: symbolName, accessibilityDescription: "Perla") {
            img.isTemplate = true
            button.image = img
            button.title = ""
        } else {
            button.image = nil
            button.title = isMuted ? "P✕" : "P"
        }
        button.toolTip = isMuted ? "Perla (Muted — ⌥⇧M)" : "Perla Living Orb (⌥Space talk, ⌥⇧M mute)"
        muteMenuItem?.title = isMuted ? "Unmute Mic (⌥⇧M)" : "Mute Mic (⌥⇧M)"
    }

    private func registerGlobalHotKeys() {
        gHotKeyDelegate = self
        var eventSpecs = [
            EventTypeSpec(
                eventClass: OSType(kEventClassKeyboard),
                eventKind: UInt32(kEventHotKeyPressed)
            ),
            EventTypeSpec(
                eventClass: OSType(kEventClassKeyboard),
                eventKind: UInt32(kEventHotKeyReleased)
            ),
        ]
        InstallEventHandler(
            GetApplicationEventTarget(),
            hotKeyHandler,
            eventSpecs.count,
            &eventSpecs,
            nil,
            nil
        )

        let signature = OSType(0x50524C41) // 'PRLA'
        let bindings: [(UInt32, UInt32, UInt32)] = [
            (1, UInt32(kVK_ANSI_M), UInt32(optionKey | shiftKey)), // ⌥⇧M -> toggle_mute
            (2, UInt32(kVK_Space), UInt32(optionKey)),             // ⌥Space -> tap (auto-VAD) / hold (Hold-to-Talk)
            (3, UInt32(kVK_ANSI_S), UInt32(optionKey | shiftKey)), // ⌥⇧S -> stop_now
            (4, UInt32(kVK_ANSI_D), UInt32(optionKey)),            // ⌥D -> dictate_toggle
        ]
        for (id, keyCode, mods) in bindings {
            var ref: EventHotKeyRef?
            let hkID = EventHotKeyID(signature: signature, id: id)
            let err = RegisterEventHotKey(
                keyCode,
                mods,
                hkID,
                GetApplicationEventTarget(),
                0,
                &ref
            )
            if err == noErr, let validRef = ref {
                hotKeyRefs.append(validRef)
            }
        }
    }

    func handleOptionSpacePressed() {
        // Ignore macOS key-repeat while ⌥Space is already held, with stale-hold lockout recovery (>95s)
        let now = CACurrentMediaTime()
        if optionSpaceIsHeld {
            if (now - optionSpacePressedAt) <= 95.0 {
                return
            }
            optionSpaceIsHeld = false
        }
        optionSpaceIsHeld = true
        optionSpacePressedAt = now
        emitAction("ptt_hold_start")
    }

    func handleOptionSpaceReleased() {
        guard optionSpaceIsHeld else { return }
        optionSpaceIsHeld = false
        let heldDuration = CACurrentMediaTime() - optionSpacePressedAt
        if heldDuration >= holdToTalkMinDuration {
            emitAction("ptt_hold_end")
        } else {
            emitAction("ptt_hold_release_to_auto")
        }
    }

    @objc private func onMenuToggleMute() {
        collapseOrbHoverImmediately()
        emitAction("toggle_mute")
    }

    @objc private func onMenuToggleSpeakerMute() {
        collapseOrbHoverImmediately()
        emitAction("toggle_speaker_mute")
    }

    @objc private func onMenuPushToTalk() {
        collapseOrbHoverImmediately()
        emitAction("push_to_talk")
    }

    @objc private func onMenuDictateToggle() {
        collapseOrbHoverImmediately()
        emitAction("dictate_toggle")
    }

    @objc private func onMenuStopNow() {
        collapseOrbHoverImmediately()
        emitAction("stop_now")
    }

    @objc private func onMenuCaptureScreen() {
        collapseOrbHoverImmediately()
        emitAction("capture_screen")
    }

    @objc private func onMenuToggleDryRun() { emitAction("toggle_dry_run") }

    @objc private func onMenuToggleCaptions() {
        showBubbleEnabled = !showBubbleEnabled
        captionsMenuItem?.state = showBubbleEnabled ? .on : .off
        if !showBubbleEnabled {
            bubbleActive = false
            bubbleWaveView.configure(mode: .hidden, color: .white)
        }
        refreshLayout(animated: true)
    }

    @objc private func onMenuResetPosition() {
        orbAnchorCenter = nil
        saveOrbPosition()
        refreshLayout(animated: true, glideOrigin: true)
    }

    @objc private func onMenuSelectVoice(_ sender: NSMenuItem) {
        guard let voiceId = sender.representedObject as? String else { return }
        emitAction("set_voice", value: voiceId)
    }

    @objc private func onMenuSelectTheme(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let theme = HUDTheme(rawValue: raw) else { return }
        activeTheme = theme
        saveTheme()
        applyThemeAppearance()
        reapplyCurrentStateVisuals()
    }

    @objc private func onMenuSelectMode(_ sender: NSMenuItem) {
        guard let modeId = sender.representedObject as? String else { return }
        activeMode = modeId
        for (mid, item) in modeMenuItems {
            item.state = (mid == modeId) ? .on : .off
        }
        emitAction("set_mode", value: modeId)
    }

    func emitAction(_ action: String, value: String? = nil) {
        let payload: String
        if let v = value {
            payload = "{\"action\":\"\(action)\",\"value\":\"\(v)\"}\n"
        } else {
            payload = "{\"action\":\"\(action)\"}\n"
        }
        if let data = payload.data(using: .utf8) {
            FileHandle.standardOutput.write(data)
            fflush(stdout)
        }
    }

    private static let listeningPlaceholders: Set<String> = [
        "bolna shuru karo...",
        "bolna shuru karo",
        "sun rahi hoon...",
        "sun rahi hoon",
        "aage bolo ya 'go to sleep'",
        "listening...",
        "listening",
    ]

    private func isLiveListeningTranscript(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        return !Self.listeningPlaceholders.contains(trimmed.lowercased())
    }

    private func isActiveBubbleState() -> Bool {
        if currentState == "speaking" || currentState == "processing" || currentState == "screen" {
            return true
        }
        return (currentState == "listening" || currentState == "dictating") && isLiveListeningTranscript(bubbleBodyLabel.stringValue)
    }

    private func scheduleBubbleAutoTuck(after seconds: TimeInterval) {
        bubbleHideWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self = self else { return }
            if self.isBubbleHovered {
                return
            }
            if !self.isActiveBubbleState() {
                self.bubbleActive = false
                self.bubbleWaveView.configure(mode: .hidden, color: .white)
                self.refreshLayout(animated: true)
            }
        }
        bubbleHideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: work)
    }

    private func reapplyCurrentStateVisuals() {
        applyUpdate(
            HUDUpdate(
                state: currentState,
                title: nil,
                subtitle: lastSubtitle,
                backend: nil,
                level: nil,
                latency: nil,
                voice: nil,
                dry_run: nil,
                mode: nil,
                speaker_muted: nil
            )
        )
    }

    private func applyUpdate(_ u: HUDUpdate) {
        if let lvl = u.level, u.state == nil, u.title == nil, u.subtitle == nil {
            orbView.setLevel(lvl)
            bubbleWaveView.setLevel(lvl)
            return
        }
        if let lvl = u.level {
            orbView.setLevel(lvl)
            bubbleWaveView.setLevel(lvl)
        }
        if let lat = u.latency, !lat.isEmpty {
            latencyMenuItem?.title = "Latency: \(lat)"
        }
        if let v = u.voice, !v.isEmpty {
            activeVoice = v
            for (vid, item) in voiceMenuItems {
                item.state = (vid == v) ? .on : .off
            }
        }
        if let dr = u.dry_run {
            isDryRun = dr
            dryRunMenuItem?.state = dr ? .on : .off
        }
        if let m = u.mode, !m.isEmpty {
            activeMode = m.lowercased()
            for (mid, item) in modeMenuItems {
                item.state = (mid == activeMode) ? .on : .off
            }
        }
        if let sm = u.speaker_muted {
            isSpeakerMuted = sm
            updateSpeakerButtonIcon()
        }

        guard let rawState = u.state else { return }
        let state = rawState.lowercased()
        let prevState = currentState
        currentState = state
        isMuted = (state == "muted")
        updateMenuBarIcon()
        updateMuteButtonIcon()

        let (primary, secondary) = activeTheme.palette(for: state)
        let badgeEmoji: String?
        let alpha: CGFloat
        let activeGlow: Bool

        switch state {
        case "listening":
            badgeEmoji = "🎙️"
            alpha = 1.0
            activeGlow = true
        case "dictating":
            badgeEmoji = "✍️"
            alpha = 1.0
            activeGlow = true
        case "screen":
            badgeEmoji = "💻"
            alpha = 1.0
            activeGlow = true
        case "action":
            badgeEmoji = "⚡"
            alpha = 1.0
            activeGlow = true
        case "processing":
            badgeEmoji = "✨"
            alpha = 1.0
            activeGlow = true
        case "speaking":
            badgeEmoji = "🔊"
            alpha = 1.0
            activeGlow = true
        case "muted":
            badgeEmoji = "🔇"
            alpha = 0.82
            activeGlow = false
        case "error":
            badgeEmoji = "⚠️"
            alpha = 1.0
            activeGlow = false
        default:
            badgeEmoji = nil
            alpha = 0.84
            activeGlow = false
        }

        let sub = (u.subtitle ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !sub.isEmpty {
            lastSubtitle = sub
        }

        let wasBubbleActive = bubbleActive
        if state == "speaking" && !sub.isEmpty {
            bubbleHideWork?.cancel()
            lastHeaderText = "Perla"
            bubbleHeaderLabel.stringValue = lastHeaderText
            bubbleHeaderLabel.textColor = primary
            bubbleView.layer?.borderColor = primary.withAlphaComponent(isBubbleHovered ? 0.88 : 0.55).cgColor
            bubbleBodyLabel.stringValue = sub
            bubbleWaveView.configure(mode: .bars, color: primary)
            bubbleActive = true
        } else if state == "listening" && isLiveListeningTranscript(sub) {
            bubbleHideWork?.cancel()
            lastHeaderText = "Perla · Listening"
            bubbleHeaderLabel.stringValue = lastHeaderText
            bubbleHeaderLabel.textColor = primary
            bubbleView.layer?.borderColor = primary.withAlphaComponent(isBubbleHovered ? 0.88 : 0.55).cgColor
            bubbleBodyLabel.stringValue = sub
            bubbleWaveView.configure(mode: .bars, color: primary)
            bubbleActive = true
        } else if state == "dictating" && isLiveListeningTranscript(sub) {
            bubbleHideWork?.cancel()
            lastHeaderText = "Perla · Dictating"
            bubbleHeaderLabel.stringValue = lastHeaderText
            bubbleHeaderLabel.textColor = primary
            bubbleView.layer?.borderColor = primary.withAlphaComponent(isBubbleHovered ? 0.88 : 0.55).cgColor
            bubbleBodyLabel.stringValue = sub
            bubbleWaveView.configure(mode: .bars, color: primary)
            bubbleActive = true
        } else if state == "processing" && !sub.isEmpty {
            bubbleHideWork?.cancel()
            lastHeaderText = "Perla · Thinking"
            bubbleHeaderLabel.stringValue = lastHeaderText
            bubbleHeaderLabel.textColor = primary
            bubbleView.layer?.borderColor = primary.withAlphaComponent(isBubbleHovered ? 0.88 : 0.55).cgColor
            bubbleBodyLabel.stringValue = sub
            bubbleWaveView.configure(mode: .dots, color: primary)
            bubbleActive = true
        } else if state == "screen" && !sub.isEmpty {
            bubbleHideWork?.cancel()
            let titleText = (u.title ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            lastHeaderText = titleText.isEmpty ? "Perla · Screen" : titleText
            bubbleHeaderLabel.stringValue = lastHeaderText
            bubbleHeaderLabel.textColor = primary
            bubbleView.layer?.borderColor = primary.withAlphaComponent(isBubbleHovered ? 0.88 : 0.55).cgColor
            bubbleBodyLabel.stringValue = sub
            bubbleWaveView.configure(mode: .dots, color: primary)
            bubbleActive = true
        } else if (state == "action" || state == "error") && !sub.isEmpty {
            lastHeaderText = u.title ?? "Perla"
            bubbleHeaderLabel.stringValue = lastHeaderText
            bubbleHeaderLabel.textColor = primary
            bubbleView.layer?.borderColor = primary.withAlphaComponent(isBubbleHovered ? 0.88 : 0.55).cgColor
            bubbleBodyLabel.stringValue = sub
            bubbleWaveView.configure(mode: .hidden, color: primary)
            bubbleActive = true
            scheduleBubbleAutoTuck(after: 2.8)
        } else if (prevState == "speaking" || prevState == "processing" || prevState == "screen" || prevState == "listening" || prevState == "dictating") && bubbleActive {
            bubbleWaveView.configure(mode: .hidden, color: primary)
            scheduleBubbleAutoTuck(after: (prevState == "listening" || prevState == "dictating") ? 0.9 : 2.5)
        } else if state == "muted" {
            bubbleHideWork?.cancel()
            bubbleWaveView.configure(mode: .hidden, color: primary)
            bubbleActive = false
        }

        let liveCaptionTextOnly = (
            ((prevState == "listening" && state == "listening") || (prevState == "dictating" && state == "dictating"))
            && wasBubbleActive
            && bubbleActive
            && !bubbleView.isHidden
        )
        if liveCaptionTextOnly {
            return
        }

        let orbAnimState = (state == "screen" || state == "action") ? "processing" : state
        orbView.setState(orbAnimState, primary: primary, secondary: secondary)
        if let emoji = badgeEmoji {
            emojiLabel.stringValue = emoji
            emojiBadgeBg.isHidden = false
            emojiBadgeBg.layer?.borderColor = primary.withAlphaComponent(0.75).cgColor
        } else {
            emojiBadgeBg.isHidden = true
        }

        if state == "speaking" {
            glassView.toolTip = "Click to Stop · Drag to Move"
        } else if state == "dictating" {
            glassView.toolTip = "Click to Finish Dictation (⌥D) · Drag to Move"
        } else if state == "muted" {
            glassView.toolTip = "Click to Unmute · Drag to Move"
        } else {
            glassView.toolTip = "Click to Talk · Drag to Move"
        }

        glassView.layer?.borderColor = primary.withAlphaComponent(activeGlow ? 0.82 : 0.30).cgColor
        panel.animator().alphaValue = alpha
        refreshLayout(animated: true)
    }

    private func startStdinReader() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let decoder = JSONDecoder()
            while let line = readLine(strippingNewline: true) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                if let data = trimmed.data(using: .utf8),
                   let update = try? decoder.decode(HUDUpdate.self, from: data) {
                    DispatchQueue.main.async {
                        self?.applyUpdate(update)
                    }
                }
            }
            DispatchQueue.main.async {
                NSApp.terminate(nil)
            }
        }
    }
}

let args = CommandLine.arguments
var pos = "top-right"
if let idx = args.firstIndex(of: "--position"), idx + 1 < args.count {
    pos = args[idx + 1]
}
var themeOverride: HUDTheme? = nil
if let idx = args.firstIndex(of: "--theme"), idx + 1 < args.count {
    themeOverride = HUDTheme(rawValue: args[idx + 1].lowercased())
}
let ephemeralMode = args.contains("--ephemeral")

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let delegate = HUDAppDelegate(position: pos, themeOverride: themeOverride, ephemeral: ephemeralMode)
app.delegate = delegate
app.run()
