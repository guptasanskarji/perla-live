import AppKit
import Carbon
import Foundation
import QuartzCore

// MARK: - Stdin JSON IPC Protocol

private struct QuizFeedback: Decodable {
    let selected: Int?
    let correct: Bool?
    let text: String?
}

private struct QuizPayload: Decodable {
    let question: String?
    let options: [String]?
    let feedback: QuizFeedback?
}

private struct PointerStep: Decodable {
    let x: Double
    let y: Double
    let badge: String?
    let label: String?
    let duration: Double?
    let style: String?
    let glide: Double?
}

private struct AnnotationPayload: Decodable {
    let type: String?
    let from: [Double]?
    let to: [Double]?
    let label: String?
    let animated: Bool?
    let x: Double?
    let y: Double?
    let color: String?
    let number: Int?
    let text: String?
    let kind: String?
    let w: Double?
    let h: Double?
    let prompt: String?
    let revealed: Bool?
    let countdown_s: Double?
}

private struct PointerCommand: Decodable {
    let cmd: String
    let x: Double?
    let y: Double?
    let badge: String?
    let label: String?
    let duration: Double?
    let style: String?
    let glide: Double?
    let steps: [PointerStep]?

    // V2 Interactive Tutor fields (all optional for 100% backward compatibility)
    let interactive: Bool?
    let step_id: String?
    let step_index: Int?
    let total_steps: Int?
    let box: [Double]?
    let dim_backdrop: Double?
    let speaking: Bool?
    let paused: Bool?
    let explain_depth: Int?
    let max_explain_depth: Int?
    let explain_btn_title: String?
    let allow_dynamic_explain: Bool?
    let has_prev: Bool?
    let has_next: Bool?
    let auto_advance_s: Double?
    let show_ask: Bool?
    let quiz: QuizPayload?

    // V3 Live Annotations, Doubt Mode & Feynman Check-In fields
    let annotations: [AnnotationPayload]?
    let doubt_mode: Bool?
    let feynman_mode: Bool?
    let feynman_remaining_s: Double?
    let audio_level: Double?
    let highlight_phrase: String?

    // Presence flags so `update_pill` / `point` can distinguish explicit null vs omitted
    let quizPresent: Bool
    let boxPresent: Bool
    let annotationsPresent: Bool

    private enum CodingKeys: String, CodingKey {
        case cmd, x, y, badge, label, duration, style, glide, steps
        case interactive, step_id, step_index, total_steps
        case box, dim_backdrop, speaking, paused
        case explain_depth, max_explain_depth, explain_btn_title, allow_dynamic_explain
        case has_prev, has_next, auto_advance_s, show_ask, quiz
        case annotations, doubt_mode, feynman_mode, feynman_remaining_s, audio_level, highlight_phrase
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        cmd = try c.decode(String.self, forKey: .cmd)
        x = try c.decodeIfPresent(Double.self, forKey: .x)
        y = try c.decodeIfPresent(Double.self, forKey: .y)
        badge = try c.decodeIfPresent(String.self, forKey: .badge)
        label = try c.decodeIfPresent(String.self, forKey: .label)
        duration = try c.decodeIfPresent(Double.self, forKey: .duration)
        style = try c.decodeIfPresent(String.self, forKey: .style)
        glide = try c.decodeIfPresent(Double.self, forKey: .glide)
        steps = try c.decodeIfPresent([PointerStep].self, forKey: .steps)

        interactive = try c.decodeIfPresent(Bool.self, forKey: .interactive)
        step_id = try c.decodeIfPresent(String.self, forKey: .step_id)
        step_index = try c.decodeIfPresent(Int.self, forKey: .step_index)
        total_steps = try c.decodeIfPresent(Int.self, forKey: .total_steps)
        box = try c.decodeIfPresent([Double].self, forKey: .box)
        dim_backdrop = try c.decodeIfPresent(Double.self, forKey: .dim_backdrop)
        speaking = try c.decodeIfPresent(Bool.self, forKey: .speaking)
        paused = try c.decodeIfPresent(Bool.self, forKey: .paused)
        explain_depth = try c.decodeIfPresent(Int.self, forKey: .explain_depth)
        max_explain_depth = try c.decodeIfPresent(Int.self, forKey: .max_explain_depth)
        explain_btn_title = try c.decodeIfPresent(String.self, forKey: .explain_btn_title)
        allow_dynamic_explain = try c.decodeIfPresent(Bool.self, forKey: .allow_dynamic_explain)
        has_prev = try c.decodeIfPresent(Bool.self, forKey: .has_prev)
        has_next = try c.decodeIfPresent(Bool.self, forKey: .has_next)
        auto_advance_s = try c.decodeIfPresent(Double.self, forKey: .auto_advance_s)
        show_ask = try c.decodeIfPresent(Bool.self, forKey: .show_ask)
        quiz = try c.decodeIfPresent(QuizPayload.self, forKey: .quiz)

        annotations = try c.decodeIfPresent([AnnotationPayload].self, forKey: .annotations)
        doubt_mode = try c.decodeIfPresent(Bool.self, forKey: .doubt_mode)
        feynman_mode = try c.decodeIfPresent(Bool.self, forKey: .feynman_mode)
        feynman_remaining_s = try c.decodeIfPresent(Double.self, forKey: .feynman_remaining_s)
        audio_level = try c.decodeIfPresent(Double.self, forKey: .audio_level)
        highlight_phrase = try c.decodeIfPresent(String.self, forKey: .highlight_phrase)

        quizPresent = c.contains(.quiz)
        boxPresent = c.contains(.box)
        annotationsPresent = c.contains(.annotations)
    }
}

// MARK: - NDJSON Stdout Emitter

private func emitJSON(_ dict: [String: Any]) {
    guard JSONSerialization.isValidJSONObject(dict),
          let data = try? JSONSerialization.data(withJSONObject: dict, options: []),
          var str = String(data: data, encoding: .utf8) else {
        return
    }
    str.append("\n")
    if let out = str.data(using: .utf8) {
        try? FileHandle.standardOutput.write(contentsOf: out)
        fflush(stdout)
    }
}

// MARK: - Visual Styles

private enum PointerStyle: String {
    case teach = "teach"
    case spotlight = "spotlight"
    case pilot = "pilot"
    case doubt = "doubt"

    init(raw: String?) {
        switch (raw ?? "teach").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "pilot":
            self = .pilot
        case "spotlight":
            self = .spotlight
        case "doubt":
            self = .doubt
        default:
            self = .teach
        }
    }

    var isPilot: Bool { self == .pilot }
    var isDoubt: Bool { self == .doubt }

    var defaultBadge: String {
        switch self {
        case .pilot:
            return "PERLA · PILOT MODE"
        case .doubt:
            return "DOUBT MODE · LISTENING"
        case .teach, .spotlight:
            return "PERLA · TEACH MODE"
        }
    }

    var modeTag: String {
        switch self {
        case .pilot:
            return "PILOT MODE"
        case .doubt:
            return "DOUBT MODE"
        case .teach, .spotlight:
            return "TEACH MODE"
        }
    }

    func ringColor(alpha: CGFloat) -> NSColor {
        switch self {
        case .pilot:
            // Warm Coral / Amber (#FF8A3D)
            return NSColor(calibratedRed: 1.0, green: 0.54, blue: 0.24, alpha: alpha)
        case .doubt:
            // Warm Amber Halo (#FAB82E)
            return NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: alpha)
        case .teach, .spotlight:
            // Pearl-Cyan (#38DBFF)
            return NSColor(calibratedRed: 0.22, green: 0.86, blue: 1.0, alpha: alpha)
        }
    }

    var haloColor: NSColor {
        isDoubt ? ringColor(alpha: 0.28) : ringColor(alpha: 0.22)
    }

    var dotColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 1.0, green: 0.72, blue: 0.44, alpha: 0.95)
        case .doubt:
            return NSColor(calibratedRed: 1.0, green: 0.84, blue: 0.34, alpha: 0.98)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.35, green: 0.94, blue: 1.0, alpha: 0.95)
        }
    }

    var arrowFillColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 1.0, green: 0.54, blue: 0.24, alpha: 1.0)
        case .doubt:
            return NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 1.0)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.20, green: 0.86, blue: 1.0, alpha: 1.0)
        }
    }

    var arrowGlowColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 1.0, green: 0.48, blue: 0.16, alpha: 0.95)
        case .doubt:
            return NSColor(calibratedRed: 0.98, green: 0.66, blue: 0.12, alpha: 0.95)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.15, green: 0.82, blue: 1.0, alpha: 0.95)
        }
    }

    var pillFillColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 0.11, green: 0.08, blue: 0.06, alpha: 0.92)
        case .doubt:
            return NSColor(calibratedRed: 0.13, green: 0.10, blue: 0.04, alpha: 0.93)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.06, green: 0.09, blue: 0.14, alpha: 0.92)
        }
    }

    var cardTintColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 0.10, green: 0.06, blue: 0.04, alpha: 0.44)
        case .doubt:
            return NSColor(calibratedRed: 0.12, green: 0.08, blue: 0.02, alpha: 0.46)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.04, green: 0.07, blue: 0.13, alpha: 0.44)
        }
    }

    var pillBorderColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 1.0, green: 0.56, blue: 0.26, alpha: 0.88)
        case .doubt:
            return NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 0.92)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.25, green: 0.86, blue: 1.0, alpha: 0.85)
        }
    }

    var badgeTextColor: NSColor {
        switch self {
        case .pilot:
            return NSColor(calibratedRed: 1.0, green: 0.72, blue: 0.42, alpha: 1.0)
        case .doubt:
            return NSColor(calibratedRed: 1.0, green: 0.82, blue: 0.34, alpha: 1.0)
        case .teach, .spotlight:
            return NSColor(calibratedRed: 0.35, green: 0.92, blue: 1.0, alpha: 1.0)
        }
    }
}

// MARK: - Live Annotations V3 Models & Color Helpers

private func annotationColor(named raw: String?, fallback: NSColor = NSColor(calibratedRed: 0.22, green: 0.86, blue: 1.0, alpha: 1.0)) -> NSColor {
    switch (raw ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "amber":
        return NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 1.0)
    case "red":
        return NSColor(calibratedRed: 1.0, green: 0.34, blue: 0.36, alpha: 1.0)
    case "cyan":
        return NSColor(calibratedRed: 0.22, green: 0.86, blue: 1.0, alpha: 1.0)
    case "green":
        return NSColor(calibratedRed: 0.22, green: 0.90, blue: 0.56, alpha: 1.0)
    case "violet":
        return NSColor(calibratedRed: 0.68, green: 0.48, blue: 1.0, alpha: 1.0)
    default:
        return fallback
    }
}

private enum LiveAnnotationKind {
    case connector(from: CGPoint, to: CGPoint, label: String, color: NSColor, animated: Bool)
    case badgePin(pos: CGPoint, number: Int, text: String, color: NSColor)
    case stamp(pos: CGPoint, kind: String, text: String)
    case occlusion(pos: CGPoint, size: CGSize, prompt: String, revealed: Bool, countdownTotal: Double)
}

private struct LiveAnnotationState {
    let key: String
    var kind: LiveAnnotationKind
    var addedAt: CFTimeInterval
    var veilAlpha: CGFloat
    var countdownRemaining: Double
    var countdownTotal: Double
}

// MARK: - Helper: Rounded Mask Image (Eliminates NSVisualEffectView Square Corners)

private func makeRoundedMaskImage(size: NSSize, cornerRadius: CGFloat) -> NSImage {
    let safeSize = NSSize(width: max(2.0, size.width), height: max(2.0, size.height))
    let img = NSImage(size: safeSize)
    img.lockFocus()
    NSColor.clear.set()
    NSRect(origin: .zero, size: safeSize).fill()
    let path = NSBezierPath(
        roundedRect: NSRect(origin: .zero, size: safeSize),
        xRadius: cornerRadius,
        yRadius: cornerRadius
    )
    NSColor.black.setFill()
    path.fill()
    img.unlockFocus()
    return img
}

private func parseBoxSize(_ raw: [Double]?) -> CGSize? {
    guard let arr = raw, arr.count >= 2 else { return nil }
    let w = arr[0]
    let h = arr[1]
    guard w.isFinite, h.isFinite, w > 2.0, h > 2.0 else { return nil }
    return CGSize(width: min(w, 4096.0), height: min(h, 4096.0))
}

private func clampDimBackdrop(_ raw: Double?) -> CGFloat {
    guard let v = raw, v.isFinite else { return 0.0 }
    return CGFloat(min(max(0.0, v), 0.55))
}

// MARK: - Window A: Full-Screen Click-Through Glowing Pointer, Box & Spotlight Canvas

private final class PerlaPointerOverlayView: NSView {
    private(set) var currentPos: CGPoint = CGPoint(x: 420, y: 420)
    private var startPos: CGPoint = CGPoint(x: 420, y: 420)
    private var targetPos: CGPoint = CGPoint(x: 420, y: 420)
    private var animStart: CFTimeInterval = CACurrentMediaTime()
    private var animDuration: CFTimeInterval = 0.65
    private var badgeText: String = ""
    private var labelText: String = ""
    private var style: PointerStyle = .teach
    private var interactiveMode: Bool = false
    private var highlightBoxSize: CGSize? = nil
    private var dimBackdropAlpha: CGFloat = 0.0
    private var pulsePhase: CGFloat = 0.0
    private var dashPhase: CGFloat = 0.0
    private var lastTickTime: CFTimeInterval = CACurrentMediaTime()
    private var annotations: [LiveAnnotationState] = []
    private var alphaLevel: CGFloat = 0.0
    private var targetAlpha: CGFloat = 0.0
    private var isHiding: Bool = false
    private var hasPointerTarget: Bool = false

    override var isFlipped: Bool { true } // Top-left origin matches CGWindow coordinates

    func setCurrentPos(_ pos: CGPoint) {
        currentPos = pos
        startPos = pos
        targetPos = pos
    }

    func setStyle(_ newStyle: PointerStyle) {
        style = newStyle
        needsDisplay = true
    }

    func clearAnnotations() {
        if !annotations.isEmpty {
            annotations.removeAll()
            needsDisplay = true
        }
    }

    func setAnnotations(_ payloads: [AnnotationPayload], screenCGOrigin: CGPoint) {
        let now = CACurrentMediaTime()
        var existingByKey: [String: LiveAnnotationState] = [:]
        for ann in annotations {
            existingByKey[ann.key] = ann
        }

        var nextList: [LiveAnnotationState] = []
        nextList.reserveCapacity(min(16, payloads.count))

        for raw in payloads {
            if nextList.count >= 16 { break }
            let kindName = (raw.type ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

            switch kindName {
            case "connector":
                guard let fromArr = raw.from, fromArr.count >= 2,
                      let toArr = raw.to, toArr.count >= 2,
                      fromArr[0].isFinite, fromArr[1].isFinite,
                      toArr[0].isFinite, toArr[1].isFinite else {
                    continue
                }
                let fromPt = CGPoint(x: CGFloat(fromArr[0]) - screenCGOrigin.x, y: CGFloat(fromArr[1]) - screenCGOrigin.y)
                let toPt = CGPoint(x: CGFloat(toArr[0]) - screenCGOrigin.x, y: CGFloat(toArr[1]) - screenCGOrigin.y)
                let lbl = (raw.label ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let col = annotationColor(named: raw.color, fallback: NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 1.0))
                let anim = raw.animated ?? true
                let key = "connector:\(Int(fromArr[0].rounded())),\(Int(fromArr[1].rounded()))->\(Int(toArr[0].rounded())),\(Int(toArr[1].rounded())):\(lbl)"
                let prev = existingByKey[key]
                nextList.append(
                    LiveAnnotationState(
                        key: key,
                        kind: .connector(from: fromPt, to: toPt, label: lbl, color: col, animated: anim),
                        addedAt: prev?.addedAt ?? now,
                        veilAlpha: 1.0,
                        countdownRemaining: 0.0,
                        countdownTotal: 0.0
                    )
                )

            case "badge_pin":
                guard let rx = raw.x, let ry = raw.y, rx.isFinite, ry.isFinite else { continue }
                let pos = CGPoint(x: CGFloat(rx) - screenCGOrigin.x, y: CGFloat(ry) - screenCGOrigin.y)
                let num = max(1, min(99, raw.number ?? 1))
                let txt = (raw.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let col = annotationColor(named: raw.color, fallback: NSColor(calibratedRed: 0.22, green: 0.86, blue: 1.0, alpha: 1.0))
                let key = "badge_pin:\(num):\(Int(rx.rounded())),\(Int(ry.rounded()))"
                let prev = existingByKey[key]
                nextList.append(
                    LiveAnnotationState(
                        key: key,
                        kind: .badgePin(pos: pos, number: num, text: txt, color: col),
                        addedAt: prev?.addedAt ?? now,
                        veilAlpha: 1.0,
                        countdownRemaining: 0.0,
                        countdownTotal: 0.0
                    )
                )

            case "stamp":
                guard let rx = raw.x, let ry = raw.y, rx.isFinite, ry.isFinite else { continue }
                let pos = CGPoint(x: CGFloat(rx) - screenCGOrigin.x, y: CGFloat(ry) - screenCGOrigin.y)
                let sk = (raw.kind ?? "green_flag").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let txt = (raw.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let key = "stamp:\(sk):\(Int(rx.rounded())),\(Int(ry.rounded())):\(txt)"
                let prev = existingByKey[key]
                nextList.append(
                    LiveAnnotationState(
                        key: key,
                        kind: .stamp(pos: pos, kind: sk, text: txt),
                        addedAt: prev?.addedAt ?? now,
                        veilAlpha: 1.0,
                        countdownRemaining: 0.0,
                        countdownTotal: 0.0
                    )
                )

            case "occlusion":
                guard let rx = raw.x, let ry = raw.y,
                      let rw = raw.w, let rh = raw.h,
                      rx.isFinite, ry.isFinite, rw.isFinite, rh.isFinite,
                      rw > 0.0, rh > 0.0 else {
                    continue
                }
                let pos = CGPoint(x: CGFloat(rx) - screenCGOrigin.x, y: CGFloat(ry) - screenCGOrigin.y)
                let size = CGSize(width: CGFloat(min(max(16.0, rw), 2048.0)), height: CGFloat(min(max(16.0, rh), 2048.0)))
                let prompt = (raw.prompt ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let revealed = raw.revealed ?? false
                let cdRaw = raw.countdown_s ?? 0.0
                let cdTotal = (cdRaw.isFinite && cdRaw > 0.0) ? min(cdRaw, 120.0) : 0.0
                let key = "occlusion:\(Int(rx.rounded())),\(Int(ry.rounded())):\(Int(rw.rounded()))x\(Int(rh.rounded()))"
                let prev = existingByKey[key]
                let initialAlpha: CGFloat
                let initialCountdownRem: Double
                let initialCountdownTotal: Double
                if let existing = prev {
                    initialAlpha = existing.veilAlpha
                    if !revealed && cdTotal > 0.0 && abs(cdTotal - existing.countdownTotal) > 0.25 {
                        initialCountdownRem = cdTotal
                        initialCountdownTotal = cdTotal
                    } else {
                        initialCountdownRem = existing.countdownRemaining
                        initialCountdownTotal = existing.countdownTotal > 0.0 ? existing.countdownTotal : cdTotal
                    }
                } else {
                    initialAlpha = revealed ? 0.0 : 1.0
                    initialCountdownRem = cdTotal
                    initialCountdownTotal = cdTotal
                }
                nextList.append(
                    LiveAnnotationState(
                        key: key,
                        kind: .occlusion(pos: pos, size: size, prompt: prompt, revealed: revealed, countdownTotal: initialCountdownTotal),
                        addedAt: prev?.addedAt ?? now,
                        veilAlpha: initialAlpha,
                        countdownRemaining: initialCountdownRem,
                        countdownTotal: initialCountdownTotal
                    )
                )

            default:
                continue
            }
        }

        annotations = nextList
        needsDisplay = true
    }

    func showAnnotationsOnly() {
        isHiding = false
        targetAlpha = 1.0
        needsDisplay = true
    }

    func resetPointerTarget() {
        hasPointerTarget = false
    }

    func moveTo(
        localPos: CGPoint,
        badge: String,
        label: String,
        style: PointerStyle,
        glide: CFTimeInterval,
        wasHidden: Bool,
        interactive: Bool,
        boxSize: CGSize?,
        dimBackdrop: CGFloat
    ) {
        if wasHidden {
            // Subtle graceful approach from slightly below-right when appearing fresh
            let entryX = min(max(8.0, localPos.x + 48.0), max(8.0, bounds.width - 8.0))
            let entryY = min(max(8.0, localPos.y + 36.0), max(8.0, bounds.height - 8.0))
            startPos = CGPoint(x: entryX, y: entryY)
            currentPos = startPos
            alphaLevel = 0.0
        } else {
            startPos = currentPos
        }

        targetPos = localPos
        animStart = CACurrentMediaTime()
        animDuration = max(0.05, min(3.0, glide))
        badgeText = badge
        labelText = label
        self.style = style
        self.interactiveMode = interactive
        self.highlightBoxSize = boxSize
        self.dimBackdropAlpha = dimBackdrop
        hasPointerTarget = true
        isHiding = false
        targetAlpha = 1.0
        needsDisplay = true
    }

    func beginHide() {
        isHiding = true
        targetAlpha = 0.0
    }

    /// Advances animation one frame. Returns `true` when fade-out has finished and the window can be hidden.
    func tick() -> Bool {
        let now = CACurrentMediaTime()
        let dt = min(0.1, max(0.0, now - lastTickTime))
        lastTickTime = now

        let rawT = min(1.0, max(0.0, (now - animStart) / max(animDuration, 0.001)))
        // Smooth cubic ease-in-out
        let t: CGFloat = rawT < 0.5
            ? CGFloat(4.0 * rawT * rawT * rawT)
            : CGFloat(1.0 - pow(-2.0 * rawT + 2.0, 3.0) / 2.0)

        currentPos = CGPoint(
            x: startPos.x + (targetPos.x - startPos.x) * t,
            y: startPos.y + (targetPos.y - startPos.y) * t
        )
        pulsePhase = (pulsePhase + 0.035).truncatingRemainder(dividingBy: 1.0)
        dashPhase = (dashPhase + CGFloat(dt) * 48.0).truncatingRemainder(dividingBy: 15.0)

        // Advance per-annotation timers (occlusion countdown + smooth ~0.35s reveal fade-out)
        if !annotations.isEmpty {
            let fadeStep = CGFloat(dt / 0.35)
            for idx in 0..<annotations.count {
                if case .occlusion(_, _, _, let revealed, _) = annotations[idx].kind {
                    if revealed {
                        if annotations[idx].veilAlpha > 0.0 {
                            annotations[idx].veilAlpha = max(0.0, annotations[idx].veilAlpha - fadeStep)
                        }
                    } else {
                        if annotations[idx].veilAlpha < 1.0 {
                            annotations[idx].veilAlpha = min(1.0, annotations[idx].veilAlpha + fadeStep)
                        }
                        if annotations[idx].countdownTotal > 0.0 && annotations[idx].countdownRemaining > 0.0 {
                            annotations[idx].countdownRemaining = max(0.0, annotations[idx].countdownRemaining - dt)
                        }
                    }
                }
            }
        }

        if alphaLevel < targetAlpha {
            alphaLevel = min(targetAlpha, alphaLevel + 0.14)
        } else if alphaLevel > targetAlpha {
            alphaLevel = max(targetAlpha, alphaLevel - 0.10)
        }

        needsDisplay = true
        if isHiding && alphaLevel <= 0.01 {
            alphaLevel = 0.0
            isHiding = false
            annotations.removeAll()
            return true
        }
        return false
    }

    // MARK: - Live Annotations V3 Drawing (100% Click-Through CGContext)

    private func drawAnnotations(in ctx: CGContext, now: CFTimeInterval) {
        guard !annotations.isEmpty else { return }
        for ann in annotations {
            switch ann.kind {
            case .occlusion(let pos, let size, let prompt, _, _):
                drawOcclusion(in: ctx, pos: pos, size: size, prompt: prompt, state: ann)
            case .connector(let from, let to, let label, let color, let animated):
                drawConnector(in: ctx, from: from, to: to, label: label, color: color, animated: animated)
            case .badgePin(let pos, let number, let text, let color):
                drawBadgePin(in: ctx, pos: pos, number: number, text: text, color: color)
            case .stamp(let pos, let kind, let text):
                drawStamp(in: ctx, pos: pos, kind: kind, text: text, addedAt: ann.addedAt, now: now)
            }
        }
    }

    private func drawOcclusion(in ctx: CGContext, pos: CGPoint, size: CGSize, prompt: String, state: LiveAnnotationState) {
        guard state.veilAlpha > 0.008 else { return }
        let rect = CGRect(
            x: pos.x - size.width / 2.0,
            y: pos.y - size.height / 2.0,
            width: size.width,
            height: size.height
        )
        let cr = min(10.0, min(rect.width, rect.height) / 3.5)
        let path = CGPath(roundedRect: rect, cornerWidth: cr, cornerHeight: cr, transform: nil)
        let accent = NSColor(calibratedRed: 0.28, green: 0.88, blue: 1.0, alpha: 1.0)
        let breathe = 0.5 + 0.5 * sin(pulsePhase * .pi * 2.0)

        ctx.saveGState()
        ctx.setAlpha(alphaLevel * state.veilAlpha)

        // Opaque-dark frosted glass veil
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: 4), blur: 14.0, color: NSColor.black.withAlphaComponent(0.55).cgColor)
        ctx.addPath(path)
        ctx.setFillColor(NSColor(calibratedRed: 0.06, green: 0.08, blue: 0.13, alpha: 0.95).cgColor)
        ctx.fillPath()
        ctx.restoreGState()

        // Subtle frosted glass sheen & diagonal glaze clipped inside veil
        ctx.saveGState()
        ctx.addPath(path)
        ctx.clip()
        let sheenRect = CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: rect.height * 0.45)
        ctx.setFillColor(NSColor.white.withAlphaComponent(0.06).cgColor)
        ctx.fill(sheenRect)

        // Animated thin countdown progress bar along bottom edge
        if state.countdownTotal > 0.0 {
            let frac = CGFloat(min(1.0, max(0.0, state.countdownRemaining / state.countdownTotal)))
            let barH: CGFloat = 3.0
            let barY = rect.maxY - barH
            ctx.setFillColor(NSColor.white.withAlphaComponent(0.12).cgColor)
            ctx.fill(CGRect(x: rect.minX, y: barY, width: rect.width, height: barH))
            ctx.setFillColor(accent.withAlphaComponent(0.95).cgColor)
            ctx.fill(CGRect(x: rect.minX, y: barY, width: rect.width * frac, height: barH))
        }
        ctx.restoreGState()

        // Glowing border
        ctx.saveGState()
        ctx.setShadow(offset: .zero, blur: 10.0, color: accent.withAlphaComponent(0.75).cgColor)
        ctx.addPath(path)
        ctx.setStrokeColor(accent.withAlphaComponent(0.72 + 0.24 * breathe).cgColor)
        ctx.setLineWidth(1.8)
        ctx.strokePath()
        ctx.restoreGState()

        // Crisp prompt text centered inside veil
        if !prompt.isEmpty {
            let para = NSMutableParagraphStyle()
            para.alignment = .center
            para.lineBreakMode = .byTruncatingTail
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: min(12.5, max(10.0, rect.height * 0.36)), weight: .bold),
                .foregroundColor: NSColor.white.withAlphaComponent(0.96),
                .paragraphStyle: para,
            ]
            let ns = prompt as NSString
            let textSize = ns.boundingRect(
                with: NSSize(width: max(20.0, rect.width - 12.0), height: max(14.0, rect.height - 6.0)),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: attrs
            )
            let drawRect = NSRect(
                x: rect.minX + 6.0,
                y: rect.midY - ceil(textSize.height) / 2.0 - (state.countdownTotal > 0.0 ? 1.5 : 0.0),
                width: max(8.0, rect.width - 12.0),
                height: ceil(textSize.height) + 2.0
            )
            ns.draw(with: drawRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrs)
        }

        ctx.restoreGState()
    }

    private func drawConnector(in ctx: CGContext, from: CGPoint, to: CGPoint, label: String, color: NSColor, animated: Bool) {
        let dx = to.x - from.x
        let dy = to.y - from.y
        let dist = hypot(dx, dy)
        guard dist > 4.0 else { return }

        let mid = CGPoint(x: (from.x + to.x) * 0.5, y: (from.y + to.y) * 0.5)
        var nx = -dy / dist
        var ny = dx / dist
        // Prefer graceful upward arch when roughly horizontal
        if ny > 0.25 {
            nx = -nx
            ny = -ny
        }
        let bend = min(68.0, max(18.0, dist * 0.18))
        let ctrl = CGPoint(x: mid.x + nx * bend, y: mid.y + ny * bend)

        // Pull endpoint back slightly so line doesn't poke past arrowhead tip
        let tanX = to.x - ctrl.x
        let tanY = to.y - ctrl.y
        let tanLen = max(1.0, hypot(tanX, tanY))
        let ux = tanX / tanLen
        let uy = tanY / tanLen
        let lineEnd = CGPoint(x: to.x - ux * 8.0, y: to.y - uy * 8.0)

        let curve = CGMutablePath()
        curve.move(to: from)
        curve.addQuadCurve(to: lineEnd, control: ctrl)

        ctx.saveGState()
        // Soft drop glow under curve
        ctx.saveGState()
        ctx.setShadow(offset: .zero, blur: 10.0, color: color.withAlphaComponent(0.85).cgColor)
        ctx.addPath(curve)
        ctx.setStrokeColor(color.withAlphaComponent(0.35).cgColor)
        ctx.setLineWidth(5.0)
        ctx.setLineCap(.round)
        ctx.strokePath()
        ctx.restoreGState()

        // Main smooth quadratic Bézier stroke (marching dashes when animated)
        ctx.saveGState()
        ctx.addPath(curve)
        ctx.setStrokeColor(color.withAlphaComponent(0.96).cgColor)
        ctx.setLineWidth(2.6)
        ctx.setLineCap(.round)
        if animated {
            ctx.setLineDash(phase: -dashPhase, lengths: [9.0, 6.0])
        }
        ctx.strokePath()
        ctx.restoreGState()

        // Subtle origin anchor dot at `from`
        ctx.setFillColor(color.cgColor)
        ctx.fillEllipse(in: CGRect(x: from.x - 4.0, y: from.y - 4.0, width: 8.0, height: 8.0))
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.9).cgColor)
        ctx.setLineWidth(1.2)
        ctx.strokeEllipse(in: CGRect(x: from.x - 4.0, y: from.y - 4.0, width: 8.0, height: 8.0))

        // Crisp directional arrowhead at `to`
        let headLen: CGFloat = 13.0
        let headHalfW: CGFloat = 5.8
        let px = -uy
        let py = ux
        let baseCenter = CGPoint(x: to.x - ux * headLen, y: to.y - uy * headLen)
        let leftWing = CGPoint(x: baseCenter.x + px * headHalfW, y: baseCenter.y + py * headHalfW)
        let rightWing = CGPoint(x: baseCenter.x - px * headHalfW, y: baseCenter.y - py * headHalfW)
        let notch = CGPoint(x: to.x - ux * (headLen * 0.72), y: to.y - uy * (headLen * 0.72))

        let headPath = CGMutablePath()
        headPath.move(to: to)
        headPath.addLine(to: leftWing)
        headPath.addLine(to: notch)
        headPath.addLine(to: rightWing)
        headPath.closeSubpath()

        ctx.saveGState()
        ctx.setShadow(offset: .zero, blur: 8.0, color: color.withAlphaComponent(0.9).cgColor)
        ctx.addPath(headPath)
        ctx.setFillColor(color.cgColor)
        ctx.fillPath()
        ctx.restoreGState()

        // Compact dark-glass midpoint pill tag if label is non-empty
        if !label.isEmpty {
            let qMid = CGPoint(
                x: 0.25 * from.x + 0.5 * ctrl.x + 0.25 * to.x,
                y: 0.25 * from.y + 0.5 * ctrl.y + 0.25 * to.y
            )
            drawCompactPillTag(in: ctx, center: qMid, text: label, borderColor: color, fillColor: NSColor(calibratedRed: 0.07, green: 0.09, blue: 0.14, alpha: 0.92))
        }

        ctx.restoreGState()
    }

    private func drawBadgePin(in ctx: CGContext, pos: CGPoint, number: Int, text: String, color: NSColor) {
        let radius: CGFloat = 13.0
        let pulseR = radius + pulsePhase * 12.0
        let pulseAlpha = (1.0 - pulsePhase) * 0.65

        ctx.saveGState()
        // Subtle pulse ring
        ctx.setStrokeColor(color.withAlphaComponent(pulseAlpha).cgColor)
        ctx.setLineWidth(1.8)
        ctx.strokeEllipse(in: CGRect(x: pos.x - pulseR, y: pos.y - pulseR, width: pulseR * 2.0, height: pulseR * 2.0))

        // Circular badge body
        let circleRect = CGRect(x: pos.x - radius, y: pos.y - radius, width: radius * 2.0, height: radius * 2.0)
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: 3), blur: 10.0, color: color.withAlphaComponent(0.75).cgColor)
        ctx.setFillColor(NSColor(calibratedRed: 0.06, green: 0.09, blue: 0.14, alpha: 0.94).cgColor)
        ctx.fillEllipse(in: circleRect)
        ctx.restoreGState()

        ctx.setStrokeColor(color.cgColor)
        ctx.setLineWidth(2.2)
        ctx.strokeEllipse(in: circleRect)

        // Centered bold number
        let numStr = "\(number)" as NSString
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        let numAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 12.5, weight: .heavy),
            .foregroundColor: NSColor.white,
            .paragraphStyle: para,
        ]
        let numBounds = numStr.boundingRect(with: NSSize(width: radius * 2.0, height: radius * 2.0), options: [.usesLineFragmentOrigin], attributes: numAttrs)
        numStr.draw(
            with: NSRect(
                x: pos.x - radius,
                y: pos.y - ceil(numBounds.height) / 2.0 - 0.5,
                width: radius * 2.0,
                height: ceil(numBounds.height) + 2.0
            ),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: numAttrs
        )

        // Optional short pill caption beside badge
        if !text.isEmpty {
            let textAttrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 11.5, weight: .semibold),
                .foregroundColor: NSColor.white.withAlphaComponent(0.96),
            ]
            let ns = text as NSString
            let tb = ns.boundingRect(with: NSSize(width: 220.0, height: 26.0), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: textAttrs)
            let pillW = ceil(tb.width) + 16.0
            let pillH = max(22.0, ceil(tb.height) + 8.0)
            var pillX = pos.x + radius + 7.0
            if pillX + pillW > bounds.width - 12.0 {
                pillX = max(12.0, pos.x - radius - 7.0 - pillW)
            }
            let pillY = min(max(8.0, pos.y - pillH / 2.0), max(8.0, bounds.height - pillH - 8.0))
            let pillRect = CGRect(x: pillX, y: pillY, width: pillW, height: pillH)
            let pillPath = CGPath(roundedRect: pillRect, cornerWidth: 9.0, cornerHeight: 9.0, transform: nil)

            ctx.saveGState()
            ctx.setShadow(offset: CGSize(width: 0, height: 3), blur: 10.0, color: NSColor.black.withAlphaComponent(0.50).cgColor)
            ctx.addPath(pillPath)
            ctx.setFillColor(NSColor(calibratedRed: 0.06, green: 0.09, blue: 0.14, alpha: 0.90).cgColor)
            ctx.fillPath()
            ctx.restoreGState()

            ctx.addPath(pillPath)
            ctx.setStrokeColor(color.withAlphaComponent(0.75).cgColor)
            ctx.setLineWidth(1.3)
            ctx.strokePath()

            ns.draw(
                with: NSRect(x: pillX + 8.0, y: pillY + (pillH - ceil(tb.height)) / 2.0, width: pillW - 16.0, height: ceil(tb.height) + 2.0),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: textAttrs
            )
        }

        ctx.restoreGState()
    }

    private func drawStamp(in ctx: CGContext, pos: CGPoint, kind: String, text: String, addedAt: CFTimeInterval, now: CFTimeInterval) {
        let themeColor: NSColor
        let bgFill: NSColor
        let defaultText: String
        let prefix: String
        switch kind {
        case "red_flag":
            themeColor = NSColor(calibratedRed: 1.0, green: 0.34, blue: 0.36, alpha: 1.0)
            bgFill = NSColor(calibratedRed: 0.22, green: 0.05, blue: 0.07, alpha: 0.90)
            defaultText = "RED FLAG"
            prefix = "🚩"
        case "warning":
            themeColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 1.0)
            bgFill = NSColor(calibratedRed: 0.20, green: 0.13, blue: 0.03, alpha: 0.90)
            defaultText = "EDGE CASE"
            prefix = "⚠️"
        default:
            themeColor = NSColor(calibratedRed: 0.22, green: 0.90, blue: 0.56, alpha: 1.0)
            bgFill = NSColor(calibratedRed: 0.04, green: 0.18, blue: 0.11, alpha: 0.90)
            defaultText = "GREEN FLAG"
            prefix = "🟢"
        }

        let rawText = text.isEmpty ? defaultText : text
        let displayText: String
        if rawText.hasPrefix("🟢") || rawText.hasPrefix("🚩") || rawText.hasPrefix("⚠") || rawText.hasPrefix("✅") {
            displayText = rawText
        } else {
            displayText = "\(prefix) \(rawText)"
        }

        // Subtle spring-in scale animation when newly added (~0.42s)
        let age = max(0.0, now - addedAt)
        let scale: CGFloat
        if age < 0.45 {
            let s = 1.0 - exp(-9.5 * age) * cos(14.5 * age)
            scale = CGFloat(max(0.2, min(1.16, s)))
        } else {
            scale = 1.0
        }

        ctx.saveGState()
        ctx.translateBy(x: pos.x, y: pos.y)
        ctx.scaleBy(x: scale, y: scale)
        ctx.translateBy(x: -pos.x, y: -pos.y)

        drawCompactPillTag(
            in: ctx,
            center: pos,
            text: displayText,
            borderColor: themeColor,
            fillColor: bgFill,
            fontSize: 12.0,
            textColor: NSColor.white
        )

        ctx.restoreGState()
    }

    private func drawCompactPillTag(
        in ctx: CGContext,
        center: CGPoint,
        text: String,
        borderColor: NSColor,
        fillColor: NSColor,
        fontSize: CGFloat = 11.5,
        textColor: NSColor = .white
    ) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: fontSize, weight: .bold),
            .foregroundColor: textColor,
        ]
        let ns = text as NSString
        let tb = ns.boundingRect(with: NSSize(width: 240.0, height: 28.0), options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attrs)
        let pillW = ceil(tb.width) + 18.0
        let pillH = max(24.0, ceil(tb.height) + 10.0)
        let clampedX = min(max(10.0, center.x - pillW / 2.0), max(10.0, bounds.width - pillW - 10.0))
        let clampedY = min(max(10.0, center.y - pillH / 2.0), max(10.0, bounds.height - pillH - 10.0))
        let pillRect = CGRect(x: clampedX, y: clampedY, width: pillW, height: pillH)
        let pillPath = CGPath(roundedRect: pillRect, cornerWidth: 10.0, cornerHeight: 10.0, transform: nil)

        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: 4), blur: 12.0, color: NSColor.black.withAlphaComponent(0.55).cgColor)
        ctx.addPath(pillPath)
        ctx.setFillColor(fillColor.cgColor)
        ctx.fillPath()
        ctx.restoreGState()

        ctx.saveGState()
        ctx.setShadow(offset: .zero, blur: 6.0, color: borderColor.withAlphaComponent(0.60).cgColor)
        ctx.addPath(pillPath)
        ctx.setStrokeColor(borderColor.withAlphaComponent(0.90).cgColor)
        ctx.setLineWidth(1.6)
        ctx.strokePath()
        ctx.restoreGState()

        ns.draw(
            with: NSRect(
                x: clampedX + 9.0,
                y: clampedY + (pillH - ceil(tb.height)) / 2.0,
                width: pillW - 18.0,
                height: ceil(tb.height) + 2.0
            ),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: attrs
        )
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.clear(bounds)
        guard alphaLevel > 0.005 else { return }

        ctx.saveGState()
        ctx.setAlpha(alphaLevel)

        let px = currentPos.x
        let py = currentPos.y

        // 0. Optional Subtle Dimmed Backdrop with Even-Odd Cutout (100% click-through)
        if dimBackdropAlpha > 0.005 {
            let dimPath = CGMutablePath()
            dimPath.addRect(bounds)
            if let box = highlightBoxSize {
                let cutoutRect = CGRect(
                    x: px - box.width / 2.0 - 6.0,
                    y: py - box.height / 2.0 - 6.0,
                    width: box.width + 12.0,
                    height: box.height + 12.0
                )
                let cr = min(14.0, min(cutoutRect.width, cutoutRect.height) / 4.0)
                dimPath.addPath(CGPath(roundedRect: cutoutRect, cornerWidth: cr, cornerHeight: cr, transform: nil))
            } else {
                let spotR: CGFloat = 58.0
                let spotRect = CGRect(x: px - spotR, y: py - spotR, width: spotR * 2.0, height: spotR * 2.0)
                dimPath.addEllipse(in: spotRect)
            }
            ctx.saveGState()
            ctx.addPath(dimPath)
            ctx.setFillColor(NSColor(calibratedWhite: 0.0, alpha: dimBackdropAlpha).cgColor)
            ctx.fillPath(using: .evenOdd)
            ctx.restoreGState()
        }

        // 0.25. On-Screen Live Annotations V3 (100% click-through)
        drawAnnotations(in: ctx, now: CACurrentMediaTime())

        if !hasPointerTarget {
            ctx.restoreGState()
            return
        }

        // 0.5. Optional Glowing Bounding Highlight Box with Corner Accents
        if let box = highlightBoxSize {
            let boxRect = CGRect(
                x: px - box.width / 2.0,
                y: py - box.height / 2.0,
                width: box.width,
                height: box.height
            )
            let cr = min(11.0, min(boxRect.width, boxRect.height) / 4.0)
            let boxPath = CGPath(roundedRect: boxRect, cornerWidth: cr, cornerHeight: cr, transform: nil)
            let breathe = 0.5 + 0.5 * sin(pulsePhase * .pi * 2.0)

            // Soft interior highlight wash
            ctx.addPath(boxPath)
            ctx.setFillColor(style.ringColor(alpha: 0.06 + 0.04 * breathe).cgColor)
            ctx.fillPath()

            // Glowing outer border
            ctx.saveGState()
            ctx.setShadow(
                offset: CGSize(width: 0, height: 0),
                blur: 14.0,
                color: style.arrowGlowColor.cgColor
            )
            ctx.addPath(boxPath)
            ctx.setStrokeColor(style.ringColor(alpha: 0.78 + 0.18 * breathe).cgColor)
            ctx.setLineWidth(2.0)
            ctx.strokePath()
            ctx.restoreGState()

            // Crisp corner accent brackets
            let arm = min(18.0, min(boxRect.width, boxRect.height) * 0.28)
            let inset: CGFloat = 1.0
            let minX = boxRect.minX + inset
            let maxX = boxRect.maxX - inset
            let minY = boxRect.minY + inset
            let maxY = boxRect.maxY - inset

            let corners = CGMutablePath()
            // Top-left
            corners.move(to: CGPoint(x: minX, y: minY + arm))
            corners.addLine(to: CGPoint(x: minX, y: minY))
            corners.addLine(to: CGPoint(x: minX + arm, y: minY))
            // Top-right
            corners.move(to: CGPoint(x: maxX - arm, y: minY))
            corners.addLine(to: CGPoint(x: maxX, y: minY))
            corners.addLine(to: CGPoint(x: maxX, y: minY + arm))
            // Bottom-left
            corners.move(to: CGPoint(x: minX, y: maxY - arm))
            corners.addLine(to: CGPoint(x: minX, y: maxY))
            corners.addLine(to: CGPoint(x: minX + arm, y: maxY))
            // Bottom-right
            corners.move(to: CGPoint(x: maxX - arm, y: maxY))
            corners.addLine(to: CGPoint(x: maxX, y: maxY))
            corners.addLine(to: CGPoint(x: maxX, y: maxY - arm))

            ctx.saveGState()
            ctx.setLineCap(.round)
            ctx.setLineJoin(.round)
            ctx.setShadow(
                offset: CGSize(width: 0, height: 0),
                blur: 8.0,
                color: style.arrowGlowColor.cgColor
            )
            ctx.addPath(corners)
            ctx.setStrokeColor(style.dotColor.cgColor)
            ctx.setLineWidth(3.2)
            ctx.strokePath()
            ctx.restoreGState()
        }

        // 1. Expanding Dual Sonar / Spotlight Rings
        for ringIdx in 0..<2 {
            let phase = (pulsePhase + CGFloat(ringIdx) * 0.5).truncatingRemainder(dividingBy: 1.0)
            let radius = 14.0 + phase * 34.0
            let ringAlpha = (1.0 - phase) * 0.85
            ctx.setStrokeColor(style.ringColor(alpha: ringAlpha).cgColor)
            ctx.setLineWidth(2.6)
            ctx.strokeEllipse(in: CGRect(x: px - radius, y: py - radius, width: radius * 2.0, height: radius * 2.0))
        }

        // Soft glowing target halo
        let haloR: CGFloat = 18.0
        ctx.setFillColor(style.haloColor.cgColor)
        ctx.fillEllipse(in: CGRect(x: px - haloR, y: py - haloR, width: haloR * 2.0, height: haloR * 2.0))

        // Crisp inner target dot
        ctx.setFillColor(style.dotColor.cgColor)
        ctx.fillEllipse(in: CGRect(x: px - 4.5, y: py - 4.5, width: 9.0, height: 9.0))

        // 2. Glowing Perla AI Pointer Arrow (tip anchored right at (px, py))
        let arrow = CGMutablePath()
        arrow.move(to: CGPoint(x: px, y: py))
        arrow.addLine(to: CGPoint(x: px + 4.0, y: py + 24.0))
        arrow.addLine(to: CGPoint(x: px + 11.0, y: py + 18.0))
        arrow.addLine(to: CGPoint(x: px + 21.0, y: py + 21.0))
        arrow.closeSubpath()

        ctx.saveGState()
        ctx.setShadow(
            offset: CGSize(width: 0, height: 0),
            blur: 12.0,
            color: style.arrowGlowColor.cgColor
        )
        ctx.addPath(arrow)
        ctx.setFillColor(style.arrowFillColor.cgColor)
        ctx.fillPath()
        ctx.restoreGState()

        ctx.addPath(arrow)
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.95).cgColor)
        ctx.setLineWidth(1.8)
        ctx.strokePath()

        // 3. Legacy Static CoreGraphics Callout Pill (ONLY drawn when NOT in interactive mode)
        if !interactiveMode {
            let hasLabel = !labelText.isEmpty
            let hasBadge = !badgeText.isEmpty
            if hasLabel || hasBadge {
                let effectiveBadge = hasBadge ? badgeText : style.defaultBadge
                let maxTextWidth: CGFloat = 340.0

                let paragraph = NSMutableParagraphStyle()
                paragraph.lineBreakMode = .byWordWrapping

                let badgeAttrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: 11.0, weight: .bold),
                    .foregroundColor: style.badgeTextColor,
                    .paragraphStyle: paragraph,
                ]
                let labelAttrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: 13.5, weight: .semibold),
                    .foregroundColor: NSColor.white,
                    .paragraphStyle: paragraph,
                ]

                let badgeNS = effectiveBadge as NSString
                let badgeBounds = badgeNS.boundingRect(
                    with: NSSize(width: maxTextWidth, height: 48.0),
                    options: [.usesLineFragmentOrigin, .usesFontLeading],
                    attributes: badgeAttrs
                )
                let bW = ceil(badgeBounds.width)
                let bH = ceil(badgeBounds.height)

                var lW: CGFloat = 0.0
                var lH: CGFloat = 0.0
                if hasLabel {
                    let labelNS = labelText as NSString
                    let labelBounds = labelNS.boundingRect(
                        with: NSSize(width: maxTextWidth, height: 140.0),
                        options: [.usesLineFragmentOrigin, .usesFontLeading],
                        attributes: labelAttrs
                    )
                    lW = ceil(labelBounds.width)
                    lH = ceil(labelBounds.height)
                }

                let padX: CGFloat = 14.0
                let padY: CGFloat = 9.0
                let lineGap: CGFloat = hasLabel ? 3.0 : 0.0
                let pillW = max(bW, lW) + padX * 2.0
                let pillH = bH + lH + padY * 2.0 + lineGap

                let edgeMargin: CGFloat = 16.0
                var pillX = px + 28.0
                var pillY = py + 12.0

                if pillX + pillW > bounds.width - edgeMargin {
                    pillX = px - pillW - 18.0
                }
                pillX = max(edgeMargin, min(pillX, max(edgeMargin, bounds.width - pillW - edgeMargin)))

                if pillY + pillH > bounds.height - edgeMargin {
                    pillY = py - pillH - 18.0
                }
                pillY = max(edgeMargin, min(pillY, max(edgeMargin, bounds.height - pillH - edgeMargin)))

                let pillRect = CGRect(x: pillX, y: pillY, width: pillW, height: pillH)
                let pillPath = CGPath(roundedRect: pillRect, cornerWidth: 12.0, cornerHeight: 12.0, transform: nil)

                ctx.saveGState()
                ctx.setShadow(
                    offset: CGSize(width: 0, height: 6),
                    blur: 18.0,
                    color: NSColor.black.withAlphaComponent(0.55).cgColor
                )
                ctx.addPath(pillPath)
                ctx.setFillColor(style.pillFillColor.cgColor)
                ctx.fillPath()
                ctx.restoreGState()

                ctx.addPath(pillPath)
                ctx.setStrokeColor(style.pillBorderColor.cgColor)
                ctx.setLineWidth(1.5)
                ctx.strokePath()

                let badgeRect = NSRect(x: pillX + padX, y: pillY + padY, width: pillW - padX * 2.0, height: bH + 2.0)
                badgeNS.draw(with: badgeRect, options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: badgeAttrs)

                if hasLabel {
                    let labelRect = NSRect(
                        x: pillX + padX,
                        y: pillY + padY + bH + 2.0,
                        width: pillW - padX * 2.0,
                        height: lH + 2.0
                    )
                    (labelText as NSString).draw(
                        with: labelRect,
                        options: [.usesLineFragmentOrigin, .usesFontLeading],
                        attributes: labelAttrs
                    )
                }
            }
        }

        ctx.restoreGState()
    }
}

// MARK: - Window B: Non-Activating Interactive Floating Tutor Panel

private final class InteractiveTutorPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    init(contentRect: NSRect) {
        super.init(
            contentRect: contentRect,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        self.level = NSWindow.Level(rawValue: NSWindow.Level.statusBar.rawValue + 1)
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = true
        self.hidesOnDeactivate = false
        self.becomesKeyOnlyIfNeeded = true
        self.isMovableByWindowBackground = true
        self.ignoresMouseEvents = false
        self.isReleasedWhenClosed = false
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .stationary]
    }
}

private final class FirstClickPillButton: NSButton {
    var normalBgColor: NSColor = NSColor.white.withAlphaComponent(0.11) {
        didSet { applyColors(highlighted: isHighlighted) }
    }
    var highlightBgColor: NSColor = NSColor.white.withAlphaComponent(0.28)
    var normalBorderColor: NSColor = NSColor.white.withAlphaComponent(0.16) {
        didSet { applyColors(highlighted: isHighlighted) }
    }
    var highlightBorderColor: NSColor = NSColor.white.withAlphaComponent(0.50)

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override var mouseDownCanMoveWindow: Bool { false }

    override var isEnabled: Bool {
        didSet {
            alphaValue = isEnabled ? 1.0 : 0.36
        }
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        isBordered = false
        setButtonType(.momentaryPushIn)
        bezelStyle = .inline
        layer?.cornerRadius = 8.0
        layer?.masksToBounds = true
        layer?.borderWidth = 1.0
        applyColors(highlighted: false)
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
    }

    override func highlight(_ flag: Bool) {
        super.highlight(flag)
        applyColors(highlighted: flag)
    }

    private func applyColors(highlighted: Bool) {
        CATransaction.begin()
        CATransaction.setAnimationDuration(highlighted ? 0.04 : 0.12)
        layer?.backgroundColor = (highlighted ? highlightBgColor : normalBgColor).cgColor
        layer?.borderColor = (highlighted ? highlightBorderColor : normalBorderColor).cgColor
        CATransaction.commit()
    }
}

private final class HoverTrackingGlassView: NSVisualEffectView {
    var onHoverChanged: ((Bool) -> Void)?
    private var trackingArea: NSTrackingArea?

    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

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
        let area = NSTrackingArea(rect: bounds, options: options, owner: self, userInfo: nil)
        addTrackingArea(area)
        trackingArea = area
    }

    override func mouseEntered(with event: NSEvent) {
        onHoverChanged?(true)
    }

    override func mouseExited(with event: NSEvent) {
        onHoverChanged?(false)
    }
}

private final class FlippedCardContentView: NSView {
    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

private struct InteractivePillState {
    var stepId: String = ""
    var stepIndex: Int? = nil
    var totalSteps: Int? = nil
    var badge: String = ""
    var label: String = ""
    var style: PointerStyle = .teach
    var speaking: Bool = false
    var paused: Bool = false
    var explainDepth: Int = 0
    var maxExplainDepth: Int = 0
    var explainBtnTitle: String = "Explain"
    var allowDynamicExplain: Bool = false
    var hasPrev: Bool = false
    var hasNext: Bool = true
    var autoAdvanceSeconds: Double = 0.0
    var showAsk: Bool = false
    var quiz: QuizPayload? = nil

    // V3 Doubt Mode, Feynman Check-In & Active Beat Highlight
    var doubtMode: Bool = false
    var feynmanMode: Bool = false
    var feynmanRemainingSeconds: Double = 0.0
    var audioLevel: Double = 0.0
    var highlightPhrase: String = ""

    var isDoubtActive: Bool {
        doubtMode || style == .doubt
    }

    var effectiveStyle: PointerStyle {
        isDoubtActive ? .doubt : style
    }

    var canExplain: Bool {
        allowDynamicExplain || explainDepth < maxExplainDepth
    }
}

// MARK: - Carbon Global HotKey Callback (Registered ONLY while Interactive Pill is Visible)

private var gPointerHotKeyDelegate: PointerAppDelegate?

private func pointerHotKeyHandler(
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
        let id = hotKeyID.id
        DispatchQueue.main.async {
            gPointerHotKeyDelegate?.handleTourHotKey(id: id)
        }
    }
    return noErr
}

// MARK: - Overlay Window Controller & Bidirectional NDJSON IPC Bridge

private final class PointerAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let oneshotMode: Bool

    // Window A: Full-Screen Click-Through Canvas
    private var window: NSWindow?
    private var overlayView: PerlaPointerOverlayView?
    private var currentScreenFrame: CGRect = .zero
    private var isVisible: Bool = false
    private var exitAfterHide: Bool = false

    // Window B: Interactive Non-Activating Tutor Panel
    private var tutorPanel: InteractiveTutorPanel?
    private var pillGlassView: HoverTrackingGlassView?
    private var pillTintLayer: CALayer?
    private var pillContentView: FlippedCardContentView?
    private var statusDotView: NSView?
    private var badgeField: NSTextField?
    private var stopButton: FirstClickPillButton?
    private var progressTrackLayer: CALayer?
    private var progressFillLayer: CALayer?
    private var bodyField: NSTextField?
    private var feynmanContainerView: FlippedCardContentView?
    private var feynmanTitleField: NSTextField?
    private var feynmanDoneButton: FirstClickPillButton?
    private var feynmanLevelBars: [CALayer] = []
    private var quizContainerView: FlippedCardContentView?
    private var quizQuestionField: NSTextField?
    private var quizFeedbackField: NSTextField?
    private var quizOptionButtons: [FirstClickPillButton] = []
    private var prevButton: FirstClickPillButton?
    private var explainButton: FirstClickPillButton?
    private var pauseButton: FirstClickPillButton?
    private var askButton: FirstClickPillButton?
    private var nextButton: FirstClickPillButton?
    private var countdownTrackLayer: CALayer?
    private var countdownFillLayer: CALayer?

    private let cardWidth: CGFloat = 356.0
    private let cardCornerRadius: CGFloat = 15.0
    private var pillVisible: Bool = false
    private var isPillHovered: Bool = false
    private var pillState = InteractivePillState()
    private var lastTargetCGPoint: CGPoint = CGPoint(x: 420, y: 420)
    private var lastTargetBoxSize: CGSize? = nil
    private var lastTargetScreen: NSScreen? = nil
    private var programmaticPanelMoveDepth: Int = 0

    // Countdown, Feynman audio-level & speaking-dot animation tracking
    private var countdownTotal: Double = 0.0
    private var countdownRemaining: Double = 0.0
    private var displayedAudioLevel: Double = 0.0
    private var feynmanLastDisplayedSec: Int = -1
    private var lastTickMediaTime: CFTimeInterval = CACurrentMediaTime()
    private var speakingDotPhase: CGFloat = 0.0

    // Carbon tour hotkeys (ONLY active while interactive pill is visible)
    private var hotKeyHandlerInstalled: Bool = false
    private var hotKeyHandlerRef: EventHandlerRef? = nil
    private var tourHotKeyRefs: [EventHotKeyRef] = []

    private var animTimer: Timer?
    private var autoHideWork: DispatchWorkItem?
    private var tourStepWork: DispatchWorkItem?
    private var tourGeneration: UInt64 = 0

    init(oneshotMode: Bool) {
        self.oneshotMode = oneshotMode
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        signal(SIGPIPE, SIG_IGN)
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(onScreenParametersChanged),
            name: NSApplication.didChangeScreenParametersNotification,
            object: nil
        )
        startStdinReader()
    }

    func applicationWillTerminate(_ notification: Notification) {
        NotificationCenter.default.removeObserver(self)
        unregisterTourHotKeys()
        if let handler = hotKeyHandlerRef {
            RemoveEventHandler(handler)
            hotKeyHandlerRef = nil
            hotKeyHandlerInstalled = false
        }
        cancelPendingTimers()
        stopAnimationTimer()
    }

    @objc private func onScreenParametersChanged() {
        guard isVisible, let win = window, let view = overlayView else { return }
        if let screen = NSScreen.main ?? NSScreen.screens.first {
            win.setFrame(screen.frame, display: false)
            view.frame = CGRect(origin: .zero, size: screen.frame.size)
            currentScreenFrame = screen.frame
            if pillVisible {
                lastTargetScreen = screen
                relayoutAndPositionPill(animated: false, repositionForTarget: true)
            }
        }
    }

    func windowDidMove(_ notification: Notification) {
        guard programmaticPanelMoveDepth == 0, pillVisible, let panel = tutorPanel else { return }
        if (notification.object as AnyObject?) === panel {
            emitPillBounds(forAppKitFrame: panel.frame)
        }
    }

    // MARK: - Window A Setup

    private func ensureWindow(for screen: NSScreen) -> (NSWindow, PerlaPointerOverlayView) {
        if let win = window, let view = overlayView {
            if currentScreenFrame != screen.frame {
                win.setFrame(screen.frame, display: false)
                view.frame = CGRect(origin: .zero, size: screen.frame.size)
                currentScreenFrame = screen.frame
            }
            return (win, view)
        }

        let win = NSWindow(
            contentRect: screen.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        win.level = .statusBar
        win.isOpaque = false
        win.backgroundColor = .clear
        win.hasShadow = false
        win.ignoresMouseEvents = true
        win.isReleasedWhenClosed = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]

        let view = PerlaPointerOverlayView(frame: CGRect(origin: .zero, size: screen.frame.size))
        win.contentView = view

        self.window = win
        self.overlayView = view
        self.currentScreenFrame = screen.frame
        return (win, view)
    }

    // MARK: - Window B Setup (InteractiveTutorPanel)

    private func ensureTutorPanel() -> InteractiveTutorPanel {
        if let existing = tutorPanel {
            return existing
        }

        let initialRect = NSRect(x: 120, y: 120, width: cardWidth, height: 140)
        let panel = InteractiveTutorPanel(contentRect: initialRect)
        panel.delegate = self

        let glass = HoverTrackingGlassView(frame: NSRect(origin: .zero, size: initialRect.size))
        glass.material = .hudWindow
        glass.state = .active
        glass.blendingMode = .behindWindow
        glass.appearance = NSAppearance(named: .darkAqua)
        glass.wantsLayer = true
        glass.layer?.cornerRadius = cardCornerRadius
        glass.layer?.masksToBounds = true
        glass.layer?.borderWidth = 1.2
        glass.layer?.borderColor = PointerStyle.teach.pillBorderColor.cgColor
        glass.maskImage = makeRoundedMaskImage(size: initialRect.size, cornerRadius: cardCornerRadius)
        glass.onHoverChanged = { [weak self] hovered in
            self?.handlePillHoverChanged(hovered)
        }

        let tint = CALayer()
        tint.frame = NSRect(origin: .zero, size: initialRect.size)
        tint.backgroundColor = PointerStyle.teach.cardTintColor.cgColor
        glass.layer?.addSublayer(tint)

        let content = FlippedCardContentView(frame: NSRect(origin: .zero, size: initialRect.size))
        content.wantsLayer = true
        glass.addSubview(content)

        // 1. Header Row: Status Dot + Step Badge + Stop Button
        let dot = NSView(frame: NSRect(x: 14, y: 17, width: 8, height: 8))
        dot.wantsLayer = true
        dot.layer?.cornerRadius = 4.0
        dot.layer?.backgroundColor = NSColor.systemCyan.cgColor
        content.addSubview(dot)

        let badgeLbl = NSTextField(labelWithString: "")
        badgeLbl.font = NSFont.systemFont(ofSize: 11.0, weight: .bold)
        badgeLbl.textColor = PointerStyle.teach.badgeTextColor
        badgeLbl.lineBreakMode = .byTruncatingTail
        badgeLbl.usesSingleLineMode = true
        content.addSubview(badgeLbl)

        let stopBtn = FirstClickPillButton(frame: NSRect(x: cardWidth - 14 - 22, y: 10, width: 22, height: 22))
        stopBtn.title = "✕"
        stopBtn.font = NSFont.systemFont(ofSize: 11.5, weight: .bold)
        stopBtn.contentTintColor = NSColor.white.withAlphaComponent(0.85)
        stopBtn.layer?.cornerRadius = 11.0
        stopBtn.normalBgColor = NSColor.white.withAlphaComponent(0.08)
        stopBtn.highlightBgColor = NSColor.systemRed.withAlphaComponent(0.45)
        stopBtn.normalBorderColor = NSColor.white.withAlphaComponent(0.14)
        stopBtn.highlightBorderColor = NSColor.systemRed.withAlphaComponent(0.75)
        stopBtn.toolTip = "Stop Tour (⌥Esc)"
        stopBtn.target = self
        stopBtn.action = #selector(onStopClicked)
        content.addSubview(stopBtn)

        // Linear Progress Bar
        let pTrack = CALayer()
        pTrack.backgroundColor = NSColor.white.withAlphaComponent(0.14).cgColor
        pTrack.cornerRadius = 1.5
        content.layer?.addSublayer(pTrack)

        let pFill = CALayer()
        pFill.backgroundColor = PointerStyle.teach.pillBorderColor.cgColor
        pFill.cornerRadius = 1.5
        pTrack.addSublayer(pFill)

        // 2. Body Text
        let bodyLbl = NSTextField(wrappingLabelWithString: "")
        bodyLbl.font = NSFont.systemFont(ofSize: 13.0, weight: .medium)
        bodyLbl.textColor = NSColor.white.withAlphaComponent(0.95)
        bodyLbl.usesSingleLineMode = false
        bodyLbl.cell?.wraps = true
        bodyLbl.cell?.isScrollable = false
        bodyLbl.lineBreakMode = .byWordWrapping
        bodyLbl.maximumNumberOfLines = 6
        content.addSubview(bodyLbl)

        // 2.5. Voice Feynman Check-In Mode Strip (V3)
        let feynmanBox = FlippedCardContentView(frame: .zero)
        feynmanBox.wantsLayer = true
        feynmanBox.layer?.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.25, blue: 0.30, alpha: 0.42).cgColor
        feynmanBox.layer?.cornerRadius = 10.0
        feynmanBox.layer?.borderWidth = 1.1
        feynmanBox.layer?.borderColor = NSColor(calibratedRed: 0.26, green: 0.90, blue: 0.78, alpha: 0.75).cgColor
        feynmanBox.isHidden = true

        let feynmanLbl = NSTextField(labelWithString: "🎙 Explain Back")
        feynmanLbl.font = NSFont.systemFont(ofSize: 11.5, weight: .bold)
        feynmanLbl.textColor = NSColor(calibratedRed: 0.38, green: 0.98, blue: 0.84, alpha: 1.0)
        feynmanLbl.lineBreakMode = .byTruncatingTail
        feynmanLbl.usesSingleLineMode = true
        feynmanBox.addSubview(feynmanLbl)

        let feynmanBtn = FirstClickPillButton(frame: NSRect(x: 0, y: 0, width: 114, height: 24))
        feynmanBtn.layer?.cornerRadius = 7.0
        feynmanBtn.normalBgColor = NSColor(calibratedRed: 0.16, green: 0.78, blue: 0.56, alpha: 0.30)
        feynmanBtn.highlightBgColor = NSColor(calibratedRed: 0.16, green: 0.78, blue: 0.56, alpha: 0.52)
        feynmanBtn.normalBorderColor = NSColor(calibratedRed: 0.28, green: 0.94, blue: 0.72, alpha: 0.80)
        feynmanBtn.highlightBorderColor = NSColor.white.withAlphaComponent(0.90)
        feynmanBtn.toolTip = "Finish Voice Explain-Back"
        feynmanBtn.target = self
        feynmanBtn.action = #selector(onFeynmanDoneClicked)
        feynmanBox.addSubview(feynmanBtn)

        var levelBars: [CALayer] = []
        for _ in 0..<16 {
            let bar = CALayer()
            bar.cornerRadius = 1.5
            bar.backgroundColor = NSColor.white.withAlphaComponent(0.16).cgColor
            feynmanBox.layer?.addSublayer(bar)
            levelBars.append(bar)
        }
        content.addSubview(feynmanBox)

        // 3. Optional Micro-Quiz Container
        let quizBox = FlippedCardContentView(frame: .zero)
        quizBox.wantsLayer = true
        quizBox.layer?.backgroundColor = NSColor.white.withAlphaComponent(0.06).cgColor
        quizBox.layer?.cornerRadius = 10.0
        quizBox.layer?.borderWidth = 1.0
        quizBox.layer?.borderColor = NSColor.white.withAlphaComponent(0.12).cgColor
        quizBox.isHidden = true

        let qLbl = NSTextField(wrappingLabelWithString: "")
        qLbl.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        qLbl.textColor = NSColor.white.withAlphaComponent(0.92)
        qLbl.usesSingleLineMode = false
        qLbl.cell?.wraps = true
        qLbl.cell?.isScrollable = false
        qLbl.lineBreakMode = .byWordWrapping
        quizBox.addSubview(qLbl)

        let fbLbl = NSTextField(wrappingLabelWithString: "")
        fbLbl.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        fbLbl.textColor = NSColor.systemGreen
        fbLbl.usesSingleLineMode = false
        fbLbl.cell?.wraps = true
        fbLbl.cell?.isScrollable = false
        fbLbl.lineBreakMode = .byWordWrapping
        fbLbl.isHidden = true
        quizBox.addSubview(fbLbl)
        content.addSubview(quizBox)

        // 4. Action Toolbar Row
        let prevBtn = FirstClickPillButton(frame: NSRect(x: 0, y: 0, width: 30, height: 28))
        prevBtn.title = "←"
        prevBtn.font = NSFont.systemFont(ofSize: 13.0, weight: .semibold)
        prevBtn.contentTintColor = .white
        prevBtn.toolTip = "Previous Step (⌥←)"
        prevBtn.target = self
        prevBtn.action = #selector(onPrevClicked)
        content.addSubview(prevBtn)

        let explainBtn = FirstClickPillButton(frame: NSRect(x: 0, y: 0, width: 112, height: 28))
        explainBtn.title = "💡 Explain"
        explainBtn.font = NSFont.systemFont(ofSize: 12.0, weight: .semibold)
        explainBtn.contentTintColor = .white
        explainBtn.toolTip = "Explain Deeper (⌥E)"
        explainBtn.target = self
        explainBtn.action = #selector(onExplainClicked)
        content.addSubview(explainBtn)

        let pauseBtn = FirstClickPillButton(frame: NSRect(x: 0, y: 0, width: 30, height: 28))
        pauseBtn.title = "⏸"
        pauseBtn.font = NSFont.systemFont(ofSize: 12.5, weight: .semibold)
        pauseBtn.contentTintColor = .white
        pauseBtn.toolTip = "Pause / Resume (⌥P)"
        pauseBtn.target = self
        pauseBtn.action = #selector(onPauseResumeClicked)
        content.addSubview(pauseBtn)

        let askBtn = FirstClickPillButton(frame: NSRect(x: 0, y: 0, width: 60, height: 28))
        askBtn.title = "🎙 Ask"
        askBtn.font = NSFont.systemFont(ofSize: 11.5, weight: .semibold)
        askBtn.contentTintColor = .white
        askBtn.toolTip = "Ask Perla about this step"
        askBtn.target = self
        askBtn.action = #selector(onAskClicked)
        askBtn.isHidden = true
        content.addSubview(askBtn)

        let nextBtn = FirstClickPillButton(frame: NSRect(x: 0, y: 0, width: 76, height: 28))
        nextBtn.title = "Next →"
        nextBtn.font = NSFont.systemFont(ofSize: 12.0, weight: .bold)
        nextBtn.contentTintColor = .white
        nextBtn.toolTip = "Next Step (⌥→)"
        nextBtn.target = self
        nextBtn.action = #selector(onNextClicked)
        content.addSubview(nextBtn)

        // Thin visual countdown bar along bottom of Next button
        let cdTrack = CALayer()
        cdTrack.backgroundColor = NSColor.white.withAlphaComponent(0.14).cgColor
        cdTrack.isHidden = true
        nextBtn.layer?.addSublayer(cdTrack)

        let cdFill = CALayer()
        cdFill.backgroundColor = PointerStyle.teach.dotColor.cgColor
        cdTrack.addSublayer(cdFill)

        panel.contentView = glass

        self.tutorPanel = panel
        self.pillGlassView = glass
        self.pillTintLayer = tint
        self.pillContentView = content
        self.statusDotView = dot
        self.badgeField = badgeLbl
        self.stopButton = stopBtn
        self.progressTrackLayer = pTrack
        self.progressFillLayer = pFill
        self.bodyField = bodyLbl
        self.feynmanContainerView = feynmanBox
        self.feynmanTitleField = feynmanLbl
        self.feynmanDoneButton = feynmanBtn
        self.feynmanLevelBars = levelBars
        self.quizContainerView = quizBox
        self.quizQuestionField = qLbl
        self.quizFeedbackField = fbLbl
        self.prevButton = prevBtn
        self.explainButton = explainBtn
        self.pauseButton = pauseBtn
        self.askButton = askBtn
        self.nextButton = nextBtn
        self.countdownTrackLayer = cdTrack
        self.countdownFillLayer = cdFill

        return panel
    }

    // MARK: - Interactive Card Styling & Auto-Height Layout

    private func formatHeaderBadge() -> String {
        let rawBadge = pillState.badge.trimmingCharacters(in: .whitespacesAndNewlines)
        if pillState.isDoubtActive {
            let status = "DOUBT MODE · LISTENING"
            if rawBadge.isEmpty || rawBadge.uppercased().contains("DOUBT MODE") {
                return status
            }
            return "\(status) · \(rawBadge)"
        }
        if let idx = pillState.stepIndex, let total = pillState.totalSteps, total > 0 {
            let stepPrefix = "STEP \(idx + 1) / \(total)"
            if rawBadge.isEmpty {
                return stepPrefix
            }
            let upper = rawBadge.uppercased()
            if upper.contains("STEP") || rawBadge.contains("/") {
                return rawBadge
            }
            return "\(stepPrefix) · \(rawBadge)"
        }
        return rawBadge.isEmpty ? pillState.effectiveStyle.defaultBadge : rawBadge
    }

    private func formatFeynmanTitle() -> String {
        let rem = max(0.0, pillState.feynmanRemainingSeconds)
        if rem > 0.05 {
            let secs = Int(ceil(rem))
            return "🎙 Explain Back · \(secs)s"
        }
        return "🎙 Explain Back"
    }

    private func updateFeynmanAudioMeterVisual() {
        guard let feynmanBox = feynmanContainerView, !feynmanBox.isHidden, !feynmanLevelBars.isEmpty else {
            return
        }
        let padX: CGFloat = 10.0
        let barCount = feynmanLevelBars.count
        let availW = max(20.0, feynmanBox.bounds.width - padX * 2.0)
        let gap: CGFloat = 3.0
        let barW = max(2.0, (availW - gap * CGFloat(barCount - 1)) / CGFloat(barCount))
        let maxBarH: CGFloat = 14.0
        let baseY: CGFloat = feynmanBox.bounds.height - 9.0
        let level = min(1.0, max(0.0, displayedAudioLevel))

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (i, bar) in feynmanLevelBars.enumerated() {
            let posFrac = CGFloat(i) / CGFloat(max(1, barCount - 1))
            let wave = 0.5 + 0.5 * sin(speakingDotPhase * 1.4 + CGFloat(i) * 0.65)
            let threshold = Double(i + 1) / Double(barCount)
            let isLit = level >= (threshold - 0.04) && level > 0.02
            let shaped = isLit ? (0.35 + 0.65 * (0.65 + 0.35 * Double(wave))) : (0.16 + 0.10 * Double(wave))
            let barH = max(3.0, min(maxBarH, maxBarH * CGFloat(shaped * max(0.25, isLit ? max(0.55, level) : 0.28))))
            let bx = padX + CGFloat(i) * (barW + gap)
            bar.frame = CGRect(x: bx, y: baseY - barH, width: barW, height: barH)
            if isLit {
                if posFrac > 0.78 {
                    bar.backgroundColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 0.95).cgColor
                } else {
                    bar.backgroundColor = NSColor(calibratedRed: 0.26, green: 0.96, blue: 0.78, alpha: 0.95).cgColor
                }
            } else {
                bar.backgroundColor = NSColor.white.withAlphaComponent(0.16).cgColor
            }
        }
        CATransaction.commit()
    }

    private func buildBodyAttributedString(bodyText: String, highlightPhrase: String, accentColor: NSColor) -> (NSAttributedString, String) {
        let baseFont = NSFont.systemFont(ofSize: 13.0, weight: .medium)
        let boldFont = NSFont.systemFont(ofSize: 13.0, weight: .bold)
        let para = NSMutableParagraphStyle()
        para.lineBreakMode = .byWordWrapping

        let baseAttrs: [NSAttributedString.Key: Any] = [
            .font: baseFont,
            .foregroundColor: NSColor.white.withAlphaComponent(0.95),
            .paragraphStyle: para,
        ]
        let hiAttrs: [NSAttributedString.Key: Any] = [
            .font: boldFont,
            .foregroundColor: accentColor,
            .paragraphStyle: para,
        ]

        if highlightPhrase.isEmpty {
            return (NSAttributedString(string: bodyText, attributes: baseAttrs), bodyText)
        }
        if bodyText.isEmpty {
            return (NSAttributedString(string: highlightPhrase, attributes: hiAttrs), highlightPhrase)
        }

        let nsBody = bodyText as NSString
        let range = nsBody.range(of: highlightPhrase, options: [.caseInsensitive])
        if range.location != NSNotFound {
            let attr = NSMutableAttributedString(string: bodyText, attributes: baseAttrs)
            attr.addAttributes(hiAttrs, range: range)
            return (attr, bodyText)
        }

        let combined = "\(highlightPhrase)\n\(bodyText)"
        let attr = NSMutableAttributedString(string: highlightPhrase, attributes: hiAttrs)
        attr.append(NSAttributedString(string: "\n\(bodyText)", attributes: baseAttrs))
        return (attr, combined)
    }

    private func formatExplainTitle() -> String {
        let raw = pillState.explainBtnTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = raw.isEmpty ? "Explain" : raw
        if title.hasPrefix("💡") {
            return title
        }
        return "💡 \(title)"
    }

    private func styledButtonTitle(_ title: String, size: CGFloat, weight: NSFont.Weight, color: NSColor) -> NSAttributedString {
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        para.lineBreakMode = .byTruncatingTail
        return NSAttributedString(
            string: title,
            attributes: [
                .font: NSFont.systemFont(ofSize: size, weight: weight),
                .foregroundColor: color,
                .paragraphStyle: para,
            ]
        )
    }

    private func measureTextHeight(_ text: String, font: NSFont, maxWidth: CGFloat, maxLines: Int) -> CGFloat {
        guard !text.isEmpty else { return 0.0 }
        let para = NSMutableParagraphStyle()
        para.lineBreakMode = .byWordWrapping
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .paragraphStyle: para,
        ]
        let rect = (text as NSString).boundingRect(
            with: NSSize(width: maxWidth, height: 400.0),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: attrs
        )
        let lineHeight = ceil(font.ascender - font.descender + font.leading) + 2.0
        let maxHeight = lineHeight * CGFloat(maxLines)
        return min(maxHeight, ceil(rect.height) + 2.0)
    }

    private func rebuildQuizUI(in quizBox: FlippedCardContentView, contentWidth: CGFloat) -> CGFloat {
        for btn in quizOptionButtons {
            btn.removeFromSuperview()
        }
        quizOptionButtons.removeAll()

        guard let quiz = pillState.quiz else {
            quizBox.isHidden = true
            return 0.0
        }
        let qText = (quiz.question ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let opts = (quiz.options ?? []).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        let fbText = (quiz.feedback?.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

        if qText.isEmpty && opts.isEmpty && fbText.isEmpty {
            quizBox.isHidden = true
            return 0.0
        }

        quizBox.isHidden = false
        let innerPad: CGFloat = 9.0
        let innerW = contentWidth - innerPad * 2.0
        var cursorY: CGFloat = innerPad

        if let qLbl = quizQuestionField {
            if !qText.isEmpty {
                let qH = measureTextHeight(qText, font: NSFont.systemFont(ofSize: 11.5, weight: .semibold), maxWidth: innerW, maxLines: 3)
                qLbl.stringValue = qText
                qLbl.preferredMaxLayoutWidth = innerW
                qLbl.frame = NSRect(x: innerPad, y: cursorY, width: innerW, height: qH)
                qLbl.isHidden = false
                cursorY += qH + 7.0
            } else {
                qLbl.isHidden = true
            }
        }

        if !opts.isEmpty {
            let visibleOpts = Array(opts.prefix(4))
            let cols = min(visibleOpts.count, 3)
            let gap: CGFloat = 6.0
            let chipH: CGFloat = 25.0
            let chipW = floor((innerW - gap * CGFloat(max(0, cols - 1))) / CGFloat(max(1, cols)))
            let selectedIdx = quiz.feedback?.selected
            let isCorrect = quiz.feedback?.correct

            for (idx, optText) in visibleOpts.enumerated() {
                let row = idx / cols
                let col = idx % cols
                let cx = innerPad + CGFloat(col) * (chipW + gap)
                let cy = cursorY + CGFloat(row) * (chipH + gap)

                let chip = FirstClickPillButton(frame: NSRect(x: cx, y: cy, width: chipW, height: chipH))
                chip.tag = idx
                chip.layer?.cornerRadius = 7.0
                chip.attributedTitle = styledButtonTitle(optText, size: 11.0, weight: .semibold, color: .white)
                if let sel = selectedIdx, sel == idx {
                    if isCorrect == true {
                        chip.normalBgColor = NSColor.systemGreen.withAlphaComponent(0.32)
                        chip.normalBorderColor = NSColor.systemGreen.withAlphaComponent(0.85)
                    } else if isCorrect == false {
                        chip.normalBgColor = NSColor.systemRed.withAlphaComponent(0.32)
                        chip.normalBorderColor = NSColor.systemRed.withAlphaComponent(0.85)
                    } else {
                        chip.normalBgColor = pillState.style.pillBorderColor.withAlphaComponent(0.30)
                        chip.normalBorderColor = pillState.style.pillBorderColor
                    }
                } else {
                    chip.normalBgColor = NSColor.white.withAlphaComponent(0.10)
                    chip.normalBorderColor = NSColor.white.withAlphaComponent(0.18)
                }
                chip.target = self
                chip.action = #selector(onQuizOptionClicked(_:))
                quizBox.addSubview(chip)
                quizOptionButtons.append(chip)
            }
            let totalRows = (visibleOpts.count + cols - 1) / cols
            cursorY += CGFloat(totalRows) * chipH + CGFloat(max(0, totalRows - 1)) * gap
        }

        if let fbLbl = quizFeedbackField {
            if !fbText.isEmpty {
                cursorY += 7.0
                let fbH = measureTextHeight(fbText, font: NSFont.systemFont(ofSize: 11.5, weight: .semibold), maxWidth: innerW, maxLines: 3)
                fbLbl.stringValue = fbText
                fbLbl.preferredMaxLayoutWidth = innerW
                if let corr = quiz.feedback?.correct {
                    fbLbl.textColor = corr
                        ? NSColor(calibratedRed: 0.36, green: 0.94, blue: 0.62, alpha: 1.0)
                        : NSColor(calibratedRed: 1.0, green: 0.48, blue: 0.44, alpha: 1.0)
                } else {
                    fbLbl.textColor = pillState.style.badgeTextColor
                }
                fbLbl.frame = NSRect(x: innerPad, y: cursorY, width: innerW, height: fbH)
                fbLbl.isHidden = false
                cursorY += fbH
            } else {
                fbLbl.isHidden = true
            }
        }

        cursorY += innerPad
        return cursorY
    }

    private func layoutInteractiveCard() -> NSSize {
        let _ = ensureTutorPanel()
        guard let glass = pillGlassView,
              let tint = pillTintLayer,
              let content = pillContentView,
              let dot = statusDotView,
              let badgeLbl = badgeField,
              let stopBtn = stopButton,
              let pTrack = progressTrackLayer,
              let pFill = progressFillLayer,
              let bodyLbl = bodyField,
              let feynmanBox = feynmanContainerView,
              let feynmanLbl = feynmanTitleField,
              let feynmanBtn = feynmanDoneButton,
              let quizBox = quizContainerView,
              let prevBtn = prevButton,
              let explainBtn = explainButton,
              let pauseBtn = pauseButton,
              let askBtn = askButton,
              let nextBtn = nextButton,
              let cdTrack = countdownTrackLayer,
              let cdFill = countdownFillLayer else {
            return NSSize(width: cardWidth, height: 120)
        }

        let style = pillState.effectiveStyle
        let isDoubt = pillState.isDoubtActive
        let padX: CGFloat = 14.0
        let contentW = cardWidth - padX * 2.0
        var y: CGFloat = 12.0

        // 1. Header Row
        dot.frame = NSRect(x: padX, y: y + 6.0, width: 8.0, height: 8.0)
        updateStatusDotAppearance()

        badgeLbl.stringValue = formatHeaderBadge()
        badgeLbl.textColor = style.badgeTextColor
        badgeLbl.frame = NSRect(x: padX + 14.0, y: y + 2.0, width: contentW - 42.0, height: 16.0)

        stopBtn.frame = NSRect(x: cardWidth - padX - 22.0, y: y - 1.0, width: 22.0, height: 22.0)
        stopBtn.attributedTitle = styledButtonTitle("✕", size: 11.0, weight: .bold, color: NSColor.white.withAlphaComponent(0.86))
        y += 22.0

        // Tiny Linear Progress Bar
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if let idx = pillState.stepIndex, let total = pillState.totalSteps, total > 0 {
            y += 5.0
            let frac = min(1.0, max(0.0, CGFloat(idx + 1) / CGFloat(total)))
            pTrack.isHidden = false
            pTrack.frame = CGRect(x: padX, y: y, width: contentW, height: 3.0)
            pFill.frame = CGRect(x: 0, y: 0, width: contentW * frac, height: 3.0)
            pFill.backgroundColor = style.pillBorderColor.cgColor
            y += 3.0
        } else {
            pTrack.isHidden = true
        }
        CATransaction.commit()

        // 2. Body Text (with optional V3 active-beat highlight_phrase)
        let bodyText = pillState.label.trimmingCharacters(in: .whitespacesAndNewlines)
        let highlightPhrase = pillState.highlightPhrase.trimmingCharacters(in: .whitespacesAndNewlines)
        if !bodyText.isEmpty || !highlightPhrase.isEmpty {
            y += 9.0
            let (attrBody, measureStr) = buildBodyAttributedString(
                bodyText: bodyText,
                highlightPhrase: highlightPhrase,
                accentColor: style.badgeTextColor
            )
            let bodyH = measureTextHeight(
                measureStr,
                font: NSFont.systemFont(ofSize: 13.0, weight: .semibold),
                maxWidth: contentW,
                maxLines: 6
            )
            bodyLbl.attributedStringValue = attrBody
            bodyLbl.preferredMaxLayoutWidth = contentW
            bodyLbl.frame = NSRect(x: padX, y: y, width: contentW, height: bodyH)
            bodyLbl.isHidden = false
            y += bodyH
        } else {
            bodyLbl.stringValue = ""
            bodyLbl.isHidden = true
        }

        // 2.5. Voice Feynman Check-In Strip (V3)
        if pillState.feynmanMode {
            y += 9.0
            let feynmanH: CGFloat = 58.0
            feynmanBox.isHidden = false
            feynmanBox.frame = NSRect(x: padX, y: y, width: contentW, height: feynmanH)
            let fPad: CGFloat = 10.0
            let doneW: CGFloat = 114.0
            feynmanLbl.stringValue = formatFeynmanTitle()
            feynmanLastDisplayedSec = Int(ceil(max(0.0, pillState.feynmanRemainingSeconds)))
            feynmanLbl.frame = NSRect(x: fPad, y: 11.0, width: contentW - fPad * 2.0 - doneW - 8.0, height: 16.0)
            feynmanBtn.frame = NSRect(x: contentW - fPad - doneW, y: 7.0, width: doneW, height: 24.0)
            feynmanBtn.attributedTitle = styledButtonTitle("Done Speaking ✓", size: 11.0, weight: .bold, color: .white)
            updateFeynmanAudioMeterVisual()
            y += feynmanH
        } else {
            feynmanBox.isHidden = true
        }

        // 3. Optional Micro-Quiz Row (Tier 2)
        let quizH = rebuildQuizUI(in: quizBox, contentWidth: contentW)
        if quizH > 0.0 {
            y += 9.0
            quizBox.frame = NSRect(x: padX, y: y, width: contentW, height: quizH)
            y += quizH
        }

        // 4. Action Toolbar Row
        y += 11.0
        let btnH: CGFloat = 28.0
        let gap: CGFloat = isDoubt && pillState.showAsk ? 5.0 : 6.0

        let prevW: CGFloat = isDoubt && pillState.showAsk ? 28.0 : 30.0
        prevBtn.frame = NSRect(x: padX, y: y, width: prevW, height: btnH)
        prevBtn.attributedTitle = styledButtonTitle("←", size: 13.0, weight: .bold, color: .white)
        prevBtn.isEnabled = pillState.hasPrev

        let explainW: CGFloat
        let pauseW: CGFloat
        let askW: CGFloat
        let nextW: CGFloat
        if isDoubt {
            if pillState.showAsk {
                explainW = 84.0
                pauseW = 76.0
                askW = 54.0
                nextW = 66.0
            } else {
                explainW = 120.0
                pauseW = 84.0
                askW = 0.0
                nextW = 76.0
            }
        } else {
            explainW = pillState.showAsk ? 108.0 : 134.0
            pauseW = 30.0
            askW = 60.0
            nextW = 76.0
        }

        explainBtn.frame = NSRect(x: prevBtn.frame.maxX + gap, y: y, width: explainW, height: btnH)
        explainBtn.attributedTitle = styledButtonTitle(formatExplainTitle(), size: 11.5, weight: .semibold, color: .white)
        explainBtn.isEnabled = pillState.canExplain
        explainBtn.normalBgColor = style.ringColor(alpha: 0.14)
        explainBtn.highlightBgColor = style.ringColor(alpha: 0.30)
        explainBtn.normalBorderColor = style.ringColor(alpha: 0.35)
        explainBtn.highlightBorderColor = style.pillBorderColor

        pauseBtn.frame = NSRect(x: explainBtn.frame.maxX + gap, y: y, width: pauseW, height: btnH)
        if isDoubt {
            pauseBtn.attributedTitle = styledButtonTitle("▶ Resume", size: 11.5, weight: .bold, color: .white)
            pauseBtn.normalBgColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 0.32)
            pauseBtn.highlightBgColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 0.52)
            pauseBtn.normalBorderColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 0.88)
        } else {
            let pauseGlyph = pillState.paused ? "▶" : "⏸"
            pauseBtn.attributedTitle = styledButtonTitle(pauseGlyph, size: 12.0, weight: .semibold, color: .white)
            if pillState.paused {
                pauseBtn.normalBgColor = NSColor.systemOrange.withAlphaComponent(0.28)
                pauseBtn.normalBorderColor = NSColor.systemOrange.withAlphaComponent(0.75)
            } else {
                pauseBtn.normalBgColor = NSColor.white.withAlphaComponent(0.11)
                pauseBtn.normalBorderColor = NSColor.white.withAlphaComponent(0.18)
            }
        }

        if pillState.showAsk {
            askBtn.isHidden = false
            askBtn.frame = NSRect(x: pauseBtn.frame.maxX + gap, y: y, width: askW, height: btnH)
            askBtn.attributedTitle = styledButtonTitle("🎙 Ask", size: 11.0, weight: .semibold, color: .white)
        } else {
            askBtn.isHidden = true
        }

        nextBtn.frame = NSRect(x: cardWidth - padX - nextW, y: y, width: nextW, height: btnH)
        let nextTitle = pillState.hasNext ? "Next →" : "Done ✓"
        nextBtn.attributedTitle = styledButtonTitle(nextTitle, size: 12.0, weight: .bold, color: .white)
        nextBtn.normalBgColor = style.ringColor(alpha: 0.28)
        nextBtn.highlightBgColor = style.ringColor(alpha: 0.46)
        nextBtn.normalBorderColor = style.pillBorderColor
        nextBtn.highlightBorderColor = NSColor.white.withAlphaComponent(0.85)

        // Thin countdown bar on bottom edge of Next button
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let barH: CGFloat = 2.5
        // Button layer is non-flipped (y=0 is bottom edge)
        cdTrack.frame = CGRect(x: 0, y: 0, width: nextW, height: barH)
        cdFill.backgroundColor = style.dotColor.cgColor
        if countdownTotal > 0.0 {
            let frac = CGFloat(min(1.0, max(0.0, countdownRemaining / countdownTotal)))
            cdTrack.isHidden = false
            cdFill.frame = CGRect(x: 0, y: 0, width: nextW * frac, height: barH)
        } else {
            cdTrack.isHidden = true
            cdFill.frame = CGRect(x: 0, y: 0, width: 0, height: barH)
        }
        CATransaction.commit()

        y += btnH + 12.0
        let totalH = min(500.0, max(86.0, ceil(y)))
        let cardSize = NSSize(width: cardWidth, height: totalH)

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        glass.frame = NSRect(origin: .zero, size: cardSize)
        glass.layer?.borderColor = style.pillBorderColor.cgColor
        glass.maskImage = makeRoundedMaskImage(size: cardSize, cornerRadius: cardCornerRadius)
        tint.frame = NSRect(origin: .zero, size: cardSize)
        tint.backgroundColor = style.cardTintColor.cgColor
        content.frame = NSRect(origin: .zero, size: cardSize)
        CATransaction.commit()

        return cardSize
    }

    private func updateStatusDotAppearance() {
        guard let dot = statusDotView else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if pillState.isDoubtActive {
            let pulse = 0.5 + 0.5 * sin(speakingDotPhase)
            dot.layer?.backgroundColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 1.0).cgColor
            dot.layer?.opacity = Float(0.42 + 0.58 * pulse)
        } else if pillState.paused {
            dot.layer?.backgroundColor = NSColor.systemOrange.cgColor
            dot.layer?.opacity = 1.0
        } else if pillState.speaking || pillState.feynmanMode {
            let pulse = 0.5 + 0.5 * sin(speakingDotPhase)
            dot.layer?.backgroundColor = NSColor(calibratedRed: 0.24, green: 0.96, blue: 0.68, alpha: 1.0).cgColor
            dot.layer?.opacity = Float(0.45 + 0.55 * pulse)
        } else {
            dot.layer?.backgroundColor = pillState.effectiveStyle.badgeTextColor.withAlphaComponent(0.70).cgColor
            dot.layer?.opacity = 0.85
        }
        CATransaction.commit()
    }

    private func updateCountdownBarVisual() {
        guard let nextBtn = nextButton,
              let cdTrack = countdownTrackLayer,
              let cdFill = countdownFillLayer else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if countdownTotal > 0.0 {
            let frac = CGFloat(min(1.0, max(0.0, countdownRemaining / countdownTotal)))
            cdTrack.isHidden = false
            cdFill.frame = CGRect(x: 0, y: 0, width: nextBtn.bounds.width * frac, height: cdTrack.bounds.height)
        } else {
            cdTrack.isHidden = true
        }
        CATransaction.commit()
    }

    // MARK: - Smart Non-Occluding Placement & Edge Clamping

    private func primaryScreenHeight() -> CGFloat {
        (NSScreen.screens.first ?? NSScreen.main)?.frame.height ?? 900.0
    }

    private func appKitRectToCG(_ rect: NSRect) -> CGRect {
        let ph = primaryScreenHeight()
        return CGRect(
            x: rect.minX,
            y: ph - rect.maxY,
            width: rect.width,
            height: rect.height
        )
    }

    private func cgRectToAppKit(_ rect: CGRect) -> NSRect {
        let ph = primaryScreenHeight()
        return NSRect(
            x: rect.minX,
            y: ph - rect.maxY,
            width: rect.width,
            height: rect.height
        )
    }

    private func computeSmartPillCGRect(cardSize: NSSize, screen: NSScreen) -> CGRect {
        let safeCG = appKitRectToCG(screen.visibleFrame).insetBy(dx: 14.0, dy: 14.0)
        let pillW = min(cardSize.width, max(120.0, safeCG.width))
        let pillH = min(cardSize.height, max(80.0, safeCG.height))

        let tx = lastTargetCGPoint.x
        let ty = lastTargetCGPoint.y

        let excl: CGRect
        if let box = lastTargetBoxSize {
            excl = CGRect(
                x: tx - box.width / 2.0 - 14.0,
                y: ty - box.height / 2.0 - 14.0,
                width: box.width + 28.0,
                height: box.height + 28.0
            )
        } else {
            excl = CGRect(
                x: tx - 34.0,
                y: ty - 34.0,
                width: 68.0,
                height: 68.0
            )
        }

        let gap: CGFloat = 12.0
        let rightX = (lastTargetBoxSize != nil) ? max(excl.minX, excl.maxX - pillW) : (excl.maxX + gap)
        let leftX = (lastTargetBoxSize != nil) ? excl.minX : (excl.minX - pillW - gap)

        // 4 primary non-occluding candidates: Below-Right, Below-Left, Above-Right, Above-Left
        let candidates: [CGRect] = [
            CGRect(x: rightX, y: excl.maxY + gap, width: pillW, height: pillH),
            CGRect(x: leftX, y: excl.maxY + gap, width: pillW, height: pillH),
            CGRect(x: rightX, y: excl.minY - pillH - gap, width: pillW, height: pillH),
            CGRect(x: leftX, y: excl.minY - pillH - gap, width: pillW, height: pillH),
        ]

        func clampToSafe(_ r: CGRect) -> CGRect {
            let maxX = max(safeCG.minX, safeCG.maxX - r.width)
            let maxY = max(safeCG.minY, safeCG.maxY - r.height)
            return CGRect(
                x: min(max(r.minX, safeCG.minX), maxX),
                y: min(max(r.minY, safeCG.minY), maxY),
                width: r.width,
                height: r.height
            )
        }

        // First pass: ideal fit completely inside safeCG AND non-overlapping excl
        for cand in candidates {
            if safeCG.contains(cand) && !cand.intersects(excl) {
                return cand
            }
        }

        // Second pass: clamped candidate that still avoids excl
        for cand in candidates {
            let clamped = clampToSafe(cand)
            if !clamped.intersects(excl) {
                return clamped
            }
        }

        // Fallback for huge bounding boxes: Bottom-Center vs Top-Center (pick minimal overlap)
        let bottomCenter = clampToSafe(CGRect(x: safeCG.midX - pillW / 2.0, y: safeCG.maxY - pillH, width: pillW, height: pillH))
        let topCenter = clampToSafe(CGRect(x: safeCG.midX - pillW / 2.0, y: safeCG.minY, width: pillW, height: pillH))

        func overlapArea(_ a: CGRect, _ b: CGRect) -> CGFloat {
            let inter = a.intersection(b)
            return inter.isNull ? 0.0 : (inter.width * inter.height)
        }

        return overlapArea(bottomCenter, excl) <= overlapArea(topCenter, excl) ? bottomCenter : topCenter
    }

    private func emitPillBounds(forAppKitFrame frame: NSRect) {
        let cg = appKitRectToCG(frame)
        emitJSON([
            "event": "pill_bounds",
            "x": (Double(cg.origin.x) * 100.0).rounded() / 100.0,
            "y": (Double(cg.origin.y) * 100.0).rounded() / 100.0,
            "w": (Double(cg.width) * 100.0).rounded() / 100.0,
            "h": (Double(cg.height) * 100.0).rounded() / 100.0,
        ])
    }

    private func relayoutAndPositionPill(animated: Bool, repositionForTarget: Bool) {
        let panel = ensureTutorPanel()
        let cardSize = layoutInteractiveCard()
        let screen = lastTargetScreen ?? NSScreen.main ?? NSScreen.screens.first
        let targetAppKitFrame: NSRect

        if repositionForTarget || !pillVisible, let scr = screen {
            let targetCG = computeSmartPillCGRect(cardSize: cardSize, screen: scr)
            targetAppKitFrame = cgRectToAppKit(targetCG)
        } else if let scr = screen {
            // Keep current top-left anchor while resizing height cleanly & clamping inside visibleFrame
            let curCG = appKitRectToCG(panel.frame)
            let safeCG = appKitRectToCG(scr.visibleFrame).insetBy(dx: 14.0, dy: 14.0)
            let maxX = max(safeCG.minX, safeCG.maxX - cardSize.width)
            let maxY = max(safeCG.minY, safeCG.maxY - cardSize.height)
            let nextCG = CGRect(
                x: min(max(curCG.minX, safeCG.minX), maxX),
                y: min(max(curCG.minY, safeCG.minY), maxY),
                width: cardSize.width,
                height: cardSize.height
            )
            targetAppKitFrame = cgRectToAppKit(nextCG)
        } else {
            targetAppKitFrame = NSRect(origin: panel.frame.origin, size: cardSize)
        }

        programmaticPanelMoveDepth += 1
        if !pillVisible {
            panel.alphaValue = 0.0
            panel.setFrame(targetAppKitFrame, display: true)
            panel.orderFrontRegardless()
            pillVisible = true
            registerTourHotKeys()
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.22
                ctx.timingFunction = CAMediaTimingFunction(name: .easeOut)
                panel.animator().alphaValue = 1.0
            }, completionHandler: { [weak self] in
                guard let self = self else { return }
                self.programmaticPanelMoveDepth = max(0, self.programmaticPanelMoveDepth - 1)
                self.reconcilePillHoverState()
            })
        } else if animated {
            NSAnimationContext.runAnimationGroup({ ctx in
                ctx.duration = 0.30
                ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
                panel.animator().setFrame(targetAppKitFrame, display: true)
            }, completionHandler: { [weak self] in
                guard let self = self else { return }
                self.programmaticPanelMoveDepth = max(0, self.programmaticPanelMoveDepth - 1)
                self.reconcilePillHoverState()
            })
        } else {
            panel.setFrame(targetAppKitFrame, display: true)
            programmaticPanelMoveDepth = max(0, programmaticPanelMoveDepth - 1)
        }

        reconcilePillHoverState()
        emitPillBounds(forAppKitFrame: targetAppKitFrame)
    }

    private func hideTutorPanel(immediate: Bool) {
        unregisterTourHotKeys()
        if isPillHovered {
            isPillHovered = false
            emitJSON([
                "event": "pill_hover",
                "hovered": false,
            ])
        }
        countdownTotal = 0.0
        countdownRemaining = 0.0
        guard let panel = tutorPanel else {
            pillVisible = false
            return
        }
        if immediate || !pillVisible {
            panel.orderOut(nil)
            panel.alphaValue = 1.0
            pillVisible = false
            return
        }
        pillVisible = false
        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.16
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            panel.animator().alphaValue = 0.0
        }, completionHandler: { [weak self] in
            guard let self = self, !self.pillVisible else { return }
            self.tutorPanel?.orderOut(nil)
            self.tutorPanel?.alphaValue = 1.0
        })
    }

    // MARK: - Pill Button & Hover Event Emitters

    private func emitPillAction(_ action: String, extra: [String: Any] = [:]) {
        var payload: [String: Any] = [
            "action": action,
            "step_id": pillState.stepId,
        ]
        if let idx = pillState.stepIndex {
            payload["step_index"] = idx
        }
        for (k, v) in extra {
            payload[k] = v
        }
        emitJSON(payload)
    }

    private func handlePillHoverChanged(_ hovered: Bool) {
        guard pillVisible else { return }
        if isPillHovered == hovered { return }
        isPillHovered = hovered
        emitJSON([
            "event": "pill_hover",
            "hovered": hovered,
        ])
    }

    private func reconcilePillHoverState() {
        guard pillVisible, let panel = tutorPanel else { return }
        let actualInside = panel.frame.contains(NSEvent.mouseLocation)
        if actualInside != isPillHovered {
            handlePillHoverChanged(actualInside)
        }
    }

    @objc private func onPrevClicked() {
        guard pillState.hasPrev else { return }
        emitPillAction("prev")
    }

    @objc private func onExplainClicked() {
        guard pillState.canExplain else { return }
        emitPillAction("explain", extra: ["depth": pillState.explainDepth + 1])
    }

    @objc private func onPauseResumeClicked() {
        let act = (pillState.paused || pillState.isDoubtActive) ? "resume" : "pause"
        emitPillAction(act)
    }

    @objc private func onFeynmanDoneClicked() {
        emitPillAction("feynman_done")
    }

    @objc private func onAskClicked() {
        emitPillAction("ask")
    }

    @objc private func onNextClicked() {
        emitPillAction("next")
    }

    @objc private func onStopClicked() {
        emitPillAction("stop")
    }

    @objc private func onQuizOptionClicked(_ sender: NSButton) {
        emitPillAction("quiz_answer", extra: ["choice_index": sender.tag])
    }

    // MARK: - Tier 2 Global Tour Hotkeys (Carbon RegisterEventHotKey, ONLY while pill visible)

    private func registerTourHotKeys() {
        guard tourHotKeyRefs.isEmpty else { return }
        gPointerHotKeyDelegate = self

        if !hotKeyHandlerInstalled {
            var spec = EventTypeSpec(
                eventClass: OSType(kEventClassKeyboard),
                eventKind: UInt32(kEventHotKeyPressed)
            )
            let installErr = InstallEventHandler(
                GetApplicationEventTarget(),
                pointerHotKeyHandler,
                1,
                &spec,
                nil,
                &hotKeyHandlerRef
            )
            if installErr == noErr {
                hotKeyHandlerInstalled = true
            }
        }

        let signature = OSType(0x50545254) // 'PTRT' (distinct from PerlaHUD 'PRLA')
        // NEVER hijack bare Escape: all tour shortcuts require Option (⌥) modifier
        let bindings: [(UInt32, UInt32, UInt32)] = [
            (1, UInt32(kVK_RightArrow), UInt32(optionKey)), // ⌥→ -> next
            (2, UInt32(kVK_LeftArrow), UInt32(optionKey)),  // ⌥← -> prev
            (3, UInt32(kVK_ANSI_E), UInt32(optionKey)),     // ⌥E -> explain
            (4, UInt32(kVK_ANSI_P), UInt32(optionKey)),     // ⌥P -> pause / resume
            (5, UInt32(kVK_Escape), UInt32(optionKey)),     // ⌥Esc -> stop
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
                tourHotKeyRefs.append(validRef)
            }
        }
    }

    private func unregisterTourHotKeys() {
        guard !tourHotKeyRefs.isEmpty else { return }
        for ref in tourHotKeyRefs {
            UnregisterEventHotKey(ref)
        }
        tourHotKeyRefs.removeAll()
    }

    func handleTourHotKey(id: UInt32) {
        guard pillVisible else { return }
        switch id {
        case 1:
            onNextClicked()
        case 2:
            onPrevClicked()
        case 3:
            onExplainClicked()
        case 4:
            onPauseResumeClicked()
        case 5:
            onStopClicked()
        default:
            break
        }
    }

    // MARK: - Coordinate Resolution

    // Map global top-left CGWindow coordinates onto the matching NSScreen and its flipped local view space.
    private func resolveScreenAndLocalPoint(cgX: Double, cgY: Double) -> (screen: NSScreen, localPoint: CGPoint)? {
        let screens = NSScreen.screens
        guard let primary = screens.first ?? NSScreen.main else { return nil }
        let primaryHeight = primary.frame.height
        let pt = CGPoint(x: cgX, y: cgY)

        func cgRect(for s: NSScreen) -> CGRect {
            CGRect(
                x: s.frame.minX,
                y: primaryHeight - s.frame.maxY,
                width: s.frame.width,
                height: s.frame.height
            )
        }

        var chosen: NSScreen = primary
        var chosenRect: CGRect = cgRect(for: primary)
        var bestDistSq: CGFloat = .greatestFiniteMagnitude

        for s in screens {
            let r = cgRect(for: s)
            if r.contains(pt) {
                chosen = s
                chosenRect = r
                break
            }
            let clampedX = min(max(pt.x, r.minX), r.maxX)
            let clampedY = min(max(pt.y, r.minY), r.maxY)
            let dx = pt.x - clampedX
            let dy = pt.y - clampedY
            let distSq = dx * dx + dy * dy
            if distSq < bestDistSq {
                bestDistSq = distSq
                chosen = s
                chosenRect = r
            }
        }

        let rawLocalX = pt.x - chosenRect.minX
        let rawLocalY = pt.y - chosenRect.minY
        let clampedLocalX = min(max(2.0, rawLocalX), max(2.0, chosenRect.width - 2.0))
        let clampedLocalY = min(max(2.0, rawLocalY), max(2.0, chosenRect.height - 2.0))
        return (chosen, CGPoint(x: clampedLocalX, y: clampedLocalY))
    }

    private func currentScreenCGOrigin() -> CGPoint {
        let ph = primaryScreenHeight()
        if currentScreenFrame != .zero {
            return CGPoint(x: currentScreenFrame.minX, y: ph - currentScreenFrame.maxY)
        }
        if let scr = lastTargetScreen ?? NSScreen.main ?? NSScreen.screens.first {
            return CGPoint(x: scr.frame.minX, y: ph - scr.frame.maxY)
        }
        return .zero
    }

    // MARK: - Animation Loop & Lifecycle

    private func startAnimationTimer() {
        guard animTimer == nil else { return }
        lastTickMediaTime = CACurrentMediaTime()
        let timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            let now = CACurrentMediaTime()
            let dt = min(0.1, max(0.0, now - self.lastTickMediaTime))
            self.lastTickMediaTime = now

            if self.pillVisible {
                self.reconcilePillHoverState()
                let shouldPulse = self.pillState.isDoubtActive || self.pillState.feynmanMode || (self.pillState.speaking && !self.pillState.paused)
                if shouldPulse {
                    self.speakingDotPhase = (self.speakingDotPhase + CGFloat(dt) * 6.0)
                        .truncatingRemainder(dividingBy: .pi * 2.0)
                    self.updateStatusDotAppearance()
                }
                if self.pillState.feynmanMode {
                    if !self.pillState.paused && self.pillState.feynmanRemainingSeconds > 0.0 {
                        self.pillState.feynmanRemainingSeconds = max(0.0, self.pillState.feynmanRemainingSeconds - dt)
                        let secInt = Int(ceil(self.pillState.feynmanRemainingSeconds))
                        if secInt != self.feynmanLastDisplayedSec {
                            self.feynmanLastDisplayedSec = secInt
                            self.feynmanTitleField?.stringValue = self.formatFeynmanTitle()
                        }
                    }
                    let targetLvl = min(1.0, max(0.0, self.pillState.audioLevel))
                    let smooth = min(1.0, dt * 16.0)
                    self.displayedAudioLevel += (targetLvl - self.displayedAudioLevel) * smooth
                    self.updateFeynmanAudioMeterVisual()
                }
                if self.countdownTotal > 0.0 && !self.isPillHovered && !self.pillState.paused && !self.pillState.isDoubtActive {
                    self.countdownRemaining = max(0.0, self.countdownRemaining - dt)
                    self.updateCountdownBarVisual()
                }
            }

            if let view = self.overlayView {
                let finishedHiding = view.tick()
                if finishedHiding {
                    self.finishHidingWindow()
                }
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        animTimer = timer
    }

    private func stopAnimationTimer() {
        animTimer?.invalidate()
        animTimer = nil
    }

    private func cancelPendingTimers() {
        autoHideWork?.cancel()
        autoHideWork = nil
        tourStepWork?.cancel()
        tourStepWork = nil
    }

    private func finishHidingWindow() {
        stopAnimationTimer()
        overlayView?.clearAnnotations()
        overlayView?.resetPointerTarget()
        window?.orderOut(nil)
        hideTutorPanel(immediate: true)
        isVisible = false
        if exitAfterHide {
            NSApp.terminate(nil)
        }
    }

    private func scheduleAutoHide(after seconds: Double) {
        autoHideWork?.cancel()
        autoHideWork = nil
        guard seconds > 0.0 else { return }
        let clamped = min(max(0.2, seconds), 30.0)
        let work = DispatchWorkItem { [weak self] in
            self?.beginSmoothHide()
        }
        autoHideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + clamped, execute: work)
    }

    private func beginSmoothHide() {
        autoHideWork?.cancel()
        autoHideWork = nil
        hideTutorPanel(immediate: false)
        guard isVisible, let view = overlayView else {
            finishHidingWindow()
            return
        }
        view.beginHide()
        startAnimationTimer()
    }

    private func showPoint(
        x: Double,
        y: Double,
        badge: String,
        label: String,
        style: PointerStyle,
        glide: Double,
        interactive: Bool,
        boxSize: CGSize?,
        dimBackdrop: CGFloat
    ) {
        guard x.isFinite, y.isFinite else { return }
        guard let resolved = resolveScreenAndLocalPoint(cgX: x, cgY: y) else { return }

        let previousScreen = currentScreenFrame
        let (win, view) = ensureWindow(for: resolved.screen)
        let screenSwitched = isVisible && previousScreen != resolved.screen.frame
        let treatAsFresh = (!isVisible) || screenSwitched

        lastTargetCGPoint = CGPoint(x: x, y: y)
        lastTargetBoxSize = boxSize
        lastTargetScreen = resolved.screen

        view.moveTo(
            localPos: resolved.localPoint,
            badge: badge,
            label: label,
            style: style,
            glide: glide,
            wasHidden: treatAsFresh,
            interactive: interactive,
            boxSize: boxSize,
            dimBackdrop: dimBackdrop
        )

        if !isVisible {
            win.orderFrontRegardless()
            isVisible = true
        }
        startAnimationTimer()
    }

    // MARK: - Command Dispatch

    private func setCountdown(_ seconds: Double) {
        if seconds.isFinite && seconds > 0.0 {
            countdownTotal = min(seconds, 60.0)
            countdownRemaining = countdownTotal
        } else {
            countdownTotal = 0.0
            countdownRemaining = 0.0
        }
    }

    private func handleCommand(_ cmd: PointerCommand) {
        let action = cmd.cmd.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        switch action {
        case "point":
            tourGeneration &+= 1
            cancelPendingTimers()
            guard let x = cmd.x, let y = cmd.y, x.isFinite, y.isFinite else { return }
            let baseStyle = PointerStyle(raw: cmd.style)
            let isDoubt = (cmd.doubt_mode ?? false) || baseStyle == .doubt
            let style: PointerStyle = isDoubt ? .doubt : baseStyle
            let label = (cmd.label ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let rawBadge = (cmd.badge ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let interactive = cmd.interactive ?? false
            let boxSize = parseBoxSize(cmd.box)
            let dimAlpha = clampDimBackdrop(cmd.dim_backdrop)
            let glide = cmd.glide ?? 0.65

            if interactive {
                let badge = rawBadge
                showPoint(
                    x: x,
                    y: y,
                    badge: badge,
                    label: label,
                    style: style,
                    glide: glide,
                    interactive: true,
                    boxSize: boxSize,
                    dimBackdrop: dimAlpha
                )

                if cmd.annotationsPresent {
                    overlayView?.setAnnotations(cmd.annotations ?? [], screenCGOrigin: currentScreenCGOrigin())
                }

                pillState.stepId = (cmd.step_id ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                pillState.stepIndex = cmd.step_index
                pillState.totalSteps = cmd.total_steps
                pillState.badge = badge
                pillState.label = label
                pillState.style = baseStyle
                pillState.speaking = cmd.speaking ?? false
                pillState.paused = cmd.paused ?? false
                pillState.explainDepth = max(0, cmd.explain_depth ?? 0)
                pillState.maxExplainDepth = max(0, cmd.max_explain_depth ?? 0)
                pillState.explainBtnTitle = (cmd.explain_btn_title ?? "Explain").trimmingCharacters(in: .whitespacesAndNewlines)
                pillState.allowDynamicExplain = cmd.allow_dynamic_explain ?? false
                pillState.hasPrev = cmd.has_prev ?? false
                pillState.hasNext = cmd.has_next ?? true
                pillState.autoAdvanceSeconds = max(0.0, cmd.auto_advance_s ?? 0.0)
                pillState.showAsk = cmd.show_ask ?? false
                pillState.quiz = cmd.quiz
                pillState.doubtMode = cmd.doubt_mode ?? (baseStyle == .doubt)
                pillState.feynmanMode = cmd.feynman_mode ?? false
                let rawFeynmanS = cmd.feynman_remaining_s ?? 0.0
                pillState.feynmanRemainingSeconds = (rawFeynmanS.isFinite && rawFeynmanS > 0.0) ? min(rawFeynmanS, 300.0) : 0.0
                let rawLevel = cmd.audio_level ?? 0.0
                pillState.audioLevel = rawLevel.isFinite ? min(1.0, max(0.0, rawLevel)) : 0.0
                displayedAudioLevel = pillState.audioLevel
                pillState.highlightPhrase = (cmd.highlight_phrase ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                setCountdown(pillState.autoAdvanceSeconds)

                relayoutAndPositionPill(animated: pillVisible, repositionForTarget: true)

                // In interactive mode, duration <= 0 (or nil) stays visible until next command or `hide`
                if let dur = cmd.duration, dur.isFinite, dur > 0.0 {
                    scheduleAutoHide(after: dur)
                }
            } else {
                hideTutorPanel(immediate: true)
                let badge = rawBadge.isEmpty ? (label.isEmpty ? "" : style.defaultBadge) : rawBadge
                let duration = cmd.duration ?? 4.5
                showPoint(
                    x: x,
                    y: y,
                    badge: badge,
                    label: label,
                    style: style,
                    glide: glide,
                    interactive: false,
                    boxSize: boxSize,
                    dimBackdrop: dimAlpha
                )
                if cmd.annotationsPresent {
                    overlayView?.setAnnotations(cmd.annotations ?? [], screenCGOrigin: currentScreenCGOrigin())
                } else {
                    overlayView?.clearAnnotations()
                }
                if duration > 0.0 {
                    scheduleAutoHide(after: duration)
                } else if oneshotMode {
                    scheduleAutoHide(after: 4.5)
                }
            }

        case "update_pill":
            guard pillVisible else { return }
            if let v = cmd.label {
                pillState.label = v.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if let v = cmd.badge {
                pillState.badge = v.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if let v = cmd.step_id {
                pillState.stepId = v.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if let v = cmd.step_index {
                pillState.stepIndex = v
            }
            if let v = cmd.total_steps {
                pillState.totalSteps = v
            }
            if let v = cmd.style {
                pillState.style = PointerStyle(raw: v)
            }
            if let v = cmd.speaking {
                pillState.speaking = v
            }
            if let v = cmd.paused {
                pillState.paused = v
            }
            if let v = cmd.explain_depth {
                pillState.explainDepth = max(0, v)
            }
            if let v = cmd.max_explain_depth {
                pillState.maxExplainDepth = max(0, v)
            }
            if let v = cmd.explain_btn_title {
                pillState.explainBtnTitle = v.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            if let v = cmd.allow_dynamic_explain {
                pillState.allowDynamicExplain = v
            }
            if let v = cmd.has_prev {
                pillState.hasPrev = v
            }
            if let v = cmd.has_next {
                pillState.hasNext = v
            }
            if let v = cmd.auto_advance_s {
                pillState.autoAdvanceSeconds = max(0.0, v)
                setCountdown(pillState.autoAdvanceSeconds)
            }
            if let v = cmd.show_ask {
                pillState.showAsk = v
            }
            if cmd.quizPresent {
                pillState.quiz = cmd.quiz
            }
            if let v = cmd.doubt_mode {
                pillState.doubtMode = v
            }
            if let v = cmd.feynman_mode {
                pillState.feynmanMode = v
            }
            if let v = cmd.feynman_remaining_s, v.isFinite {
                pillState.feynmanRemainingSeconds = min(300.0, max(0.0, v))
            }
            if let v = cmd.audio_level, v.isFinite {
                pillState.audioLevel = min(1.0, max(0.0, v))
            }
            if let v = cmd.highlight_phrase {
                pillState.highlightPhrase = v.trimmingCharacters(in: .whitespacesAndNewlines)
            }
            // Keep Window A halo/arrow accent synced with doubt_mode / style without restarting glide
            if cmd.doubt_mode != nil || cmd.style != nil {
                overlayView?.setStyle(pillState.effectiveStyle)
            }
            // Update in-place WITHOUT restarting the pointer glide animation
            relayoutAndPositionPill(animated: false, repositionForTarget: false)

        case "update_annotations":
            let incoming = cmd.annotations ?? []
            if isVisible, let view = overlayView {
                view.setAnnotations(incoming, screenCGOrigin: currentScreenCGOrigin())
                startAnimationTimer()
            } else if !incoming.isEmpty, let scr = lastTargetScreen ?? NSScreen.main ?? NSScreen.screens.first {
                let (win, view) = ensureWindow(for: scr)
                view.setAnnotations(incoming, screenCGOrigin: currentScreenCGOrigin())
                view.showAnnotationsOnly()
                win.orderFrontRegardless()
                isVisible = true
                startAnimationTimer()
            }

        case "tour":
            tourGeneration &+= 1
            let gen = tourGeneration
            cancelPendingTimers()
            hideTutorPanel(immediate: true)
            overlayView?.clearAnnotations()

            guard let steps = cmd.steps, !steps.isEmpty else {
                beginSmoothHide()
                return
            }
            let defaultStyle = PointerStyle(raw: cmd.style)
            let cappedSteps = Array(steps.prefix(12))
            runTourStep(index: 0, steps: cappedSteps, defaultStyle: defaultStyle, generation: gen)

        case "hide":
            tourGeneration &+= 1
            cancelPendingTimers()
            overlayView?.clearAnnotations()
            beginSmoothHide()

        case "quit":
            tourGeneration &+= 1
            cancelPendingTimers()
            finishHidingWindow()
            NSApp.terminate(nil)

        default:
            break
        }
    }

    private func runTourStep(index: Int, steps: [PointerStep], defaultStyle: PointerStyle, generation: UInt64) {
        guard generation == tourGeneration else { return }
        if index >= steps.count {
            beginSmoothHide()
            return
        }

        let step = steps[index]
        let style = step.style != nil ? PointerStyle(raw: step.style) : defaultStyle
        let label = (step.label ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let rawBadge = (step.badge ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let defaultStepBadge = "PERLA · STEP \(index + 1) OF \(steps.count) (\(style.modeTag))"
        let badge = rawBadge.isEmpty ? defaultStepBadge : rawBadge
        let glide = step.glide ?? 0.70
        let duration = min(max(0.2, step.duration ?? 4.0), 30.0)

        if step.x.isFinite && step.y.isFinite {
            showPoint(
                x: step.x,
                y: step.y,
                badge: badge,
                label: label,
                style: style,
                glide: glide,
                interactive: false,
                boxSize: nil,
                dimBackdrop: 0.0
            )
        }

        let nextWork = DispatchWorkItem { [weak self] in
            self?.runTourStep(index: index + 1, steps: steps, defaultStyle: defaultStyle, generation: generation)
        }
        tourStepWork = nextWork
        DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: nextWork)
    }

    private func handleStdinEOF() {
        if oneshotMode {
            exitAfterHide = true
            let hasActiveWork = isVisible || pillVisible || autoHideWork != nil || tourStepWork != nil || animTimer != nil
            if !hasActiveWork {
                NSApp.terminate(nil)
            }
            return
        }
        finishHidingWindow()
        NSApp.terminate(nil)
    }

    private func startStdinReader() {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let decoder = JSONDecoder()
            while let line = readLine(strippingNewline: true) {
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.isEmpty { continue }
                if let data = trimmed.data(using: .utf8),
                   let command = try? decoder.decode(PointerCommand.self, from: data) {
                    DispatchQueue.main.async {
                        self?.handleCommand(command)
                    }
                }
            }
            // Stdin EOF: persistent mode exits immediately; --oneshot finishes active animation/tour first
            DispatchQueue.main.async {
                self?.handleStdinEOF()
            }
        }
    }
}

let oneshotMode = CommandLine.arguments.contains("--oneshot")
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
private let delegate = PointerAppDelegate(oneshotMode: oneshotMode)
app.delegate = delegate
app.run()
