import AppKit
import Foundation
import QuartzCore

// MARK: - Stdin JSON IPC Protocol

private struct PointerStep: Decodable {
    let x: Double
    let y: Double
    let badge: String?
    let label: String?
    let duration: Double?
    let style: String?
    let glide: Double?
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
}

// MARK: - Visual Styles

private enum PointerStyle: String {
    case teach = "teach"
    case spotlight = "spotlight"
    case pilot = "pilot"

    init(raw: String?) {
        switch (raw ?? "teach").trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "pilot":
            self = .pilot
        case "spotlight":
            self = .spotlight
        default:
            self = .teach
        }
    }

    var isPilot: Bool { self == .pilot }

    var defaultBadge: String {
        isPilot ? "PERLA · PILOT MODE" : "PERLA · TEACH MODE"
    }

    var modeTag: String {
        isPilot ? "PILOT MODE" : "TEACH MODE"
    }

    func ringColor(alpha: CGFloat) -> NSColor {
        if isPilot {
            // Warm Coral / Amber (#FF8A3D)
            return NSColor(calibratedRed: 1.0, green: 0.54, blue: 0.24, alpha: alpha)
        }
        // Pearl-Cyan (#38DBFF)
        return NSColor(calibratedRed: 0.22, green: 0.86, blue: 1.0, alpha: alpha)
    }

    var haloColor: NSColor {
        ringColor(alpha: 0.22)
    }

    var dotColor: NSColor {
        if isPilot {
            return NSColor(calibratedRed: 1.0, green: 0.72, blue: 0.44, alpha: 0.95)
        }
        return NSColor(calibratedRed: 0.35, green: 0.94, blue: 1.0, alpha: 0.95)
    }

    var arrowFillColor: NSColor {
        if isPilot {
            return NSColor(calibratedRed: 1.0, green: 0.54, blue: 0.24, alpha: 1.0)
        }
        return NSColor(calibratedRed: 0.20, green: 0.86, blue: 1.0, alpha: 1.0)
    }

    var arrowGlowColor: NSColor {
        if isPilot {
            return NSColor(calibratedRed: 1.0, green: 0.48, blue: 0.16, alpha: 0.95)
        }
        return NSColor(calibratedRed: 0.15, green: 0.82, blue: 1.0, alpha: 0.95)
    }

    var pillFillColor: NSColor {
        if isPilot {
            return NSColor(calibratedRed: 0.11, green: 0.08, blue: 0.06, alpha: 0.92)
        }
        return NSColor(calibratedRed: 0.06, green: 0.09, blue: 0.14, alpha: 0.92)
    }

    var pillBorderColor: NSColor {
        if isPilot {
            return NSColor(calibratedRed: 1.0, green: 0.56, blue: 0.26, alpha: 0.88)
        }
        return NSColor(calibratedRed: 0.25, green: 0.86, blue: 1.0, alpha: 0.85)
    }

    var badgeTextColor: NSColor {
        if isPilot {
            return NSColor(calibratedRed: 1.0, green: 0.72, blue: 0.42, alpha: 1.0)
        }
        return NSColor(calibratedRed: 0.35, green: 0.92, blue: 1.0, alpha: 1.0)
    }
}

// MARK: - Click-Through Glowing Pointer & Sonar Ring View

private final class PerlaPointerOverlayView: NSView {
    private(set) var currentPos: CGPoint = CGPoint(x: 420, y: 420)
    private var startPos: CGPoint = CGPoint(x: 420, y: 420)
    private var targetPos: CGPoint = CGPoint(x: 420, y: 420)
    private var animStart: CFTimeInterval = CACurrentMediaTime()
    private var animDuration: CFTimeInterval = 0.65
    private var badgeText: String = ""
    private var labelText: String = ""
    private var style: PointerStyle = .teach
    private var pulsePhase: CGFloat = 0.0
    private var alphaLevel: CGFloat = 0.0
    private var targetAlpha: CGFloat = 0.0
    private var isHiding: Bool = false

    override var isFlipped: Bool { true } // Top-left origin matches CGWindow coordinates

    func setCurrentPos(_ pos: CGPoint) {
        currentPos = pos
        startPos = pos
        targetPos = pos
    }

    func moveTo(
        localPos: CGPoint,
        badge: String,
        label: String,
        style: PointerStyle,
        glide: CFTimeInterval,
        wasHidden: Bool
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

        if alphaLevel < targetAlpha {
            alphaLevel = min(targetAlpha, alphaLevel + 0.14)
        } else if alphaLevel > targetAlpha {
            alphaLevel = max(targetAlpha, alphaLevel - 0.10)
        }

        needsDisplay = true
        if isHiding && alphaLevel <= 0.01 {
            alphaLevel = 0.0
            isHiding = false
            return true
        }
        return false
    }

    override func draw(_ dirtyRect: NSRect) {
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.clear(bounds)
        guard alphaLevel > 0.005 else { return }

        ctx.saveGState()
        ctx.setAlpha(alphaLevel)

        let px = currentPos.x
        let py = currentPos.y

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

        // 3. Frosted Dark Glass Floating Callout Pill next to the pointer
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

        ctx.restoreGState()
    }
}

// MARK: - Overlay Window Controller & Stdin IPC Bridge

private final class PointerAppDelegate: NSObject, NSApplicationDelegate {
    private let oneshotMode: Bool
    private var window: NSWindow?
    private var overlayView: PerlaPointerOverlayView?
    private var currentScreenFrame: CGRect = .zero
    private var isVisible: Bool = false
    private var exitAfterHide: Bool = false

    private var animTimer: Timer?
    private var autoHideWork: DispatchWorkItem?
    private var tourStepWork: DispatchWorkItem?
    private var tourGeneration: UInt64 = 0

    init(oneshotMode: Bool) {
        self.oneshotMode = oneshotMode
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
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
        cancelPendingTimers()
        stopAnimationTimer()
    }

    @objc private func onScreenParametersChanged() {
        guard isVisible, let win = window, let view = overlayView else { return }
        if let screen = NSScreen.main ?? NSScreen.screens.first {
            win.setFrame(screen.frame, display: false)
            view.frame = CGRect(origin: .zero, size: screen.frame.size)
            currentScreenFrame = screen.frame
        }
    }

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

    private func startAnimationTimer() {
        guard animTimer == nil else { return }
        let timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            guard let self = self, let view = self.overlayView else { return }
            let finishedHiding = view.tick()
            if finishedHiding {
                self.finishHidingWindow()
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
        window?.orderOut(nil)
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
        glide: Double
    ) {
        guard x.isFinite, y.isFinite else { return }
        guard let resolved = resolveScreenAndLocalPoint(cgX: x, cgY: y) else { return }

        let previousScreen = currentScreenFrame
        let (win, view) = ensureWindow(for: resolved.screen)
        let screenSwitched = isVisible && previousScreen != resolved.screen.frame
        let treatAsFresh = (!isVisible) || screenSwitched

        view.moveTo(
            localPos: resolved.localPoint,
            badge: badge,
            label: label,
            style: style,
            glide: glide,
            wasHidden: treatAsFresh
        )

        if !isVisible {
            win.orderFrontRegardless()
            isVisible = true
        }
        startAnimationTimer()
    }

    private func handleCommand(_ cmd: PointerCommand) {
        let action = cmd.cmd.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        switch action {
        case "point":
            tourGeneration &+= 1
            cancelPendingTimers()
            guard let x = cmd.x, let y = cmd.y, x.isFinite, y.isFinite else { return }
            let style = PointerStyle(raw: cmd.style)
            let label = (cmd.label ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let rawBadge = (cmd.badge ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let badge = rawBadge.isEmpty ? (label.isEmpty ? "" : style.defaultBadge) : rawBadge
            let glide = cmd.glide ?? 0.65
            let duration = cmd.duration ?? 4.5

            showPoint(x: x, y: y, badge: badge, label: label, style: style, glide: glide)
            if duration > 0.0 {
                scheduleAutoHide(after: duration)
            } else if oneshotMode {
                scheduleAutoHide(after: 4.5)
            }

        case "tour":
            tourGeneration &+= 1
            let gen = tourGeneration
            cancelPendingTimers()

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
            showPoint(x: step.x, y: step.y, badge: badge, label: label, style: style, glide: glide)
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
            let hasActiveWork = isVisible || autoHideWork != nil || tourStepWork != nil || animTimer != nil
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
