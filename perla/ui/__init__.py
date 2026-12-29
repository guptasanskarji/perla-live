"""Native macOS Floating HUD, Visual Teaching Pointer & Guided Teaching Engine bridges."""

from perla.ui.anchor_tracker import (
    AnchorResolution,
    SelfHealingAnchorTracker,
    StepAnchor,
)
from perla.ui.guided_tour import (
    AudioPrefetchCache,
    GuidedBeat,
    GuidedStep,
    GuidedTeachingRunner,
    GuidedTourResult,
    format_concise_visual_cue,
    resolve_window_bounds,
)
from perla.ui.hud import PerlaHUD, resolve_ui_asset
from perla.ui.pointer import PerlaPointerOverlay
from perla.ui.universal_teacher import (
    UIElementCandidate,
    UniversalLessonPlan,
    check_explicit_teaching_privacy,
    discover_live_ui_elements,
    is_visual_teaching_request,
    plan_universal_lesson,
)

__all__ = [
    "AnchorResolution",
    "AudioPrefetchCache",
    "GuidedBeat",
    "GuidedStep",
    "GuidedTeachingRunner",
    "GuidedTourResult",
    "PerlaHUD",
    "PerlaPointerOverlay",
    "SelfHealingAnchorTracker",
    "StepAnchor",
    "UIElementCandidate",
    "UniversalLessonPlan",
    "check_explicit_teaching_privacy",
    "discover_live_ui_elements",
    "format_concise_visual_cue",
    "is_visual_teaching_request",
    "plan_universal_lesson",
    "resolve_ui_asset",
    "resolve_window_bounds",
]
