"""Native multimodal vision (privacy-guarded) and zero-heavy-dep local document Q&A."""

from perla.vision.capture import capture_vision_image, resize_and_encode_image
from perla.vision.documents import (
    DocumentSummary,
    build_document_prompt,
    find_active_document_path,
    is_document_request,
    read_local_document,
)
from perla.vision.privacy import (
    VisionPrivacyDecision,
    check_active_screen_privacy,
    check_vision_privacy,
)
from perla.vision.screen_watcher import (
    LowTokenContext,
    LowTokenScreenWatcher,
    OCRTextBox,
    ScreenTrigger,
    build_low_token_screen_context,
    crop_roi_image,
    run_local_vision_ocr,
)
from perla.vision.vision_client import (
    VISION_DEFAULT_MODELS,
    VISION_FALLBACK_ORDER,
    VisionClient,
    VisionResult,
    build_vision_messages,
    resolve_vision_provider_chain,
)

__all__ = [
    "DocumentSummary",
    "LowTokenContext",
    "LowTokenScreenWatcher",
    "OCRTextBox",
    "ScreenTrigger",
    "VISION_DEFAULT_MODELS",
    "VISION_FALLBACK_ORDER",
    "VisionClient",
    "VisionPrivacyDecision",
    "VisionResult",
    "build_document_prompt",
    "build_low_token_screen_context",
    "build_vision_messages",
    "capture_vision_image",
    "check_active_screen_privacy",
    "check_vision_privacy",
    "crop_roi_image",
    "find_active_document_path",
    "is_document_request",
    "read_local_document",
    "resize_and_encode_image",
    "resolve_vision_provider_chain",
    "run_local_vision_ocr",
]
