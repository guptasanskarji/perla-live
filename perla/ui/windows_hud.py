"""Lightweight pure-stdlib Tkinter Living Pearl Orb HUD for Windows 10/11 (~15 MB RAM).

Speaks the exact same JSONL stdin/stdout IPC protocol as `ui/perla-hud`:
  - stdin  (Python -> HUD): {"state", "title", "subtitle", "level", "mode", "backend", "voice", "dry_run"}
  - stdout (HUD -> Python): {"action": "push_to_talk" | "stop_now" | "toggle_mute" | "capture_screen" | "set_mode", ...}
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional

TRANSPARENT_KEY = "#010203"

STATE_PALETTES: dict[str, dict[str, str]] = {
    "idle": {
        "core": "#F5F7FA",
        "ring": "#A7C7E7",
        "glow": "#6E9ECF",
        "accent": "#89B4FA",
        "badge": "",  # Badge-free when idle
    },
    "listening": {
        "core": "#E6FFF8",
        "ring": "#34D399",
        "glow": "#10B981",
        "accent": "#34D399",
        "badge": "🎙️",
    },
    "dictating": {
        "core": "#E0FFFC",
        "ring": "#14B8A6",
        "glow": "#0D9488",
        "accent": "#2DD4BF",
        "badge": "✍️",
    },
    "processing": {
        "core": "#F3EEFF",
        "ring": "#A78BFA",
        "glow": "#7C3AED",
        "accent": "#C4B5FD",
        "badge": "✨",
    },
    "speaking": {
        "core": "#E0F2FE",
        "ring": "#38BDF8",
        "glow": "#0284C7",
        "accent": "#38BDF8",
        "badge": "🔊",
    },
    "screen": {
        "core": "#FEF3C7",
        "ring": "#F59E0B",
        "glow": "#D97706",
        "accent": "#FBBF24",
        "badge": "💻",
    },
    "action": {
        "core": "#ECFCCB",
        "ring": "#84CC16",
        "glow": "#65A30D",
        "accent": "#A3E635",
        "badge": "⚡",
    },
    "muted": {
        "core": "#E5E7EB",
        "ring": "#9CA3AF",
        "glow": "#6B7280",
        "accent": "#9CA3AF",
        "badge": "🔇",
    },
    "error": {
        "core": "#FEE2E2",
        "ring": "#F87171",
        "glow": "#DC2626",
        "accent": "#F87171",
        "badge": "⚠️",
    },
}


def get_state_palette(state: str) -> dict[str, str]:
    """Return color & badge palette for a given Perla HUD state."""
    key = (state or "idle").strip().lower()
    return dict(STATE_PALETTES.get(key, STATE_PALETTES["idle"]))


def compute_orb_position(
    position: str,
    screen_w: int,
    screen_h: int,
    orb_size: int = 84,
    margin: int = 24,
) -> tuple[int, int]:
    """Compute initial (x, y) top-left screen coordinates for the floating orb."""
    pos = (position or "top-right").strip().lower()
    if "left" in pos:
        x = margin
    else:
        x = max(margin, screen_w - orb_size - margin)

    if "bottom" in pos:
        y = max(margin, screen_h - orb_size - margin - 48)  # Leave room for Windows taskbar
    elif "center" in pos:
        y = max(margin, (screen_h - orb_size) // 2)
    else:
        y = margin
    return int(x), int(y)


def compute_bubble_layout(
    orb_x: int,
    orb_y: int,
    orb_size: int,
    bubble_w: int,
    bubble_h: int,
    screen_w: int,
    screen_h: int,
    gap: int = 10,
    margin: int = 12,
) -> tuple[int, int, str]:
    """Compute auto-flipping Pop-Out AI Reply Bubble geometry clamped within screen bounds.

    Returns:
        (bubble_x, bubble_y, side) where side is ``"right"`` or ``"left"``.
    """
    orb_cx = orb_x + orb_size / 2.0
    expand_right = orb_cx < (screen_w / 2.0)

    if expand_right:
        bx = orb_x + orb_size + gap
        if bx + bubble_w + margin > screen_w:
            expand_right = False
            bx = orb_x - bubble_w - gap
    else:
        bx = orb_x - bubble_w - gap
        if bx < margin:
            expand_right = True
            bx = orb_x + orb_size + gap

    bx = max(margin, min(int(bx), max(margin, screen_w - bubble_w - margin)))
    by = orb_y + (orb_size - bubble_h) // 2
    by = max(margin, min(int(by), max(margin, screen_h - bubble_h - margin - 40)))
    return bx, by, ("right" if expand_right else "left")


def parse_ipc_message(line: str) -> Optional[dict[str, Any]]:
    """Parse a single stdin JSONL IPC message safely; return None on empty/invalid lines."""
    raw = (line or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    parsed: dict[str, Any] = {}
    if isinstance(data.get("state"), str):
        parsed["state"] = data["state"].strip().lower()
    if isinstance(data.get("title"), str):
        parsed["title"] = data["title"]
    if isinstance(data.get("subtitle"), str):
        parsed["subtitle"] = data["subtitle"]
    if "level" in data:
        try:
            parsed["level"] = max(0.0, min(1.0, float(data["level"])))
        except (TypeError, ValueError):
            pass
    if isinstance(data.get("mode"), str):
        parsed["mode"] = data["mode"].strip().lower()
    if isinstance(data.get("backend"), str):
        parsed["backend"] = data["backend"]
    if isinstance(data.get("voice"), str):
        parsed["voice"] = data["voice"]
    if isinstance(data.get("dry_run"), bool):
        parsed["dry_run"] = data["dry_run"]
    if isinstance(data.get("latency"), str):
        parsed["latency"] = data["latency"]
    return parsed if parsed else None


def resolve_orb_click_action(current_state: str) -> str:
    """Map a direct single-click on the Pearl Orb to the appropriate Perla IPC action."""
    st = (current_state or "idle").strip().lower()
    if st in ("speaking", "processing"):
        return "stop_now"
    if st == "dictating":
        return "dictate_toggle"
    if st == "muted":
        return "toggle_mute"
    return "push_to_talk"


def format_action_event(action: str, value: Optional[str] = None) -> str:
    """Serialize a HUD -> Python action event as a single JSONL line."""
    payload: dict[str, Any] = {"action": action}
    if value is not None:
        payload["value"] = value
    return json.dumps(payload)


# Active animation states run smooth ~28 FPS; idle/muted throttle down to ~8 FPS for near-0% CPU.
_ACTIVE_ANIMATION_STATES: frozenset[str] = frozenset({"listening", "dictating", "speaking", "processing", "screen"})
ACTIVE_TICK_MS = 35   # ~28.5 FPS during active voice/thinking
IDLE_TICK_MS = 125    # ~8 FPS during idle/muted/static states


def compute_tick_interval_ms(state: str) -> int:
    """Return animation timer interval in milliseconds (~8 FPS idle, ~28 FPS active)."""
    st = (state or "idle").strip().lower()
    return ACTIVE_TICK_MS if st in _ACTIVE_ANIMATION_STATES else IDLE_TICK_MS


def compute_orb_geometry(
    state: str,
    phase: float,
    level: float,
    orb_size: int = 84,
) -> dict[str, Any]:
    """Compute pure geometry and styling for the persistent Living Pearl Orb canvas items."""
    st = (state or "idle").strip().lower()
    cx = orb_size / 2.0
    cy = orb_size / 2.0
    pal = get_state_palette(st)

    breathe = math.sin(phase) * (2.5 if st != "idle" else 1.2)
    level_boost = max(0.0, min(1.0, float(level))) * 9.0 if st in ("listening", "dictating", "speaking") else 0.0

    r_outer = min(cx - 2.0, 29.0 + breathe + level_boost)
    r_core = 23.0 + (breathe * 0.4) + (level_boost * 0.25)

    return {
        "outer_coords": (cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer),
        "outer_outline": pal["glow"],
        "outer_width": 2.5 if st in ("listening", "dictating", "speaking") else 1.5,
        "core_coords": (cx - r_core, cy - r_core, cx + r_core, cy + r_core),
        "core_fill": pal["core"],
        "core_outline": pal["ring"],
        "spec_coords": (
            cx - r_core * 0.55,
            cy - r_core * 0.62,
            cx - r_core * 0.1,
            cy - r_core * 0.22,
        ),
        "badge_coords": (cx, cy + 1.0),
        "badge_text": pal.get("badge", ""),
    }


class OrbCanvasRenderer:
    """Low-CPU persistent Canvas renderer that updates shape IDs via coords()/itemconfig().

    Never calls ``canvas.delete("all")`` per frame — creates the 4 canvas items exactly once.
    """

    def __init__(self, canvas: Any, orb_size: int = 84) -> None:
        self.canvas = canvas
        self.orb_size = int(orb_size)
        self.outer_id: Optional[int] = None
        self.core_id: Optional[int] = None
        self.spec_id: Optional[int] = None
        self.badge_id: Optional[int] = None
        self._last_state_style: Optional[tuple[str, float, str, str, str]] = None

    @property
    def is_initialized(self) -> bool:
        return self.outer_id is not None

    def render(self, state: str, phase: float, level: float) -> None:
        geom = compute_orb_geometry(state, phase, level, orb_size=self.orb_size)
        if not self.is_initialized:
            self.outer_id = self.canvas.create_oval(
                *geom["outer_coords"],
                outline=geom["outer_outline"],
                width=geom["outer_width"],
            )
            self.core_id = self.canvas.create_oval(
                *geom["core_coords"],
                fill=geom["core_fill"],
                outline=geom["core_outline"],
                width=3,
            )
            self.spec_id = self.canvas.create_oval(
                *geom["spec_coords"],
                fill="#FFFFFF",
                outline="",
            )
            self.badge_id = self.canvas.create_text(
                *geom["badge_coords"],
                text=geom["badge_text"],
                font=("Segoe UI Emoji", 12),
                fill="#111827",
            )
            self._last_state_style = (
                geom["outer_outline"],
                geom["outer_width"],
                geom["core_fill"],
                geom["core_outline"],
                geom["badge_text"],
            )
            return

        self.canvas.coords(self.outer_id, *geom["outer_coords"])
        self.canvas.coords(self.core_id, *geom["core_coords"])
        self.canvas.coords(self.spec_id, *geom["spec_coords"])
        self.canvas.coords(self.badge_id, *geom["badge_coords"])

        style_key = (
            geom["outer_outline"],
            geom["outer_width"],
            geom["core_fill"],
            geom["core_outline"],
            geom["badge_text"],
        )
        if style_key != self._last_state_style:
            self.canvas.itemconfig(
                self.outer_id,
                outline=geom["outer_outline"],
                width=geom["outer_width"],
            )
            self.canvas.itemconfig(
                self.core_id,
                fill=geom["core_fill"],
                outline=geom["core_outline"],
            )
            self.canvas.itemconfig(self.badge_id, text=geom["badge_text"])
            self._last_state_style = style_key


# Win32 RegisterHotKey constants (zero external dependencies)
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_SPACE = 0x20
VK_D = 0x44
VK_M = 0x4D
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001


class _WinMSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


class WindowsHotkeyManager:
    """Zero-dependency Windows global hotkeys via `user32.RegisterHotKey` / `UnregisterHotKey`.

    Bindings:
      - ``Ctrl+Shift+Space`` (id=1) -> ``push_to_talk`` (toggle listen)
      - ``Ctrl+Shift+M``     (id=2) -> ``toggle_mute``
      - ``Alt+Shift+D``      (id=3) -> ``dictate_toggle`` (Perla Flow dictation)
    """

    HOTKEY_LISTEN_ID = 1
    HOTKEY_MUTE_ID = 2
    HOTKEY_DICTATE_ID = 3

    DEFAULT_BINDINGS: tuple[tuple[int, int, int, str], ...] = (
        (HOTKEY_LISTEN_ID, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_SPACE, "push_to_talk"),
        (HOTKEY_MUTE_ID, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_M, "toggle_mute"),
        (HOTKEY_DICTATE_ID, MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, VK_D, "dictate_toggle"),
    )

    def __init__(
        self,
        on_action: Callable[[str], None],
        *,
        user32: Optional[Any] = None,
    ) -> None:
        self.on_action = on_action
        self._injected_user32 = user32
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._registered_ids: list[int] = []

    @property
    def registered_ids(self) -> list[int]:
        return list(self._registered_ids)

    def _get_user32(self) -> Any:
        if self._injected_user32 is not None:
            return self._injected_user32
        if sys.platform != "win32":
            return None
        windll = getattr(ctypes, "windll", None)
        return getattr(windll, "user32", None) if windll is not None else None

    def start(self) -> bool:
        """Start background Win32 hotkey message loop. Returns True if at least one hotkey registered."""
        if self._thread is not None and self._thread.is_alive():
            return bool(self._registered_ids)
        user32 = self._get_user32()
        if user32 is None:
            return False

        self._stop_event.clear()
        self._ready_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(user32,),
            name="perla-win-hotkeys",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=1.0)
        return bool(self._registered_ids)

    def _run_loop(self, user32: Any) -> None:
        id_to_action: dict[int, str] = {}
        try:
            for hk_id, mods, vk, action in self.DEFAULT_BINDINGS:
                try:
                    ok = bool(user32.RegisterHotKey(None, hk_id, mods, vk))
                except Exception:
                    ok = False
                if ok:
                    self._registered_ids.append(hk_id)
                    id_to_action[hk_id] = action
        finally:
            self._ready_event.set()

        if not self._registered_ids:
            return

        msg = _WinMSG()
        try:
            while not self._stop_event.is_set():
                try:
                    has_msg = bool(user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE))
                except Exception:
                    break
                if has_msg:
                    if msg.message == WM_HOTKEY:
                        action = id_to_action.get(int(msg.wParam))
                        if action:
                            try:
                                self.on_action(action)
                            except Exception:
                                pass
                else:
                    time.sleep(0.025)
        finally:
            for hk_id in list(self._registered_ids):
                try:
                    user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
            self._registered_ids.clear()

    def stop(self) -> None:
        """Unregister all hotkeys and join the listener thread cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None


class WindowsTrayController:
    """Optional Windows system-tray icon using `pystray` when installed; clean no-op fallback otherwise."""

    def __init__(self, on_action: Callable[[str, Optional[str]], None]) -> None:
        self.on_action = on_action
        self._icon: Any = None
        self._active: bool = False

    @property
    def is_active(self) -> bool:
        return self._active and self._icon is not None

    def start(self) -> bool:
        """Start `pystray` tray icon in detached thread if `pystray` + `PIL` are installed."""
        if self._active:
            return True
        try:
            import pystray  # type: ignore[import-not-found]
            from PIL import Image, ImageDraw
        except ImportError:
            return False

        try:
            img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            draw.ellipse((6, 6, 58, 58), fill=(56, 189, 248, 255), outline=(255, 255, 255, 255), width=4)
            draw.ellipse((16, 14, 30, 28), fill=(255, 255, 255, 220))

            mode_submenu = pystray.Menu(
                pystray.MenuItem("Normal Mode", lambda _i, _m: self.on_action("set_mode", "normal")),
                pystray.MenuItem("Brief Mode", lambda _i, _m: self.on_action("set_mode", "brief")),
                pystray.MenuItem("Study Mode", lambda _i, _m: self.on_action("set_mode", "study")),
                pystray.MenuItem("Focus Mode", lambda _i, _m: self.on_action("set_mode", "focus")),
            )
            menu = pystray.Menu(
                pystray.MenuItem("Talk (Ctrl+Shift+Space)", lambda _i, _m: self.on_action("push_to_talk", None)),
                pystray.MenuItem("Dictate to Cursor (Alt+Shift+D)", lambda _i, _m: self.on_action("dictate_toggle", None)),
                pystray.MenuItem("Mute / Unmute (Ctrl+Shift+M)", lambda _i, _m: self.on_action("toggle_mute", None)),
                pystray.MenuItem("Mode", mode_submenu),
                pystray.MenuItem("Diagnostics", lambda _i, _m: self.on_action("run_diagnostics", None)),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit Perla", lambda _i, _m: self.on_action("quit", None)),
            )
            self._icon = pystray.Icon("perla", img, "Perla Voice Assistant", menu)
            self._icon.run_detached()
            self._active = True
            return True
        except Exception:
            self._icon = None
            self._active = False
            return False

    def stop(self) -> None:
        icon = self._icon
        self._icon = None
        self._active = False
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass


class WindowsPerlaHUD:
    """Borderless always-on-top Tkinter Living Pearl Orb + Auto-Flipping Reply Bubble for Windows."""

    ORB_WINDOW_SIZE = 84
    BUBBLE_W = 290
    BUBBLE_H = 88

    def __init__(self, position: str = "top-right") -> None:
        import tkinter as tk

        self._tk = tk
        self.position = position
        self.state = "idle"
        self.title = "Perla · Ready"
        self.subtitle = ""
        self.mode = "normal"
        self.level = 0.0
        self._phase = 0.0
        self._bubble_visible = False
        self._bubble_hide_at = 0.0
        self._bubble_hovered = False

        self._drag_start_x = 0
        self._drag_start_y = 0
        self._drag_moved = False

        self._inbox: queue.Queue[Optional[dict[str, Any]]] = queue.Queue()
        self._emit_lock = threading.Lock()

        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=TRANSPARENT_KEY)
        try:
            self.root.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
        except Exception:
            pass

        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.orb_x, self.orb_y = compute_orb_position(
            position, self.screen_w, self.screen_h, orb_size=self.ORB_WINDOW_SIZE
        )
        self.root.geometry(
            f"{self.ORB_WINDOW_SIZE}x{self.ORB_WINDOW_SIZE}+{self.orb_x}+{self.orb_y}"
        )

        self.canvas = tk.Canvas(
            self.root,
            width=self.ORB_WINDOW_SIZE,
            height=self.ORB_WINDOW_SIZE,
            bg=TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack(fill="both", expand=True)
        self._renderer = OrbCanvasRenderer(self.canvas, orb_size=self.ORB_WINDOW_SIZE)
        self._hotkeys = WindowsHotkeyManager(on_action=lambda act: self._emit(act))
        self._tray = WindowsTrayController(on_action=self._on_tray_action)

        # Drag / single-click / context-menu bindings
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_context_menu)

        # Pop-out AI reply bubble (auto-flips left/right)
        self.bubble = tk.Toplevel(self.root)
        self.bubble.overrideredirect(True)
        self.bubble.attributes("-topmost", True)
        self.bubble.configure(bg="#111827")
        try:
            self.bubble.attributes("-alpha", 0.94)
        except Exception:
            pass
        self.bubble.withdraw()

        self._bubble_frame = tk.Frame(
            self.bubble,
            bg="#111827",
            highlightbackground="#38BDF8",
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        self._bubble_frame.pack(fill="both", expand=True)

        self._title_lbl = tk.Label(
            self._bubble_frame,
            text=self.title,
            fg="#F9FAFB",
            bg="#111827",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            justify="left",
        )
        self._title_lbl.pack(fill="x")

        self._sub_lbl = tk.Label(
            self._bubble_frame,
            text="",
            fg="#D1D5DB",
            bg="#111827",
            font=("Segoe UI", 9),
            anchor="nw",
            justify="left",
            wraplength=self.BUBBLE_W - 28,
        )
        self._sub_lbl.pack(fill="both", expand=True, pady=(3, 0))

        self.bubble.bind("<Enter>", lambda _e: setattr(self, "_bubble_hovered", True))
        self.bubble.bind("<Leave>", lambda _e: setattr(self, "_bubble_hovered", False))

        # Right-click context menu
        self._menu = tk.Menu(self.root, tearoff=0)
        self._menu.add_command(label="Talk (Push-to-Talk)", command=lambda: self._emit("push_to_talk"))
        self._menu.add_command(label="Dictate to Cursor (Alt+Shift+D)", command=lambda: self._emit("dictate_toggle"))
        self._menu.add_command(label="Stop Speaking", command=lambda: self._emit("stop_now"))
        self._menu.add_command(label="Mute / Unmute", command=lambda: self._emit("toggle_mute"))
        self._menu.add_command(label="Check Screen", command=lambda: self._emit("capture_screen"))
        self._menu.add_command(label="Diagnostics", command=lambda: self._emit("run_diagnostics"))
        self._menu.add_separator()
        mode_menu = tk.Menu(self._menu, tearoff=0)
        for m_name, m_label in (
            ("normal", "Normal Mode"),
            ("brief", "Brief Mode"),
            ("study", "Study Mode"),
            ("focus", "Focus Mode"),
        ):
            mode_menu.add_command(
                label=m_label,
                command=lambda val=m_name: self._emit("set_mode", val),
            )
        self._menu.add_cascade(label="Voice Mode", menu=mode_menu)
        self._menu.add_separator()
        self._menu.add_command(label="Quit Perla", command=lambda: self._on_tray_action("quit", None))

        self._reader_thread = threading.Thread(
            target=self._stdin_reader,
            name="perla-win-hud-stdin",
            daemon=True,
        )
        self._reader_thread.start()

    def _on_tray_action(self, action: str, value: Optional[str] = None) -> None:
        self._emit(action, value)
        if action == "quit":
            self._inbox.put(None)

    def _emit(self, action: str, value: Optional[str] = None) -> None:
        with self._emit_lock:
            try:
                sys.stdout.write(format_action_event(action, value) + "\n")
                sys.stdout.flush()
            except Exception:
                pass

    def _stdin_reader(self) -> None:
        try:
            for line in sys.stdin:
                msg = parse_ipc_message(line)
                if msg is not None:
                    self._inbox.put(msg)
        except Exception:
            pass
        finally:
            self._inbox.put(None)  # EOF -> shut down cleanly

    def _on_press(self, event: Any) -> None:
        self._drag_start_x = int(event.x_root)
        self._drag_start_y = int(event.y_root)
        self._drag_moved = False

    def _on_drag(self, event: Any) -> None:
        dx = int(event.x_root) - self._drag_start_x
        dy = int(event.y_root) - self._drag_start_y
        if not self._drag_moved and (abs(dx) > 5 or abs(dy) > 5):
            self._drag_moved = True
        if self._drag_moved:
            self.orb_x = max(0, min(self.screen_w - self.ORB_WINDOW_SIZE, self.orb_x + dx))
            self.orb_y = max(0, min(self.screen_h - self.ORB_WINDOW_SIZE, self.orb_y + dy))
            self._drag_start_x = int(event.x_root)
            self._drag_start_y = int(event.y_root)
            self.root.geometry(
                f"{self.ORB_WINDOW_SIZE}x{self.ORB_WINDOW_SIZE}+{self.orb_x}+{self.orb_y}"
            )
            if self._bubble_visible:
                self._position_bubble()

    def _on_release(self, _event: Any) -> None:
        if not self._drag_moved:
            self._emit(resolve_orb_click_action(self.state))

    def _on_context_menu(self, event: Any) -> None:
        try:
            self._menu.tk_popup(int(event.x_root), int(event.y_root))
        finally:
            self._menu.grab_release()

    def _position_bubble(self) -> None:
        bx, by, _side = compute_bubble_layout(
            self.orb_x,
            self.orb_y,
            self.ORB_WINDOW_SIZE,
            self.BUBBLE_W,
            self.BUBBLE_H,
            self.screen_w,
            self.screen_h,
        )
        self.bubble.geometry(f"{self.BUBBLE_W}x{self.BUBBLE_H}+{bx}+{by}")

    def _show_bubble(self, auto_hide_seconds: Optional[float]) -> None:
        palette = get_state_palette(self.state)
        self._bubble_frame.configure(highlightbackground=palette["ring"])
        self._title_lbl.configure(text=self.title)
        self._sub_lbl.configure(text=self.subtitle)
        self._position_bubble()
        if not self._bubble_visible:
            self.bubble.deiconify()
            self._bubble_visible = True
        self._bubble_hide_at = (
            (time.monotonic() + auto_hide_seconds) if auto_hide_seconds is not None else 0.0
        )

    def _hide_bubble(self) -> None:
        if self._bubble_visible:
            self.bubble.withdraw()
            self._bubble_visible = False

    def _apply_message(self, msg: dict[str, Any]) -> None:
        if "state" in msg:
            self.state = msg["state"]
        if "title" in msg:
            self.title = msg["title"]
        if "subtitle" in msg:
            self.subtitle = msg["subtitle"]
        if "level" in msg:
            self.level = msg["level"]
        if "mode" in msg:
            self.mode = msg["mode"]

        if any(k in msg for k in ("state", "title", "subtitle")):
            if self.state in ("speaking", "processing", "screen", "listening", "dictating"):
                self._show_bubble(auto_hide_seconds=None)
            elif self.state in ("action", "error", "muted") and (self.title or self.subtitle):
                self._show_bubble(auto_hide_seconds=4.0)
            elif self.state == "idle":
                if self.subtitle:
                    self._show_bubble(auto_hide_seconds=2.5)
                else:
                    self._hide_bubble()

    def _draw_orb(self) -> None:
        self._renderer.render(self.state, self._phase, self.level)

    def _tick(self) -> None:
        while True:
            try:
                msg = self._inbox.get_nowait()
            except queue.Empty:
                break
            if msg is None:
                self._shutdown_helpers()
                self.root.quit()
                return
            self._apply_message(msg)

        if (
            self._bubble_visible
            and self._bubble_hide_at > 0.0
            and not self._bubble_hovered
            and time.monotonic() >= self._bubble_hide_at
        ):
            self._hide_bubble()

        interval_ms = compute_tick_interval_ms(self.state)
        phase_step = 0.16 if interval_ms <= ACTIVE_TICK_MS else 0.24
        self._phase = (self._phase + phase_step) % (2.0 * math.pi)
        self.level *= 0.86
        self._draw_orb()
        self.root.after(interval_ms, self._tick)

    def _shutdown_helpers(self) -> None:
        self._hotkeys.stop()
        self._tray.stop()

    def run(self) -> None:
        self._hotkeys.start()
        self._tray.start()
        self._draw_orb()
        self.root.after(compute_tick_interval_ms(self.state), self._tick)
        try:
            self.root.mainloop()
        finally:
            self._shutdown_helpers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Perla Floating Pearl Orb HUD for Windows")
    parser.add_argument(
        "--position",
        choices=["top-right", "right-center", "bottom-right", "top-left", "left-center", "bottom-left"],
        default="top-right",
        help="Initial floating orb corner/edge",
    )
    args = parser.parse_args()
    hud = WindowsPerlaHUD(position=args.position)
    hud.run()


if __name__ == "__main__":
    main()
