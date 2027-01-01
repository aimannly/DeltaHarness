"""Animated Delta Penguin mascot wearing a snow beanie for Delta Cockpit.

Pure Python (no Textual dependency) so frames can be reused by Rich renderers
and tested headlessly.

States:
- idle: blinking eyes + gentle waddle feet
- thinking: sparkling thought indicator + curious eyes
- working: penguin typing furiously on a glowing mini laptop
- done: happy smiling eyes (^▼^) + celebratory sparkle
"""

from __future__ import annotations

from rich.text import Text

__all__ = [
    "MASCOT_ACCENT",
    "MASCOT_STATES",
    "THINKING_LEVELS",
    "mascot_frame_lines",
    "render_mascot",
    "render_inline_mascot",
    "render_thinking_mascot",
    "thinking_mascot_frame_lines",
]

# Penguin + snow beanie + laptop palette (OpenCode obsidian + Claude terracotta)
MASCOT_ACCENT = "#d97757"   # beanie terracotta knit
SNOW = "#f1f5f9"            # pom-pom, hat trim, belly
BODY = "#343b4a"            # dark slate-blue penguin body
EYE = "#0d0f14"             # eyes
BEAK = "#f2b45e"            # warm amber beak & feet
SPARK = "#f5d08a"           # thinking/done sparkle
LAPTOP_CASE = "#8c92a4"     # mini laptop lid/frame
LAPTOP_GLOW_A = "#7cb7e8"   # screen glow frame A (cool cyan)
LAPTOP_GLOW_B = "#6ec89b"   # screen glow frame B (mint)

MASCOT_STATES = ("idle", "thinking", "working", "done")
THINKING_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")
_MAX_FLASH = "#e6f7ff"


def _render_pixel_penguin(
    *,
    eye_l: str = "•",
    eye_r: str = "•",
    wing_l: str = "▐",
    wing_r: str = "▌",
    feet_l: str = "▄",
    feet_r: str = "▄",
    spark: str = " ",
    pom_offset: int = 0,
    laptop: bool = False,
    laptop_glow: str = LAPTOP_GLOW_A,
    tap_left: bool = True,
    accent: str = MASCOT_ACCENT,
) -> Text:
    """Render a 4-line animated penguin wearing a terracotta & snow beanie."""
    out = Text()

    # Row 0: pom-pom on top of beanie (bobs slightly with pom_offset) + sparkle
    left_pad = max(0, 4 + int(pom_offset))
    right_pad = max(0, 7 - left_pad)
    out.append(" " * left_pad)
    out.append("●", style=SNOW)
    out.append(" " * right_pad)
    out.append(spark, style=SPARK if spark.strip() else "")
    out.append("\n")

    # Row 1: snow-trimmed terracotta beanie
    out.append("  ")
    out.append("█", style=SNOW)
    out.append("███", style=accent)
    out.append("█", style=SNOW)
    out.append("  ")
    out.append("\n")

    # Row 2: wings + white face + eyes + amber beak
    out.append(" ")
    out.append(wing_l, style=BODY)
    out.append("█", style=BODY)
    out.append(eye_l, style=f"bold {EYE} on {SNOW}")
    out.append("▼", style=f"bold {BEAK} on {SNOW}")
    out.append(eye_r, style=f"bold {EYE} on {SNOW}")
    out.append("█", style=BODY)
    out.append(wing_r, style=BODY)
    out.append(" \n")

    # Row 3: either cute waddling feet OR glowing mini laptop typing animation
    if laptop:
        out.append(" ")
        out.append("▀", style=BODY)
        out.append("▄" if tap_left else " ", style=BEAK)
        out.append("▐", style=LAPTOP_CASE)
        out.append("▓▓", style=laptop_glow)
        out.append("▌", style=LAPTOP_CASE)
        out.append(" " if tap_left else "▄", style=BEAK)
        out.append("▀", style=BODY)
        out.append(" ")
    else:
        out.append("  ")
        out.append("▀", style=BODY)
        out.append(feet_l, style=BEAK)
        out.append("█", style=SNOW)
        out.append(feet_r, style=BEAK)
        out.append("▀", style=BODY)
        out.append("  ")
    return out


_ANIMATION_CONFIG: dict[str, tuple[dict[str, object], ...]] = {
    "idle": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
        {"eye_l": "─", "eye_r": "─", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▘", "wing_r": "▝", "feet_l": "▄", "feet_r": " ", "spark": " ", "pom_offset": -1},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": " ", "feet_r": "▄", "spark": " ", "pom_offset": 1},
    ),
    "thinking": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "✦", "pom_offset": 0},
        {"eye_l": "◦", "eye_r": "◦", "wing_l": "▘", "wing_r": "▝", "feet_l": "▄", "feet_r": "▄", "spark": "·", "pom_offset": 1},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "✧", "pom_offset": 0},
    ),
    "working": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▘", "wing_r": "▌", "spark": "·", "pom_offset": -1, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": True},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▝", "spark": "✦", "pom_offset": 1, "laptop": True, "laptop_glow": LAPTOP_GLOW_B, "tap_left": False},
        {"eye_l": "─", "eye_r": "─", "wing_l": "▘", "wing_r": "▝", "spark": "·", "pom_offset": 0, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": True},
    ),
    "done": (
        {"eye_l": "^", "eye_r": "^", "wing_l": "▘", "wing_r": "▝", "feet_l": "▄", "feet_r": "▄", "spark": "✧", "pom_offset": 0},
        {"eye_l": "^", "eye_r": "^", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "✦", "pom_offset": 0},
    ),
    # Six thinking-level animations (none -> max).  ``none`` stays calm with
    # an occasional blink; ``max`` types furiously with fast sparkle/flash.
    "none": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
        {"eye_l": "─", "eye_r": "─", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
    ),
    "low": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "·", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "·", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "··", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "···", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "··", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "·", "pom_offset": 0},
    ),
    "medium": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "?", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "?", "pom_offset": 1},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": " ", "pom_offset": 0},
    ),
    "high": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▘", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "✦", "pom_offset": 0},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▝", "feet_l": "▄", "feet_r": "▄", "spark": "✧", "pom_offset": 1},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▘", "wing_r": "▝", "feet_l": "▄", "feet_r": "▄", "spark": "✦", "pom_offset": -1},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "feet_l": "▄", "feet_r": "▄", "spark": "✧", "pom_offset": 0},
    ),
    "xhigh": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▘", "wing_r": "▌", "spark": "·", "pom_offset": -1, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": True},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▝", "spark": "·", "pom_offset": 1, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": False},
        {"eye_l": "─", "eye_r": "─", "wing_l": "▘", "wing_r": "▝", "spark": "✦", "pom_offset": 0, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": True},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "spark": "·", "pom_offset": 0, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": False},
    ),
    "max": (
        {"eye_l": "•", "eye_r": "•", "wing_l": "▘", "wing_r": "▌", "spark": "✦", "pom_offset": -1, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": True},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▝", "spark": "!", "pom_offset": 1, "laptop": True, "laptop_glow": _MAX_FLASH, "tap_left": False},
        {"eye_l": "─", "eye_r": "─", "wing_l": "▘", "wing_r": "▝", "spark": "✦", "pom_offset": 0, "laptop": True, "laptop_glow": LAPTOP_GLOW_B, "tap_left": True},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▝", "spark": "!", "pom_offset": -1, "laptop": True, "laptop_glow": LAPTOP_GLOW_A, "tap_left": False},
        {"eye_l": "─", "eye_r": "─", "wing_l": "▘", "wing_r": "▌", "spark": "✧", "pom_offset": 1, "laptop": True, "laptop_glow": _MAX_FLASH, "tap_left": True},
        {"eye_l": "•", "eye_r": "•", "wing_l": "▐", "wing_r": "▌", "spark": "✦", "pom_offset": 0, "laptop": True, "laptop_glow": LAPTOP_GLOW_B, "tap_left": False},
    ),
}


def _frame_config(state: str, tick: int) -> dict[str, object]:
    frames = _ANIMATION_CONFIG.get(str(state or "idle"), _ANIMATION_CONFIG["idle"])
    return frames[abs(int(tick)) % len(frames)]


def render_mascot(
    state: str = "idle",
    tick: int = 0,
    *,
    accent: str = MASCOT_ACCENT,
    wink: bool = False,
) -> Text:
    """Render the 4-line animated penguin wearing a snow beanie.

    ``working`` includes the glowing mini laptop that blinks cyan/mint across
    ticks; ``done`` shows smiling eyes (``^▼^``) with a celebratory sparkle.
    ``wink=True`` shows a playful one-eye wink + bouncy pom-pom for clicks.
    """
    cfg = dict(_frame_config(state, tick))
    if wink:
        cfg["eye_l"] = "─"
        cfg["eye_r"] = "•"
        cfg["spark"] = "✦"
        cfg["pom_offset"] = 1
    return _render_pixel_penguin(accent=accent, **cfg)  # type: ignore[arg-type]


def mascot_frame_lines(state: str = "idle", tick: int = 0) -> tuple[str, ...]:
    """Return plain-text lines for the penguin mascot frame."""
    return tuple(render_mascot(state, tick).plain.split("\n"))


def render_inline_mascot(
    state: str = "idle",
    tick: int = 0,
    *,
    accent: str = MASCOT_ACCENT,
    wink: bool = False,
) -> Text:
    """Render a compact 1-line penguin-with-snow-hat badge for the composer."""
    cfg = dict(_frame_config(state, tick))
    if wink:
        cfg["eye_l"] = "─"
        cfg["eye_r"] = "•"
        cfg["spark"] = "✦"
    t = Text()
    t.append("●", style=SNOW)
    t.append("▐", style=accent)
    t.append(str(cfg["eye_l"]), style=f"bold {EYE} on {SNOW}")
    t.append("▼", style=f"bold {BEAK} on {SNOW}")
    t.append(str(cfg["eye_r"]), style=f"bold {EYE} on {SNOW}")
    t.append("▌", style=accent)
    if cfg.get("laptop"):
        glow = str(cfg.get("laptop_glow", LAPTOP_GLOW_A))
        t.append(" ▐", style=LAPTOP_CASE)
        t.append("▓", style=glow)
        t.append("▌", style=LAPTOP_CASE)
    elif str(cfg.get("spark", "")).strip():
        t.append(f" {cfg['spark']}", style=SPARK)
    return t


def normalize_thinking_level(level: object) -> str:
    """Normalize an effort/thinking level to one of :data:`THINKING_LEVELS`."""
    raw = str(level or "").strip().lower()
    if raw in THINKING_LEVELS:
        return raw
    if raw in {"", "off", "idle", "auto", "disabled"}:
        return "none"
    return "none"


def render_thinking_mascot(
    level: str = "none",
    tick: int = 0,
    *,
    accent: str = MASCOT_ACCENT,
    wink: bool = False,
) -> Text:
    """Render the 4-line penguin animated for a thinking-level state.

    ``none`` is calm with an occasional blink, ``low`` shows slow dots,
    ``medium`` flashes a subtle ``?``, ``high`` sparkles around the hat,
    ``xhigh`` types on a lit cyan laptop and ``max`` adds fast laptop typing
    with ``✦`` / ``!`` flashes.
    """
    resolved = normalize_thinking_level(level)
    return render_mascot(resolved, tick, accent=accent, wink=wink)


def thinking_mascot_frame_lines(
    level: str = "none", tick: int = 0
) -> tuple[str, ...]:
    """Return plain-text lines for a thinking-level mascot frame."""
    return tuple(render_thinking_mascot(level, tick).plain.split("\n"))
