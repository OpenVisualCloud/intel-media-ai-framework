"""Generate all documentation SVG diagrams in docs/images/.

Outputs (next to this script):
- architecture_overview.svg, architecture_curation_flow.svg, architecture_search_flow.svg (docs/architecture.md)
- threat_model_architecture.svg, threat_model_prompt_injection.svg (docs/threat_model.md, sections 8-9)

All diagrams use only the Python standard library. To update a diagram, edit this script, run

    python3 docs/images/diagrams.py

and commit the script together with the regenerated SVG files.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import NamedTuple

OUT_DIR = Path(__file__).resolve().parent

FONT = "Segoe UI, Helvetica Neue, Arial, DejaVu Sans, sans-serif"


class Theme(NamedTuple):
    style: str
    markers: tuple[tuple[str, str], ...]
    arrow_markers: dict[str, str]
    default_marker: str


class Pt(NamedTuple):
    x: float
    y: float


class Box(NamedTuple):
    x: float
    y: float
    w: float
    h: float

    def shift(self, dx: float, dy: float) -> Box:
        return Box(self.x + dx, self.y + dy, self.w, self.h)


class Label(NamedTuple):
    at: Pt
    text: str
    cls: str = "fl"
    anchor: str = "middle"


class Shape(NamedTuple):
    """A node, data store or actor: its box, text rows, CSS class, badges, and how many top rows are bold."""

    box: Box
    rows: tuple[str, ...]
    cls: str = "comp"
    badges: tuple[str, ...] = ()
    text_y_offset: float = 0.0
    bold_rows: int = 1
    line_height: float = 25.0


class Hexagon(NamedTuple):
    centre: Pt
    rows: tuple[str, ...]
    width: float = 166
    height: float = 56


class Participant(NamedTuple):
    key: str
    x: float
    rows: tuple[str, ...]
    cls: str
    bold_rows: int = 1


class Message(NamedTuple):
    """One numbered sequence message. Tainted messages carry injected text in the threat-model diagram."""

    source: str
    target: str
    y: float
    text: tuple[str, ...]
    kind: str = "flow"
    tainted: bool = False


class SequenceSpec(NamedTuple):
    width: int
    height: int
    title: str
    box_width: float
    participants: tuple[Participant, ...]
    phases: tuple[tuple[Box, str], ...]
    messages: tuple[Message, ...]
    notes: tuple[tuple[Box, tuple[str, ...]], ...]
    lifeline_bottom: float


class HostNode(NamedTuple):
    """Shared node inside Single-Host Deployment so architecture and threat-model diagrams stay 1:1."""

    key: str
    box: Box
    arch_rows: tuple[str, ...]
    arch_cls: str
    threat_cls: str
    bold_rows: int = 1
    threat_rows: tuple[str, ...] = ()
    arch_badges: tuple[str, ...] = ()
    threat_badges: tuple[str, ...] = ()
    text_y_offset: float = 0.0


class HostGroup(NamedTuple):
    """Shared container group inside Single-Host Deployment."""

    box: Box
    arch_title: str
    arch_cls: str
    threat_title: str
    threat_cls: str = "dom"


class FlowSpec(NamedTuple):
    """Relative polyline inside Single-Host Deployment: points (initiator -> destination), CSS class, arrowhead."""

    points: tuple[tuple[float, float], ...]
    cls: str = "flow"
    arrow: bool = True


def _markers(specs: tuple[tuple[str, str], ...]) -> str:
    # Arrowheads use orient="auto": every SVG renderer supports it, unlike "auto-start-reverse".
    items = [
        f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto">'
        f'    <path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
        for mid, color in specs
    ]
    return "\n" + "\n".join(items) + "\n"


def _polyline_path(points: tuple[tuple[float, float], ...], dx: float = 0.0, dy: float = 0.0) -> str:
    head_x, head_y = points[0]
    segs = [f"M{head_x + dx:g},{head_y + dy:g}"]
    segs.extend(f"L{x + dx:g},{y + dy:g}" for x, y in points[1:])
    return " ".join(segs)


class Canvas:
    """Collects SVG elements and serialises them into one standalone document."""

    def __init__(self, width: int, height: int, title: str, theme: Theme) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.parts: list[str] = [
            f"<title>{html.escape(title)}</title>",
            f"<style>{theme.style}</style>",
            f"<defs>{_markers(theme.markers)}</defs>",
            f'<rect width="{width}" height="{height}" class="bg"/>',
        ]

    def raw(self, element: str) -> None:
        self.parts.append(element)

    def text(self, label: Label) -> None:
        x, y = label.at
        self.raw(
            f'<text x="{x:g}" y="{y:g}" class="{label.cls}" text-anchor="{label.anchor}">'
            f"{html.escape(label.text)}</text>"
        )

    def rows(self, centre: Pt, rows: tuple[str, ...], line_height: float = 25, bold_rows: int = 1) -> None:
        """Centred text rows around centre; the first bold_rows rows use bold .nt."""
        top = centre.y - (len(rows) - 1) * line_height / 2 + 7
        for i, row in enumerate(rows):
            self.text(Label(Pt(centre.x, top + i * line_height), row, "nt" if i < bold_rows else "nd"))

    def rect(self, box: Box, cls: str, radius: float = 6) -> None:
        self.raw(
            f'<rect x="{box.x:g}" y="{box.y:g}" width="{box.w:g}" height="{box.h:g}" rx="{radius:g}" class="{cls}"/>'
        )

    def group(self, box: Box, title: str, cls: str = "grp") -> None:
        self.rect(box, cls, 10)
        self.text(Label(Pt(box.x + 16, box.y + 32), title, "dt", "start"))

    def phase_band(self, box: Box, title: str) -> None:
        self.rect(box, "phase", 6)
        self.text(Label(Pt(box.x + 16, box.y + 31), title, "pt", "start"))

    def badges(self, top_right: Pt, labels: tuple[str, ...]) -> None:
        """Pill badges, right-aligned on a shape's top edge."""
        x = top_right.x
        for name in reversed(labels):
            width = 14 + 10.6 * len(name)
            x -= width
            self.rect(Box(x, top_right.y - 13, width, 25), "badge", 12)
            self.text(Label(Pt(x + width / 2, top_right.y + 5), name, "bt"))
            x -= 5

    def cylinder(self, box: Box, cls: str) -> None:
        rx, ry = box.w / 2, 12
        self.raw(
            f'<path class="{cls}" d="M{box.x:g},{box.y + ry:g} a{rx:g},{ry} 0 0,0 {box.w:g},0 '
            f'v{box.h - 2 * ry:g} a{rx:g},{ry} 0 0,1 {-box.w:g},0 z"/>'
        )
        self.raw(f'<ellipse class="{cls}" cx="{box.x + rx:g}" cy="{box.y + ry:g}" rx="{rx:g}" ry="{ry}"/>')

    def shape(self, shape: Shape) -> None:
        box = shape.box
        if shape.cls in ("store", "stores"):
            self.cylinder(box, shape.cls)
            centre = Pt(box.x + box.w / 2, box.y + 15 + (box.h - 12) / 2 + shape.text_y_offset)
        else:
            self.rect(box, shape.cls, 26 if shape.cls == "actor" else 6)
            centre = Pt(box.x + box.w / 2, box.y + box.h / 2 + shape.text_y_offset)
        self.rows(centre, shape.rows, shape.line_height, shape.bold_rows)
        if shape.badges:
            self.badges(Pt(box.x + box.w, box.y), shape.badges)

    def hexagon(self, hexagon: Hexagon) -> None:
        (cx, cy), a, b = hexagon.centre, hexagon.width / 2, hexagon.height / 2
        corners = [(cx - a, cy), (cx - a + 24, cy - b), (cx + a - 24, cy - b)]
        corners += [(cx + a, cy), (cx + a - 24, cy + b), (cx - a + 24, cy + b)]
        points = " ".join(f"{x:g},{y:g}" for x, y in corners)
        self.raw(f'<polygon points="{points}" class="ctl"/>')
        if hexagon.rows:
            self.rows(hexagon.centre, hexagon.rows, 26, len(hexagon.rows))

    def tunnel(self, box: Box, lock_x: float | None = None) -> None:
        """Translucent capsule wrapping the flows that cross it, with a padlock (SSH tunnel); centred by default."""
        self.rect(box, "tunnel", min(box.w, box.h) / 2)
        cx, cy = (box.x + box.w / 2 if lock_x is None else lock_x), box.y + box.h / 2
        self.raw(f'<path d="M{cx - 4.5:g},{cy - 1:g} v-5 a4.5,4.5 0 0,1 9,0 v5" class="shackle"/>')
        self.raw(f'<rect x="{cx - 7.5:g}" y="{cy - 2:g}" width="15" height="11" rx="2" class="lock"/>')

    def path(self, d: str, cls: str = "flow", arrow: bool = True) -> None:
        mid = self.theme.arrow_markers.get(cls, self.theme.default_marker)
        marker = f' marker-end="url(#{mid})"' if arrow else ""
        self.raw(f'<path d="{d}" class="{cls}"{marker}/>')

    def legend_box(self, box: Box, stroke: str, fill: str = "#ffffff", title_offset: float = 32) -> None:
        self.raw(
            f'<rect x="{box.x:g}" y="{box.y:g}" width="{box.w:g}" height="{box.h:g}" '
            f'rx="10" fill="{fill}" stroke="{stroke}"/>'
        )
        self.text(Label(Pt(box.x + 22, box.y + title_offset), "Legend", "lt", "start"))

    def swatches(self, items: tuple[tuple[Box, str, str], ...]) -> None:
        for box, cls, text in items:
            self.rect(box, cls, 14 if cls == "actor" else 6)
            self.text(Label(Pt(box.x + 60, box.y + 21), text, "lg", "start"))

    def svg(self) -> str:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" font-family="{FONT}">'
        )
        return "\n".join([head, *self.parts, "</svg>"]) + "\n"


def _participant_x(participants: tuple[Participant, ...], key: str) -> float:
    for p in participants:
        if p.key == key:
            return p.x
    raise KeyError(key)


# --- Unified visual themes (large, high-readability typography) ---

ARCH_THEME = Theme(
    style="""
  .bg{fill:#ffffff}
  .host{fill:#fbfcfe;stroke:#334155;stroke-width:2.4}
  .grp{fill:#f1f5f9;stroke:#94a3b8;stroke-width:1.5;stroke-dasharray:6 4}
  .grp-mcp{fill:#eff6ff;stroke:#60a5fa;stroke-width:1.6;stroke-dasharray:6 4}
  .grp-llm{fill:#f0fdf4;stroke:#4ade80;stroke-width:1.6;stroke-dasharray:6 4}
  .grp-store{fill:#fefce8;stroke:#eab308;stroke-width:1.6;stroke-dasharray:6 4}
  .comp{fill:#ffffff;stroke:#3b82f6;stroke-width:2}
  .comp-mcp{fill:#dbeafe;stroke:#1d4ed8;stroke-width:2}
  .comp-llm{fill:#dcfce7;stroke:#15803d;stroke-width:2}
  .comp-ui{fill:#e0e7ff;stroke:#4338ca;stroke-width:2}
  .store{fill:#fef9c3;stroke:#a16207;stroke-width:2}
  .subbox{fill:#fffbeb;stroke:#b45309;stroke-width:1.8;stroke-dasharray:5 3}
  .actor{fill:#e2e8f0;stroke:#334155;stroke-width:2}
  .phase{fill:#f8fafc;stroke:#cbd5e1;stroke-width:1.4}
  .note{fill:#eff6ff;stroke:#3b82f6;stroke-width:1.6}
  .life{fill:none;stroke:#94a3b8;stroke-width:1.6;stroke-dasharray:5 5}
  .flow{fill:none;stroke:#1e40af;stroke-width:2.6}
  .flow-data{fill:none;stroke:#15803d;stroke-width:3;stroke-dasharray:0.5 7;stroke-linecap:round}
  .flow-db{fill:none;stroke:#1e40af;stroke-width:2.6;stroke-dasharray:11 6}
  .reply{fill:none;stroke:#475569;stroke-width:2.2;stroke-dasharray:7 5}
  .tunnel{fill:#ede9fe;fill-opacity:0.75;stroke:#6d28d9;stroke-width:2.2}
  .lock{fill:#6d28d9} .shackle{fill:none;stroke:#6d28d9;stroke-width:2.2}
  .step{fill:#1e40af} .step-data{fill:#15803d} .badge{fill:#0f766e}
  text{fill:#0f172a}
  .ht{font-size:28px;font-weight:700;fill:#0f172a}
  .dt{font-size:23px;font-weight:700;fill:#334155}
  .pt{font-size:23px;font-weight:700;fill:#334155}
  .nt{font-size:21px;font-weight:700;fill:#0f172a}
  .nd{font-size:18px;fill:#334155}
  .bt{font-size:16px;font-weight:700;fill:#ffffff}
  .fl{font-size:21px;font-weight:700;fill:#1e3a8a;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .fld{font-size:21px;font-weight:700;fill:#166534;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .ml{font-size:24px;font-weight:600;fill:#0f172a;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .mlb{font-size:24px;font-weight:700;fill:#1e3a8a;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .mlg{font-size:24px;font-weight:700;fill:#166534;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .tl{font-size:19px;font-weight:700;fill:#5b21b6;paint-order:stroke;stroke:#ede9fe;stroke-width:6px}
  .lg{font-size:19px;fill:#1e293b}
  .lt{font-size:22px;font-weight:700;fill:#0f172a}
""",
    markers=(("ab", "#1e40af"), ("ag", "#15803d"), ("ar", "#475569")),
    arrow_markers={"flow": "ab", "flow-db": "ab", "flow-data": "ag", "reply": "ar"},
    default_marker="ab",
)

THREAT_THEME = Theme(
    style="""
  .bg{fill:#ffffff}
  .host{fill:#fcfcfc;stroke:#334155;stroke-width:2.4}
  .dom{fill:#f6f7f9;stroke:#8a8f98;stroke-width:1.6;stroke-dasharray:7 5}
  .domu{fill:#fff8f0;stroke:#b07a3a;stroke-width:1.8;stroke-dasharray:7 5}
  .comp{fill:#eceff3;stroke:#59606b;stroke-width:1.8}
  .surf{fill:#ffe1e1;stroke:#c00000;stroke-width:2.4}
  .store{fill:#dde9fb;stroke:#2b5797;stroke-width:1.8}
  .stores{fill:#ffe1e1;stroke:#c00000;stroke-width:2.4}
  .actor{fill:#fff2cc;stroke:#b38600;stroke-width:2}
  .ctl{fill:#d9f5d9;stroke:#1e7b1e;stroke-width:3.2}
  .note{fill:#fff4f4;stroke:#c00000;stroke-width:1.8}
  .life{fill:none;stroke:#9aa0a8;stroke-width:1.6;stroke-dasharray:5 5}
  .flow{fill:none;stroke:#1e40af;stroke-width:2.6}
  .flow-data{fill:none;stroke:#15803d;stroke-width:3;stroke-dasharray:0.5 7;stroke-linecap:round}
  .flow-db{fill:none;stroke:#1e40af;stroke-width:2.6;stroke-dasharray:11 6}
  .reply{fill:none;stroke:#475569;stroke-width:2.2;stroke-dasharray:7 5}
  .tunnel{fill:#ede9fe;fill-opacity:0.75;stroke:#6d28d9;stroke-width:2.2}
  .lock{fill:#6d28d9} .shackle{fill:none;stroke:#6d28d9;stroke-width:2.2}
  .atk{fill:none;stroke:#c00000;stroke-width:2.8;stroke-dasharray:9 5}
  .atks{fill:none;stroke:#c00000;stroke-width:2.8}
  .badge{fill:#c00000} .step{fill:#1e40af} .step-data{fill:#15803d} .step-atk{fill:#c00000}
  text{fill:#1d1f23}
  .ht{font-size:28px;font-weight:700;fill:#0f172a}
  .dt{font-size:23px;font-weight:700;fill:#334155}
  .nt{font-size:21px;font-weight:700;fill:#0f172a}
  .nd{font-size:18px;fill:#334155}
  .bt{font-size:16px;font-weight:700;fill:#ffffff}
  .fl{font-size:21px;font-weight:700;fill:#1e3a8a;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .fld{font-size:21px;font-weight:700;fill:#166534;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .al{font-size:21px;font-weight:700;fill:#c00000;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .ml{font-size:24px;font-weight:600;fill:#0f172a;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .mlb{font-size:24px;font-weight:700;fill:#1e3a8a;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .mlg{font-size:24px;font-weight:700;fill:#166534;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .mla{font-size:24px;font-weight:700;fill:#c00000;paint-order:stroke;stroke:#ffffff;stroke-width:6px}
  .tl{font-size:19px;font-weight:700;fill:#5b21b6;paint-order:stroke;stroke:#ede9fe;stroke-width:6px}
  .lg{font-size:19px;fill:#1e293b}
  .lt{font-size:22px;font-weight:700;fill:#0f172a}
""",
    markers=(("ab", "#1e40af"), ("ag", "#15803d"), ("ar", "#c00000"), ("as", "#475569")),
    arrow_markers={"flow": "ab", "flow-db": "ab", "flow-data": "ag", "atk": "ar", "atks": "ar", "reply": "as"},
    default_marker="ab",
)


# --- Shared Single-Host Deployment layout (identical boxes & positions on both architecture slides) ---

HOST_W = 1440
HOST_H = 1004
HOST_Y = 20
# Host frame x on both slides; negative host-relative x (operator workstation) lies in the left column.
HOST_OX = 420
SSH_TUNNEL = Box(-232, 59, 256, 34)  # user-created port forwarding carrying the Operator Browser's HTTP traffic

HOST_GROUPS: tuple[HostGroup, ...] = (
    HostGroup(Box(-400, 0, 364, 120), "Operator Workstation", "grp", "TD2 Operator Workstation"),
    HostGroup(Box(20, 94, 208, 138), "Operator", "grp", "TD2 Operator"),
    HostGroup(Box(404, 94, 276, 138), "Clients & Agents", "grp", "TD3 AI Agent"),
    HostGroup(Box(700, 94, 696, 138), "Management UIs", "grp", "TD4 Management UIs"),
    HostGroup(Box(20, 330, 1376, 162), "MCP Services", "grp-mcp", "TD5 MCP Services"),
    HostGroup(Box(20, 594, 688, 396), "Storage & State", "grp-store", "TD7 Data at Rest"),
    HostGroup(Box(732, 594, 664, 396), "Model Serving", "grp-llm", "TD6 Model Serving"),
)

HOST_NODES: tuple[HostNode, ...] = (
    # Row 1: Operator, AI Agent, Management UIs
    HostNode(
        "installer",
        Box(36, 142, 176, 76),
        ("Installer", "installation.sh"),
        "actor",
        "comp",
        threat_badges=("AV7",),
    ),
    HostNode("browser", Box(-384, 44, 140, 64), ("Operator", "Browser"), "actor", "comp", 2),
    HostNode(
        "agent",
        Box(420, 142, 244, 76),
        ("External AI Agent /", "MCP Client"),
        "actor",
        "comp",
        2,
        threat_badges=("AV3",),
    ),
    HostNode(
        "langflow",
        Box(718, 142, 190, 76),
        ("Langflow", ":7860"),
        "comp-ui",
        "surf",
        1,
        ("AS10 Langflow", ":7860"),
        threat_badges=("AV1", "AV3", "AV5", "AV9"),
    ),
    HostNode(
        "demo",
        Box(952, 142, 186, 76),
        ("Demo UI", ":5173"),
        "comp-ui",
        "surf",
        1,
        ("AS11 Demo UI", ":5173"),
        threat_badges=("AV1", "AV5", "AV9"),
    ),
    HostNode(
        "ctrlplane",
        Box(1154, 142, 224, 76),
        ("Control Plane", ":8080"),
        "comp-ui",
        "surf",
        1,
        ("AS4 Control Plane", ":8080"),
        threat_badges=("AV1", "AV5", "AV9"),
    ),
    # Row 2: MCP Services
    HostNode(
        "parsers",
        Box(36, 378, 226, 98),
        ("Media", "parsers"),
        "comp-mcp",
        "surf",
        2,
        ("AS5 Media", "parsers"),
        threat_badges=("AV2",),
    ),
    HostNode(
        "mp",
        Box(304, 378, 306, 98),
        ("media-processing", ":8765"),
        "comp-mcp",
        "surf",
        1,
        ("AS1 media-processing", ":8765"),
        threat_badges=("AV1", "AV4"),
    ),
    HostNode(
        "mc",
        Box(680, 378, 260, 98),
        ("media-curation", ":8766"),
        "comp-mcp",
        "surf",
        1,
        ("AS2 media-curation", ":8766"),
        threat_badges=("AV1", "AV4"),
    ),
    HostNode(
        "vcs",
        Box(1124, 378, 256, 98),
        ("video-curation-", "search", ":8000"),
        "comp-mcp",
        "surf",
        2,
        ("AS3 video-", "curation-search", ":8000"),
        threat_badges=("AV1", "AV4"),
    ),
    # Row 3 Left: Storage & State / Data at Rest
    HostNode(
        "workspace",
        Box(36, 642, 288, 102),
        ("Media", "Workspace"),
        "store",
        "stores",
        2,
        ("AS7 Media", "Workspace"),
        threat_badges=("AV2", "AV3", "AV8"),
    ),
    HostNode("openvino", Box(36, 760, 288, 96), ("OpenVINO", "Model Cache"), "store", "store", 2),
    HostNode(
        "secrets",
        Box(36, 872, 288, 98),
        ("Secrets", "on disk"),
        "store",
        "stores",
        2,
        ("AS9 Secrets", "on disk"),
        threat_badges=("AV6", "AV8"),
    ),
    HostNode(
        "postgres",
        Box(360, 642, 332, 214),
        ("PostgreSQL + pgvector", ":5432"),
        "store",
        "store",
        arch_badges=("Agentic Toolkit",),
        text_y_offset=-52.0,
    ),
    HostNode(
        "model_out",
        Box(378, 756, 296, 84),
        ("Model &", "OCR output"),
        "subbox",
        "surf",
        2,
        ("AS6 Model &", "OCR output"),
        threat_badges=("AV3",),
    ),
    HostNode("weights", Box(360, 872, 332, 98), ("Model Weight", "Volumes"), "store", "store", 2),
    # Row 3 Right: Model Serving
    HostNode(
        "litellm",
        Box(752, 642, 384, 110),
        ("LiteLLM Gateway", ":4000"),
        "comp-llm",
        "comp",
        arch_badges=("Agentic Toolkit",),
    ),
    HostNode("redis", Box(1168, 642, 210, 110), ("Redis", ":6379"), "store", "store", arch_badges=("Agentic Toolkit",)),
    HostNode(
        "vllm",
        Box(752, 838, 384, 132),
        ("vLLM CPU Servers", "model-net only"),
        "comp-llm",
        "comp",
        arch_badges=("Agentic Toolkit",),
    ),
    HostNode("florence", Box(1168, 838, 210, 132), ("Florence-2", "model-net only"), "comp-llm", "comp"),
)

# Shared flows strictly in Initiator -> Destination direction.
# Blue: MCP / HTTP / API calls (.flow), DB / cache connections (dashed .flow-db). Green dotted: file access.
HOST_FLOWS: tuple[FlowSpec, ...] = (
    # Operator Browser -> SSH tunnel -> Langflow, Demo UI & Control Plane (top corridor above External AI Agent)
    FlowSpec(((-244, 76), (1266, 76), (1266, 138)), "flow", True),
    FlowSpec(((813, 76), (813, 138)), "flow", True),
    FlowSpec(((1045, 76), (1045, 138)), "flow", True),
    # Demo UI -> Langflow (runs the default flow through the Langflow API)
    FlowSpec(((952, 180), (912, 180)), "flow", True),
    # External AI Agent & Langflow -> MCP Services bus
    FlowSpec(((542, 218), (542, 306), (457, 306), (457, 374)), "flow", True),
    FlowSpec(((542, 306), (1250, 306), (1250, 374)), "flow", True),
    FlowSpec(((810, 306), (810, 374)), "flow", True),
    FlowSpec(((810, 218), (810, 306)), "flow", False),
    # Langflow, Demo UI & Control Plane -> LiteLLM Gateway (right corridor)
    FlowSpec(((880, 218), (880, 248), (1418, 248), (1418, 574), (940, 574), (940, 638)), "flow", True),
    FlowSpec(((990, 218), (990, 248)), "flow", False),
    FlowSpec(((1320, 218), (1320, 248)), "flow", False),
    # MCP inter-service calls (media-curation orchestrates siblings; media-processing invokes parsers)
    FlowSpec(((680, 427), (614, 427)), "flow", True),
    FlowSpec(((940, 427), (1120, 427)), "flow", True),
    FlowSpec(((304, 427), (266, 427)), "flow", True),
    # File / storage access (Green): Media parsers & media-processing -> Workspace & OpenVINO cache
    FlowSpec(((149, 476), (149, 638)), "flow-data", True),
    FlowSpec(((374, 476), (374, 572), (262, 572), (262, 638)), "flow-data", True),
    FlowSpec(((400, 476), (400, 612), (336, 612), (336, 808), (328, 808)), "flow-data", True),
    # Database connections (Blue dashed; obvious labels omitted): media-curation, video-curation-search & Demo UI
    FlowSpec(((827, 476), (827, 514), (526, 514), (526, 638)), "flow-db", True),
    FlowSpec(((1152, 476), (1152, 514), (827, 514)), "flow-db", False),
    FlowSpec(((1104, 218), (1104, 514)), "flow-db", False),
    # Model inference API calls (Blue): media-processing & video-curation-search -> LiteLLM
    FlowSpec(((550, 476), (550, 544), (835, 544), (835, 638)), "flow", True),
    FlowSpec(((1276, 476), (1276, 544), (890, 544), (890, 638)), "flow", True),
    # LiteLLM -> PostgreSQL & Redis (Blue dashed; obvious labels omitted)
    FlowSpec(((752, 697), (696, 697)), "flow-db", True),
    FlowSpec(((1136, 697), (1164, 697)), "flow-db", True),
    # LiteLLM -> vLLM & Florence-2 (Blue)
    FlowSpec(((944, 752), (944, 834)), "flow", True),
    FlowSpec(((1044, 752), (1044, 796), (1273, 796), (1273, 834)), "flow", True),
    # Model servers -> Model Weight Volumes (Green; obvious labels omitted)
    FlowSpec(((752, 920), (696, 920)), "flow-data", True),
    FlowSpec(((1273, 970), (1273, 982), (718, 982), (718, 944), (696, 944)), "flow-data", True),
)

# Relative labels for non-obvious shared flows (DB/cache/weights labels intentionally omitted)
HOST_FLOW_LABELS: tuple[Label, ...] = (
    Label(Pt(-136, 83), "SSH tunnel", "tl"),
    Label(Pt(720, 67), "HTTP", "fl"),
    Label(Pt(718, 297), "MCP (HTTP)", "fl"),
    Label(Pt(647, 414), "MCP", "fl"),
    Label(Pt(1020, 414), "index_chunk", "fl"),
    Label(Pt(1396, 565), "status / OpenAI", "fl", "end"),
    Label(Pt(149, 558), "read inputs", "fld"),
    Label(Pt(328, 563), "artifacts", "fld"),
    Label(Pt(700, 535), "vision / ASR", "fl"),
    Label(Pt(1105, 535), "embed / rerank", "fl"),
    Label(Pt(855, 804), "OpenAI HTTP", "fl"),
    Label(Pt(1182, 787), "OpenAI HTTP", "fl"),
)


def _render_host(canvas: Canvas, ox: float, threat: bool) -> None:
    """Draw the shared Single-Host Deployment frame, groups, boxes, flows, and the operator's SSH tunnel."""
    canvas.rect(Box(ox, HOST_Y, HOST_W, HOST_H), "host", 14)
    canvas.text(Label(Pt(ox + 24, HOST_Y + 40), "Single-Host Deployment", "ht", "start"))
    for grp in HOST_GROUPS:
        title = grp.threat_title if threat else grp.arch_title
        cls = grp.threat_cls if threat else grp.arch_cls
        canvas.group(grp.box.shift(ox, HOST_Y), title, cls)
    for node in HOST_NODES:
        rows = (node.threat_rows or node.arch_rows) if threat else node.arch_rows
        cls = node.threat_cls if threat else node.arch_cls
        badges = node.threat_badges if threat else node.arch_badges
        canvas.shape(Shape(node.box.shift(ox, HOST_Y), rows, cls, badges, node.text_y_offset, node.bold_rows))
    for flow in HOST_FLOWS:
        canvas.path(_polyline_path(flow.points, ox, HOST_Y), flow.cls, flow.arrow)
    canvas.tunnel(SSH_TUNNEL.shift(ox, HOST_Y), ox - 18)  # padlock between workstation and host frames
    for lbl in HOST_FLOW_LABELS:
        canvas.text(Label(Pt(lbl.at.x + ox, lbl.at.y + HOST_Y), lbl.text, lbl.cls, lbl.anchor))


# 1. System Architecture Overview


OVERVIEW_LEGEND: tuple[tuple[str, str], ...] = (
    ("actor", "Client / Operator"),
    ("comp-mcp", "MCP Server"),
    ("comp-ui", "Management UI"),
    ("comp-llm", "Model Gateway / Server"),
    ("store", "Database / Storage"),
    ("subbox", "Stored Data Subbox"),
    ("flow", "MCP / HTTP / API call"),
    ("flow-db", "DB / cache connection"),
    ("flow-data", "File / volume access"),
    ("tunnel", "SSH port forwarding"),
)


def _overview_legend(canvas: Canvas) -> None:  # vertical, in the left column, bottom-aligned with the host frame
    height = 68 + 54 * len(OVERVIEW_LEGEND)
    top = HOST_Y + HOST_H - height
    canvas.legend_box(Box(20, top, 364, height), "#cbd5e1")
    canvas.badges(Pt(382, top + 24), ("Agentic Toolkit",))
    for i, (cls, text) in enumerate(OVERVIEW_LEGEND):
        y = top + 74 + 54 * i  # row centre
        if cls == "store":
            canvas.cylinder(Box(48, y - 16, 48, 32), cls)
        elif cls == "tunnel":
            canvas.path(f"M36,{y:g} L108,{y:g}", "flow", False)
            canvas.tunnel(Box(40, y - 15, 64, 30))
        elif cls.startswith("flow"):
            canvas.path(f"M38,{y:g} L104,{y:g}", cls)
        else:
            canvas.rect(Box(48, y - 14, 48, 28), cls, 14 if cls == "actor" else 6)
        canvas.text(Label(Pt(122, y + 7), text, "lg", "start"))


def architecture_overview() -> str:
    title = "Media AI Framework: system architecture and component connections"
    canvas = Canvas(HOST_OX + HOST_W + 20, HOST_Y + HOST_H + 20, title, ARCH_THEME)
    _render_host(canvas, HOST_OX, threat=False)
    _overview_legend(canvas)
    return canvas.svg()


# 2 & 3. Architecture Sequence Diagrams (compact width + 24px arrow labels)


def _draw_sequence(spec: SequenceSpec) -> str:
    canvas = Canvas(spec.width, spec.height, spec.title, ARCH_THEME)
    top = 26
    box_h = 84
    half = spec.box_width / 2
    for box, label in spec.phases:
        canvas.phase_band(box, label)
    for p in spec.participants:
        canvas.path(f"M{p.x:g},{top + box_h:g} L{p.x:g},{spec.lifeline_bottom:g}", "life", False)
        canvas.shape(Shape(Box(p.x - half, top, spec.box_width, box_h), p.rows, p.cls, (), 0.0, p.bold_rows, 23.0))
    for number, msg in enumerate(spec.messages, start=1):
        x1 = _participant_x(spec.participants, msg.source)
        x2 = _participant_x(spec.participants, msg.target)
        step = 1 if x2 > x1 else -1
        canvas.path(f"M{x1 + step * 8:g},{msg.y:g} L{x2 - step * 5:g},{msg.y:g}", msg.kind)
        badge_cls = "step-data" if msg.kind == "flow-data" else "step"
        canvas.raw(f'<circle cx="{x1 + step * 24:g}" cy="{msg.y:g}" r="15" class="{badge_cls}"/>')
        canvas.text(Label(Pt(x1 + step * 24, msg.y + 5.5), str(number), "bt"))
        text_cls = "mlb" if msg.kind in ("flow", "flow-db") else ("mlg" if msg.kind == "flow-data" else "ml")
        for i, row in enumerate(reversed(msg.text)):
            canvas.text(Label(Pt((x1 + x2) / 2, msg.y - 14 - i * 27), row, text_cls))
    for box, rows in spec.notes:
        canvas.rect(box, "note", 6)
        canvas.rows(Pt(box.x + box.w / 2, box.y + box.h / 2), rows, 26, len(rows))

    ly = spec.lifeline_bottom + 26
    canvas.legend_box(Box(20, ly, spec.width - 40, 102), "#cbd5e1", title_offset=32)
    samples = (
        (44, "flow", "MCP / HTTP / API call"),
        (390, "flow-db", "Database connection"),
        (730, "flow-data", "File / volume access"),
        (1070, "reply", "Tool / API response"),
    )
    for x, cls, text in samples:
        canvas.path(f"M{x},{ly + 70:g} L{x + 68},{ly + 70:g}", cls)
        canvas.text(Label(Pt(x + 84, ly + 77), text, "lg", "start"))
    return canvas.svg()


CURATION_SPEC = SequenceSpec(
    width=1540,
    height=1942,
    title="Media AI Framework: video curation and indexing flow",
    box_width=196,
    participants=(
        Participant("agent", 122, ("AI Agent",), "actor", 1),
        Participant("mc", 340, ("media-", "curation", ":8766"), "comp-mcp", 2),
        Participant("mp", 558, ("media-", "processing", ":8765"), "comp-mcp", 2),
        Participant("ws", 776, ("Media", "Workspace"), "store", 2),
        Participant("ll", 994, ("LiteLLM +", "Models"), "comp-llm", 2),
        Participant("vcs", 1212, ("video-curation-", "search", ":8000"), "comp-mcp", 2),
        Participant("pg", 1422, ("PostgreSQL",), "store", 1),
    ),
    phases=(
        (Box(20, 128, 1500, 412), "1. Discovery & Job Submission"),
        (Box(20, 558, 1500, 644), "2. Visual Pipeline"),
        (Box(20, 1220, 1500, 384), "3. Speech Pipeline & Completion"),
        (Box(20, 1622, 1500, 162), "4. Progress Polling"),
    ),
    messages=(
        Message("agent", "mp", 206, ("list_workspace_inputs()",)),
        Message("mp", "ws", 268, ("Hash inputs/",), "flow-data"),
        Message("mp", "agent", 328, ("URIs + SHA-256",), "reply"),
        Message("agent", "mc", 392, ("start_curation()",)),
        Message("mc", "pg", 454, ("Queue job",), "flow-db"),
        Message("mc", "agent", 516, ("job_id",), "reply"),
        Message("mc", "mp", 638, ("probe_video()",)),
        Message("mp", "ws", 700, ("Verify & read",), "flow-data"),
        Message("mc", "mp", 792, ("sample_frames", "+ detect")),
        Message("mp", "ws", 856, ("Write frames",), "flow-data"),
        Message("mc", "mp", 920, ("caption_image()",)),
        Message("mp", "ll", 984, ("VLM completions",)),
        Message("mc", "vcs", 1048, ("index_chunk()",)),
        Message("vcs", "ll", 1112, ("Embeddings",)),
        Message("vcs", "pg", 1176, ("Upsert vectors",), "flow-db"),
        Message("mc", "mp", 1336, ("extract +", "transcribe_audio()")),
        Message("mp", "ll", 1400, ("Whisper ASR",)),
        Message("mc", "vcs", 1462, ("index_chunk()",)),
        Message("vcs", "pg", 1524, ("Upsert text",), "flow-db"),
        Message("mc", "pg", 1582, ("Checkpoint job",), "flow-db"),
        Message("agent", "mc", 1700, ("get_curation_job()",)),
        Message("mc", "agent", 1764, ("Status & counts",), "reply"),
    ),
    notes=((Box(38, 1300, 260, 82), ("Frames & text", "bypass AI Agent")),),
    lifeline_bottom=1800,
)

SEARCH_SPEC = SequenceSpec(
    width=1460,
    height=1388,
    title="Media AI Framework: hybrid search and evidence retrieval flow",
    box_width=210,
    participants=(
        Participant("agent", 128, ("AI Agent",), "actor", 1),
        Participant("vcs", 368, ("video-curation-", "search", ":8000"), "comp-mcp", 2),
        Participant("ll", 608, ("LiteLLM +", "Models"), "comp-llm", 2),
        Participant("pg", 848, ("PostgreSQL",), "store", 1),
        Participant("mp", 1088, ("media-", "processing", ":8765"), "comp-mcp", 2),
        Participant("ws", 1328, ("Media", "Workspace"), "store", 2),
    ),
    phases=(
        (Box(20, 128, 1420, 504), "1. Hybrid Search & Reranking"),
        (Box(20, 650, 1420, 268), "2. Evidence Retrieval"),
        (Box(20, 936, 1420, 290), "3. On-Demand Media Inspection"),
    ),
    messages=(
        Message("agent", "vcs", 206, ("search(query)",)),
        Message("vcs", "ll", 272, ("Embed query",)),
        Message("ll", "vcs", 338, ("Query vector",), "reply"),
        Message("vcs", "pg", 404, ("Hybrid search + RRF",), "flow-db"),
        Message("vcs", "ll", 470, ("Rerank hits",)),
        Message("vcs", "pg", 536, ("Log search_trace",), "flow-db"),
        Message("vcs", "agent", 602, ("Ranked moments",), "reply"),
        Message("agent", "vcs", 732, ("retrieve_evidence()",)),
        Message("vcs", "pg", 804, ("Fetch evidence + audit",), "flow-db"),
        Message("vcs", "agent", 884, ("Evidence + URIs",), "reply"),
        Message("agent", "mp", 1020, ("clip / OCR / track",)),
        Message("mp", "ws", 1114, ("Read / write", "artifacts"), "flow-data"),
        Message("mp", "agent", 1192, ("Typed result",), "reply"),
    ),
    notes=(),
    lifeline_bottom=1244,
)


# 4. Threat-model architecture diagram (shared Single-Host layout shifted by THREAT_OX)

THREAT_OX = HOST_OX


def _th(x: float, y: float) -> tuple[float, float]:
    """Host-relative point -> absolute threat-diagram point (for attack paths that end inside the host)."""
    return (THREAT_OX + x, HOST_Y + y)


THREAT_EXT_DOMAINS: tuple[tuple[Box, str, str], ...] = (
    (Box(20, 156, 300, 214), "TD0 Internet & suppliers", "domu"),
    (Box(20, 614, 300, 138), "TD8 Untrusted media", "domu"),
    (Box(20, 884, 300, 136), "TD9 Other local UIDs", "domu"),
)

THREAT_EXT_SHAPES: tuple[Shape, ...] = (
    Shape(Box(38, 202, 264, 44), ("Hugging Face",), "comp"),
    Shape(Box(38, 256, 264, 44), ("Container registries",), "comp"),
    Shape(Box(38, 310, 264, 44), ("GitHub",), "comp"),
    Shape(Box(20, 402, 300, 64), ("ADV6 Malicious", "Employee"), "actor", (), 0.0, 2, 24.0),
    Shape(Box(20, 490, 300, 86), ("ADV5 Network", "Adversary", "TD1 browser / LAN"), "actor", (), 0.0, 2, 23.0),
    Shape(Box(38, 668, 264, 68), ("Video & audio", "files"), "comp", (), 0.0, 2, 24.0),
    Shape(Box(20, 788, 300, 72), ("ADV2 / ADV3", "Media & ML"), "actor", (), 0.0, 2, 24.0),
    Shape(Box(38, 932, 264, 72), ("ADV1 Local", "process"), "actor", (), 0.0, 2, 24.0),
)

# Attack paths strictly in Initiator -> Destination direction (Red, dashed .atk)
THREAT_ATTACKS: tuple[FlowSpec, ...] = (
    # ADV6 -> TD0 (compromises upstream supplier)
    FlowSpec(((170, 402), (170, 374)), "atk", True),
    # Installer -> TD0 (AV7: installer initiates download from compromised upstream)
    FlowSpec(((THREAT_OX + 36, HOST_Y + 196), (324, HOST_Y + 196)), "atk", True),
    # ADV5 (malicious web page / DNS rebinding) -> Langflow, Demo UI, Control Plane & MCP Services (AV1, AV5)
    FlowSpec(((320, 533), (356, 533), (356, HOST_Y + 276), _th(1200, 276), _th(1200, 222)), "atk"),
    FlowSpec(((THREAT_OX + 760, HOST_Y + 276), (THREAT_OX + 760, HOST_Y + 222)), "atk", True),
    FlowSpec(((THREAT_OX + 1050, HOST_Y + 276), (THREAT_OX + 1050, HOST_Y + 222)), "atk", True),
    FlowSpec(((THREAT_OX + 392, HOST_Y + 276), (THREAT_OX + 392, HOST_Y + 374)), "atk", True),
    FlowSpec(((THREAT_OX + 700, HOST_Y + 276), (THREAT_OX + 700, HOST_Y + 374)), "atk", True),
    FlowSpec(((THREAT_OX + 1160, HOST_Y + 276), (THREAT_OX + 1160, HOST_Y + 374)), "atk", True),
    # ADV2 / ADV3 -> TD8 -> AS7 Media Workspace (AV2, AV3)
    FlowSpec(((170, 788), (170, 756)), "atk", True),
    FlowSpec(((320, HOST_Y + 690), (THREAT_OX + 32, HOST_Y + 690)), "atk", True),
    # Compromised AS1 media-processing -> AS9 Secrets on disk (AV6)
    FlowSpec((_th(420, 476), _th(420, 622), _th(348, 622), _th(348, 920), _th(328, 920)), "atk"),
    # Hijacked External AI Agent -> AS2 media-curation (AV4)
    FlowSpec((_th(640, 218), _th(640, 358), _th(872, 358), _th(872, 374)), "atk"),
    FlowSpec(((302, HOST_Y + 940), (THREAT_OX + 32, HOST_Y + 940)), "atk"),  # ADV1 -> AS9 (AV8; AV9 as badges)
)

THREAT_ATTACK_LABELS: tuple[Label, ...] = (
    Label(Pt(186, 394), "compromise", "al", "start"),
    Label(Pt(388, HOST_Y + 184), "AV7", "al"),
    Label(Pt(596, HOST_Y + 266), "AV1 DNS rebinding", "al"),
    Label(Pt(THREAT_OX + 1290, HOST_Y + 266), "AV1, AV5", "al"),
    Label(Pt(388, HOST_Y + 676), "AV2, AV3", "al"),
    Label(Pt(THREAT_OX + 430, HOST_Y + 566), "AV6", "al", "start"),
    Label(Pt(THREAT_OX + 770, HOST_Y + 351), "AV4", "al"),
    Label(Pt(388, HOST_Y + 926), "AV8", "al"),
)


def _threat_architecture_legend(canvas: Canvas, top: float) -> None:
    canvas.legend_box(Box(20, top, THREAT_OX + HOST_W, 230), "#c9ccd1", fill="none")
    canvas.swatches(
        (
            (Box(40, top + 48, 48, 28), "dom", "Trust domain (TDn)"),
            (Box(40, top + 92, 48, 28), "domu", "Untrusted domain"),
            (Box(40, top + 136, 48, 28), "comp", "Component"),
            (Box(380, top + 48, 48, 28), "surf", "Attack surface (ASn)"),
            (Box(380, top + 136, 48, 28), "actor", "Adversary (ADVn)"),
        )
    )
    canvas.cylinder(Box(380, top + 90, 48, 32), "store")
    canvas.text(Label(Pt(440, top + 113), "Data store (red: surface)", "lg", "start"))
    for i, cls in enumerate(("flow", "flow-db", "flow-data", "atk")):
        canvas.path(f"M745,{top + 62 + 44 * i:g} L812,{top + 62 + 44 * i:g}", cls)
    canvas.badges(Pt(1248, top + 62), ("AVn",))
    canvas.path(f"M1184,{top + 194:g} L1256,{top + 194:g}", "flow", False)
    canvas.tunnel(Box(1188, top + 179, 64, 30))
    notes = (
        (Pt(826, top + 69), "MCP / HTTP / API call"),
        (Pt(826, top + 113), "DB / cache connection"),
        (Pt(826, top + 157), "File / volume access"),
        (Pt(826, top + 201), "Attack (initiator -> target)"),
        (Pt(1264, top + 69), "Attack vectors on surface"),
        (Pt(1270, top + 201), "SSH port forwarding"),
        (Pt(1188, top + 113), "Every port on 127.0.0.1 only"),
        (Pt(1188, top + 157), "Full AV3: prompt-injection flow chart"),
    )
    for at, text in notes:
        canvas.text(Label(at, text, "lg", "start"))


def threat_model_architecture() -> str:
    title = "Media AI Framework: trust domains, attack surfaces and attack vectors"
    canvas = Canvas(THREAT_OX + HOST_W + 40, 1296, title, THREAT_THEME)
    for box, title, cls in THREAT_EXT_DOMAINS:
        canvas.group(box, title, cls)
    for shape in THREAT_EXT_SHAPES:
        canvas.shape(shape)
    _render_host(canvas, THREAT_OX, threat=True)
    for atk in THREAT_ATTACKS:
        canvas.path(_polyline_path(atk.points), atk.cls, atk.arrow)
    for lbl in THREAT_ATTACK_LABELS:
        canvas.text(lbl)
    _threat_architecture_legend(canvas, 1044)
    return canvas.svg()


# 5. Indirect prompt-injection sequence diagram (compact width + 24px arrow labels)

THREAT_SEQ_PARTICIPANTS: tuple[Participant, ...] = (
    Participant("author", 112, ("ADV3", "Adversary", "TD8"), "actor", 2),
    Participant("ws", 312, ("Media", "Workspace", "TD7"), "stores", 2),
    Participant("agent", 512, ("AI Agent", "TD3"), "comp", 1),
    Participant("mc", 712, ("media-", "curation", "TD5"), "surf", 2),
    Participant("mp", 912, ("media-", "processing", "TD5"), "surf", 2),
    Participant("ll", 1112, ("LiteLLM +", "Models", "TD6"), "comp", 2),
    Participant("vcs", 1312, ("video-cur.-", "search", "TD5"), "surf", 2),
    Participant("pg", 1508, ("PostgreSQL", "(AS6)", "TD7"), "stores", 2),
)

THREAT_SEQ_MESSAGES: tuple[Message, ...] = (
    Message("author", "ws", 204, ("Plant malicious", "media"), "flow-data", tainted=True),
    Message("agent", "mc", 282, ("start_curation()",)),
    Message("mc", "mp", 368, ("sample / caption", "/ transcribe")),
    Message("mp", "ll", 448, ("Frames +", "prompt")),
    Message("ll", "mp", 534, ("Injected caption", "/ transcript"), "reply", tainted=True),
    Message("mp", "mc", 674, ("Tainted", "tool result"), "reply", tainted=True),
    Message("mc", "vcs", 748, ("index_chunk()",), tainted=True),
    Message("vcs", "pg", 834, ("Store in AS6", "(agentdb)"), "flow-db", tainted=True),
    Message("agent", "vcs", 974, ("search(query)",)),
    Message("vcs", "agent", 1046, ("Search hit (injected text)",), "reply", tainted=True),
)

THREAT_SEQ_NOTES: tuple[tuple[Box, tuple[str, ...]], ...] = (
    (Box(805, 560, 420, 62), ("AV3: text not marked untrusted",)),
    (Box(1210, 862, 370, 62), ("AV3 persisted in AS6",)),
)


def _threat_seq_message(canvas: Canvas, number: int, message: Message) -> None:
    x1 = _participant_x(THREAT_SEQ_PARTICIPANTS, message.source)
    x2 = _participant_x(THREAT_SEQ_PARTICIPANTS, message.target)
    step = 1 if x2 > x1 else -1
    cls = ("atks" if message.kind != "reply" else "atk") if message.tainted else message.kind
    canvas.path(f"M{x1 + step * 8:g},{message.y:g} L{x2 - step * 5:g},{message.y:g}", cls)
    badge_cls = "step-atk" if message.tainted else ("step-data" if message.kind == "flow-data" else "step")
    canvas.raw(f'<circle cx="{x1 + step * 24:g}" cy="{message.y:g}" r="15" class="{badge_cls}"/>')
    canvas.text(Label(Pt(x1 + step * 24, message.y + 5.5), str(number), "bt"))
    text_cls = "mla" if message.tainted else ("mlg" if message.kind == "flow-data" else "mlb")
    for i, row in enumerate(reversed(message.text)):
        canvas.text(Label(Pt((x1 + x2) / 2, message.y - 16 - i * 27), row, text_cls))


def _threat_seq_legend(canvas: Canvas, top: float) -> None:
    canvas.legend_box(Box(20, top, 1580, 146), "#c9ccd1")
    samples = (
        (44, top + 68, "flow", "API / MCP call"),
        (370, top + 68, "flow-data", "File access"),
        (705, top + 68, "atks", "Tainted call / write"),
        (1080, top + 68, "atk", "Tainted reply"),
    )
    for x, y, cls, text in samples:
        canvas.path(f"M{x},{y:g} L{x + 66},{y:g}", cls)
        canvas.text(Label(Pt(x + 80, y + 7), text, "lg", "start"))
    canvas.hexagon(Hexagon(Pt(80, top + 116), (), 72, 34))
    canvas.text(Label(Pt(130, top + 123), "Environment control (agent policy & human approval)", "lg", "start"))


def threat_model_prompt_injection() -> str:
    title = "Media AI Framework: indirect prompt injection from media content to an AI agent"
    canvas = Canvas(1620, 1424, title, THREAT_THEME)
    top, box_h, bottom = 26, 88, 1086
    for p in THREAT_SEQ_PARTICIPANTS:
        canvas.path(f"M{p.x:g},{top + box_h:g} L{p.x:g},{bottom:g}", "life", False)
        canvas.shape(Shape(Box(p.x - 92, top, 184, box_h), p.rows, p.cls, (), 0.0, p.bold_rows, 24.0))
    for box, rows in THREAT_SEQ_NOTES:
        canvas.rect(box, "note")
        canvas.rows(Pt(box.x + box.w / 2, box.y + box.h / 2), rows, 24, len(rows))
    for number, message in enumerate(THREAT_SEQ_MESSAGES, start=1):
        _threat_seq_message(canvas, number, message)
    agent = _participant_x(THREAT_SEQ_PARTICIPANTS, "agent")
    outcome = ("Agent policy & human approval", "decide whether it executes")
    canvas.hexagon(Hexagon(Pt(agent, 1172), outcome, 490, 86))
    canvas.path(f"M{agent:g},{bottom:g} L{agent:g},1129", "atk", False)
    _threat_seq_legend(canvas, 1254)
    return canvas.svg()


def main() -> None:
    outputs = {
        "architecture_overview.svg": architecture_overview(),
        "architecture_curation_flow.svg": _draw_sequence(CURATION_SPEC),
        "architecture_search_flow.svg": _draw_sequence(SEARCH_SPEC),
        "threat_model_architecture.svg": threat_model_architecture(),
        "threat_model_prompt_injection.svg": threat_model_prompt_injection(),
    }
    for name, content in outputs.items():
        (OUT_DIR / name).write_text(content, encoding="utf-8")
        print(f"wrote {OUT_DIR / name}")


if __name__ == "__main__":
    main()
