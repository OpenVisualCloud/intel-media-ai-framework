"""Generate all documentation SVG diagrams in docs/images/.

Outputs (next to this script):
- architecture_overview.svg, architecture_curation_flow.svg, architecture_search_flow.svg (docs/architecture.md)
- threat_model_architecture.svg, threat_model_prompt_injection.svg (docs/threat_model.md, sections 7-8)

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


class Label(NamedTuple):
    at: Pt
    text: str
    cls: str = "fl"
    anchor: str = "middle"


class Shape(NamedTuple):
    """A node, data store or actor: its box, its text rows (the first one bold), its CSS class, its badges."""

    box: Box
    rows: tuple[str, ...]
    cls: str = "comp"
    badges: tuple[str, ...] = ()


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
    participants: tuple[Participant, ...]
    phases: tuple[tuple[Box, str], ...]
    messages: tuple[Message, ...]
    notes: tuple[tuple[Box, tuple[str, ...]], ...]
    lifeline_bottom: float


def _markers(specs: tuple[tuple[str, str], ...]) -> str:
    # Arrowheads use orient="auto": every SVG renderer supports it, unlike "auto-start-reverse".
    items = [
        f'  <marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">\n'
        f'    <path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
        for mid, color in specs
    ]
    return "\n" + "\n".join(items) + "\n"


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

    def rows(self, centre: Pt, rows: tuple[str, ...], line_height: float = 15) -> None:
        """Centred text rows around centre; the first row is bold."""
        top = centre.y - (len(rows) - 1) * line_height / 2 + 4
        for i, row in enumerate(rows):
            self.text(Label(Pt(centre.x, top + i * line_height), row, "nt" if i == 0 else "nd"))

    def rect(self, box: Box, cls: str, radius: float = 6) -> None:
        self.raw(
            f'<rect x="{box.x:g}" y="{box.y:g}" width="{box.w:g}" height="{box.h:g}" rx="{radius:g}" class="{cls}"/>'
        )

    def group(self, box: Box, title: str, cls: str = "grp") -> None:
        self.rect(box, cls, 10)
        self.text(Label(Pt(box.x + 12, box.y + 20), title, "dt", "start"))

    def phase_band(self, box: Box, title: str) -> None:
        self.rect(box, "phase", 6)
        self.text(Label(Pt(box.x + 12, box.y + 17), title, "pt", "start"))

    def badges(self, top_right: Pt, labels: tuple[str, ...]) -> None:
        """Pill badges, right-aligned on a shape's top edge."""
        x = top_right.x
        for name in reversed(labels):
            width = 8 + 7.2 * len(name)
            x -= width
            self.rect(Box(x, top_right.y - 9, width, 17), "badge", 8)
            self.text(Label(Pt(x + width / 2, top_right.y + 4), name, "bt"))
            x -= 4

    def cylinder(self, box: Box, cls: str) -> None:
        rx, ry = box.w / 2, 10
        self.raw(
            f'<path class="{cls}" d="M{box.x:g},{box.y + ry:g} a{rx:g},{ry} 0 0,0 {box.w:g},0 '
            f'v{box.h - 2 * ry:g} a{rx:g},{ry} 0 0,1 {-box.w:g},0 z"/>'
        )
        self.raw(f'<ellipse class="{cls}" cx="{box.x + rx:g}" cy="{box.y + ry:g}" rx="{rx:g}" ry="{ry}"/>')

    def shape(self, shape: Shape) -> None:
        box = shape.box
        if shape.cls in ("store", "stores"):
            self.cylinder(box, shape.cls)
            centre = Pt(box.x + box.w / 2, box.y + 14 + (box.h - 10) / 2)
        else:
            self.rect(box, shape.cls, 22 if shape.cls == "actor" else 6)
            centre = Pt(box.x + box.w / 2, box.y + box.h / 2)
        self.rows(centre, shape.rows)
        if shape.badges:
            self.badges(Pt(box.x + box.w, box.y), shape.badges)

    def hexagon(self, hexagon: Hexagon) -> None:
        (cx, cy), a, b = hexagon.centre, hexagon.width / 2, hexagon.height / 2
        corners = [(cx - a, cy), (cx - a + 18, cy - b), (cx + a - 18, cy - b)]
        corners += [(cx + a, cy), (cx + a - 18, cy + b), (cx - a + 18, cy + b)]
        points = " ".join(f"{x:g},{y:g}" for x, y in corners)
        self.raw(f'<polygon points="{points}" class="ctl"/>')
        if hexagon.rows:
            self.rows(hexagon.centre, hexagon.rows)

    def path(self, d: str, cls: str = "flow", arrow: bool = True) -> None:
        mid = self.theme.arrow_markers.get(cls, self.theme.default_marker)
        marker = f' marker-end="url(#{mid})"' if arrow else ""
        self.raw(f'<path d="{d}" class="{cls}"{marker}/>')

    def legend_box(self, box: Box, stroke: str, fill: str = "#ffffff", title_offset: float = 26) -> None:
        self.raw(
            f'<rect x="{box.x:g}" y="{box.y:g}" width="{box.w:g}" height="{box.h:g}" '
            f'rx="10" fill="{fill}" stroke="{stroke}"/>'
        )
        self.text(Label(Pt(box.x + 20, box.y + title_offset), "Legend", "lt", "start"))

    def swatches(self, items: tuple[tuple[Box, str, str], ...]) -> None:
        for box, cls, text in items:
            self.rect(box, cls, 13 if cls == "actor" else 6)
            self.text(Label(Pt(box.x + 58, box.y + 18), text, "lg", "start"))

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


# --- Architecture diagrams (docs/architecture.md) ---

ARCH_THEME = Theme(
    style="""
  .bg{fill:#ffffff}
  .host{fill:#fbfcfe;stroke:#334155;stroke-width:2}
  .k8s{fill:#f8fafc;stroke:#475569;stroke-width:1.8;stroke-dasharray:8 5}
  .grp{fill:#f1f5f9;stroke:#94a3b8;stroke-width:1.3;stroke-dasharray:6 4}
  .grp-mcp{fill:#eff6ff;stroke:#60a5fa;stroke-width:1.4;stroke-dasharray:6 4}
  .grp-llm{fill:#f0fdf4;stroke:#4ade80;stroke-width:1.4;stroke-dasharray:6 4}
  .grp-store{fill:#fefce8;stroke:#eab308;stroke-width:1.4;stroke-dasharray:6 4}
  .comp{fill:#ffffff;stroke:#3b82f6;stroke-width:1.6}
  .comp-mcp{fill:#dbeafe;stroke:#1d4ed8;stroke-width:1.8}
  .comp-llm{fill:#dcfce7;stroke:#15803d;stroke-width:1.8}
  .comp-ui{fill:#e0e7ff;stroke:#4338ca;stroke-width:1.6}
  .comp-opt{fill:#f8fafc;stroke:#64748b;stroke-width:1.5;stroke-dasharray:5 3}
  .store{fill:#fef9c3;stroke:#a16207;stroke-width:1.6}
  .actor{fill:#e2e8f0;stroke:#334155;stroke-width:1.6}
  .phase{fill:#f8fafc;stroke:#cbd5e1;stroke-width:1.1}
  .note{fill:#eff6ff;stroke:#3b82f6;stroke-width:1.2}
  .life{fill:none;stroke:#94a3b8;stroke-width:1.2;stroke-dasharray:4 4}
  .flow{fill:none;stroke:#1e40af;stroke-width:1.8}
  .flow-data{fill:none;stroke:#15803d;stroke-width:1.8}
  .flow-opt{fill:none;stroke:#64748b;stroke-width:1.5;stroke-dasharray:6 4}
  .reply{fill:none;stroke:#475569;stroke-width:1.6;stroke-dasharray:6 4}
  .step{fill:#1e40af} .step-data{fill:#15803d} .badge{fill:#0f766e}
  text{fill:#0f172a}
  .ht{font-size:15.5px;font-weight:700;fill:#0f172a}
  .dt{font-size:12.5px;font-weight:700;fill:#334155}
  .pt{font-size:11.5px;font-weight:700;fill:#475569}
  .nt{font-size:12.5px;font-weight:700;fill:#0f172a}
  .nd{font-size:10.8px;fill:#334155}
  .bt{font-size:10.5px;font-weight:700;fill:#ffffff}
  .fl{font-size:10.8px;font-weight:600;fill:#1e3a8a;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .fld{font-size:10.8px;font-weight:600;fill:#166534;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .flo{font-size:10.8px;fill:#475569;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .ml{font-size:11.5px;fill:#0f172a;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .mlb{font-size:11.5px;font-weight:700;fill:#1e3a8a;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .lg{font-size:12px;fill:#1e293b}
  .lt{font-size:13px;font-weight:700;fill:#0f172a}
""",
    markers=(("ab", "#1e40af"), ("ag", "#15803d"), ("as", "#64748b"), ("ar", "#475569")),
    arrow_markers={"flow": "ab", "flow-data": "ag", "flow-opt": "as", "reply": "ar"},
    default_marker="ab",
)

# 1. System Architecture Overview
ARCH_GROUPS: tuple[tuple[Box, str, str], ...] = (
    (Box(40, 62, 620, 114), "Clients & Agents", "grp"),
    (Box(685, 62, 735, 114), "Management UIs (host network, loopback)", "grp"),
    (Box(40, 220, 1380, 194), "MCP Services (mcp-net + agentic-net)", "grp-mcp"),
    (Box(40, 460, 635, 348), "Storage & State", "grp-store"),
    (Box(700, 460, 720, 348), "Model Serving (agentic-net)", "grp-llm"),
)
ARCH_SHAPES: tuple[Shape, ...] = (
    # Clients & Agents
    Shape(
        Box(60, 96, 330, 64),
        (
            "AI Agent / MCP Client",
            "IDE assistants, custom agents, Langflow flows",
            "calls MCP tools over Streamable HTTP",
        ),
        "actor",
    ),
    Shape(
        Box(420, 96, 220, 64),
        ("Operator Browser", "views dashboard & admin UIs", "(via localhost or SSH tunnel)"),
        "actor",
    ),
    # Management UIs
    Shape(
        Box(705, 96, 225, 64),
        ("Control Plane :8080", "React SPA + /proxy & /k8s", "read-only status & links"),
        "comp-ui",
    ),
    Shape(Box(950, 96, 215, 64), ("Langflow :7860", "(optional)", "visual agent-flow builder"), "comp-opt"),
    Shape(Box(1185, 96, 215, 64), ("pgAdmin :5050", "(optional)", "PostgreSQL database UI"), "comp-opt"),
    # MCP Services
    Shape(
        Box(70, 262, 390, 132),
        (
            "media-processing :8765",
            "13 MCP tools (/mcp, /health)",
            "GStreamer + DL Streamer, local OpenVINO models",
            "probe, sample, clip, chunk, detect, track, OCR",
            "calls LiteLLM for caption_image & transcribe_audio",
        ),
        "comp-mcp",
    ),
    Shape(
        Box(535, 262, 360, 132),
        (
            "media-curation :8766",
            "4 MCP tools (/mcp, /health)",
            "async job queue + lease-based worker",
            "orchestrates probe -> sample -> detect -> caption",
            "-> extract/transcribe -> index_chunk",
        ),
        "comp-mcp",
    ),
    Shape(
        Box(970, 262, 420, 132),
        (
            "video-curation-search :8000",
            "7 MCP tools (/mcp, /health)",
            "hybrid dense (pgvector) + sparse (tsvector) search",
            "RRF fusion, reranking, evidence retrieval",
            "index_chunk, reindex, delete_content, audits",
        ),
        "comp-mcp",
    ),
    # Storage & State
    Shape(
        Box(65, 508, 275, 118),
        ("Media Workspace", "inputs/ (source videos, read-only)", "artifacts/ (frames, clips, audio, VTT)"),
        "store",
    ),
    Shape(
        Box(65, 662, 275, 116),
        ("OpenVINO Model Cache", "detection, pose, ReID, OCR profiles", "mounted read-only in media-processing"),
        "store",
    ),
    Shape(
        Box(375, 508, 275, 146),
        (
            "PostgreSQL + pgvector :5432",
            "agentdb: search index & audits",
            "agentdb.curation: curation jobs",
            "litellm: gateway state & keys",
        ),
        "store",
        ("Agentic Toolkit",),
    ),
    Shape(
        Box(375, 682, 275, 96),
        ("Model Weight Volumes", "vllm-model-cache-* (Agentic Toolkit)", "florence2-model-cache (plugin)"),
        "store",
    ),
    # Model Serving
    Shape(
        Box(725, 508, 385, 84),
        ("LiteLLM Gateway :4000", "OpenAI-compatible /v1/* routing + /ui", "chat, embeddings, rerank, audio, vision"),
        "comp-llm",
        ("Agentic Toolkit",),
    ),
    Shape(Box(1155, 504, 240, 92), ("Redis :6379", "LiteLLM routing cache"), "store", ("Agentic Toolkit",)),
    Shape(
        Box(725, 642, 395, 136),
        (
            "vLLM CPU Servers :2080-2088",
            "Reasoning: Qwen3.5-9B / Qwen3-30B-A3B",
            "Embedding: bge-m3 / bge-large-en-v1.5",
            "Rerank: bge-reranker-v2-m3 / base",
            "ASR: whisper-large-v3 / small; opt. Qwen3-VL",
        ),
        "comp-llm",
        ("Agentic Toolkit",),
    ),
    Shape(
        Box(1150, 642, 245, 136),
        (
            "Florence-2 :2089",
            "Transformers + FastAPI",
            "/v1/chat/completions",
            "default lightweight VLM",
            "(plugins/florence2)",
        ),
        "comp-llm",
    ),
    # Optional Kubernetes column (inside Single-Host Deployment)
    Shape(
        Box(1475, 96, 225, 64), ("Kubernetes API", "read-only list of pods,", "deployments & RayClusters"), "comp-opt"
    ),
    Shape(
        Box(1475, 275, 225, 84),
        ("media-processing", "Helm chart (chart/)", "GStreamer + DL Streamer", "hostPath/PVC workspace"),
        "comp-opt",
    ),
    Shape(
        Box(1475, 395, 225, 84),
        ("video-curation-search", "Helm chart (helm-chart/)", "ClusterIP service", "hybrid search + indexing"),
        "comp-opt",
    ),
    Shape(
        Box(1475, 560, 225, 92),
        ("Cluster Backing Services", "LiteLLM gateway", "PostgreSQL + pgvector", "model servers"),
        "comp-opt",
        ("Agentic Toolkit",),
    ),
)
ARCH_FLOWS: tuple[tuple[str, str, bool], ...] = (
    ("M640,128 L702,128", "flow", True),  # Operator browser -> Control Plane
    ("M225,160 L225,259", "flow", True),  # AI Agent -> MCP Services bus
    ("M225,196 L1180,196 L1180,259", "flow", True),
    ("M715,196 L715,259", "flow", True),
    ("M1057,160 L1057,196", "flow-opt", False),  # Langflow -> MCP Services bus
    ("M535,328 L463,328", "flow", True),  # media-curation <-> sibling MCP servers
    ("M895,328 L967,328", "flow", True),
    ("M817,96 L817,44 L1587,44 L1587,93", "flow-opt", True),  # Control Plane -> Kubernetes API
    ("M880,160 L880,185 L1408,185 L1408,480 L975,480 L975,505", "flow-opt", True),  # Control Plane -> LiteLLM
    ("M1292,160 L1292,208 L1430,208 L1430,446 L500,446 L500,505", "flow-opt", True),  # pgAdmin -> PostgreSQL
    ("M202,394 L202,505", "flow-data", True),  # media-processing -> Media Workspace & OpenVINO cache
    ("M100,394 L100,442 L50,442 L50,720 L62,720", "flow-data", True),
    ("M715,394 L715,426 L460,426 L460,505", "flow-data", True),  # media-curation & search -> PostgreSQL
    ("M1070,394 L1070,426 L715,426", "flow-data", False),
    ("M390,394 L390,438 L915,438 L915,505", "flow", True),  # media-processing & search -> LiteLLM
    ("M1230,394 L1230,438 L945,438 L945,505", "flow", True),
    ("M725,550 L653,550", "flow-data", True),  # LiteLLM -> PostgreSQL, Redis, vLLM, Florence-2
    ("M1110,550 L1152,550", "flow-data", True),
    ("M915,592 L915,639", "flow", True),
    ("M1035,592 L1035,616 L1272,616 L1272,639", "flow", True),
    ("M725,730 L653,730", "flow-data", True),  # vLLM -> Model Weight Volumes
    ("M1587,359 L1587,378 L1463,378 L1463,606 L1472,606", "flow-opt", True),  # K8s internal arrows
    ("M1550,479 L1550,557", "flow-opt", True),
)
ARCH_LABELS: tuple[Label, ...] = (
    Label(Pt(40, 44), "Single-Host Deployment", "ht", "start"),
    Label(Pt(671, 118), "HTTP"),
    Label(Pt(460, 191), "MCP (Streamable HTTP)"),
    Label(Pt(499, 318), "MCP"),
    Label(Pt(931, 318), "index_chunk"),
    Label(Pt(1220, 39), "list-only K8s API (kubernetes profile)", "flo"),
    Label(Pt(1398, 474), "GET /health, /v1/models", "flo", "end"),
    Label(Pt(608, 421), "SQL (agentdb + curation)", "fld"),
    Label(Pt(880, 434), "vision / ASR", "fl", "end"),
    Label(Pt(1165, 434), "embed / rerank", "fl"),
    Label(Pt(275, 492), "read inputs / write artifacts", "fld"),
    Label(Pt(689, 540), "SQL", "fld"),
    Label(Pt(1131, 540), "cache", "fld"),
    Label(Pt(875, 622), "OpenAI HTTP", "fl"),
    Label(Pt(1210, 611), "OpenAI HTTP", "fl"),
    Label(Pt(689, 720), "weights", "fld"),
    Label(Pt(1597, 520), "HTTP / SQL", "flo"),
)


def _overview_legend(canvas: Canvas, top: float) -> None:
    canvas.legend_box(Box(20, top, 1720, 172), "#cbd5e1")
    canvas.swatches(
        (
            (Box(40, top + 46, 46, 26), "actor", "Client / Operator"),
            (Box(40, top + 86, 46, 26), "comp-mcp", "MCP Server"),
            (Box(40, top + 126, 46, 26), "comp-ui", "Control Plane UI"),
            (Box(340, top + 46, 46, 26), "comp-llm", "Model Gateway / Model Server"),
            (Box(340, top + 86, 46, 26), "comp-opt", "Optional Component / Kubernetes"),
        )
    )
    canvas.cylinder(Box(340, top + 124, 46, 30), "store")
    canvas.text(Label(Pt(398, top + 144), "Database / Storage / Volume", "lg", "start"))
    canvas.path(f"M720,{top + 58:g} L782,{top + 58:g}", "flow")
    canvas.text(Label(Pt(794, top + 62), "MCP / OpenAI / HTTP request", "lg", "start"))
    canvas.path(f"M720,{top + 98:g} L782,{top + 98:g}", "flow-data")
    canvas.text(Label(Pt(794, top + 102), "Database, cache or file I/O", "lg", "start"))
    canvas.path(f"M720,{top + 138:g} L782,{top + 138:g}", "flow-opt")
    canvas.text(Label(Pt(794, top + 142), "Optional UI / probe / Kubernetes call", "lg", "start"))
    canvas.badges(Pt(1256, top + 58), ("Agentic Toolkit",))
    canvas.text(Label(Pt(1268, top + 62), "Provided by Intel(R) Agentic Toolkit", "lg", "start"))
    canvas.text(Label(Pt(1140, top + 102), "(Enterprise Agent Toolkit, patched; creates agentic-net)", "lg", "start"))
    note = "media-processing and video-curation-search never call each other directly."
    canvas.text(Label(Pt(1140, top + 142), note, "lg", "start"))


def architecture_overview() -> str:
    canvas = Canvas(1760, 1042, "Media AI Framework: system architecture and component connections", ARCH_THEME)
    canvas.rect(Box(20, 20, 1720, 810), "host", 14)
    for box, title, cls in ARCH_GROUPS:
        canvas.group(box, title, cls)
    canvas.group(Box(1450, 62, 270, 746), "Optional Kubernetes", "k8s")
    for shape in ARCH_SHAPES:
        canvas.shape(shape)
    for d, cls, arrow in ARCH_FLOWS:
        canvas.path(d, cls, arrow)
    for label in ARCH_LABELS:
        canvas.text(label)
    _overview_legend(canvas, 850)
    return canvas.svg()


def _draw_sequence(spec: SequenceSpec) -> str:
    canvas = Canvas(spec.width, spec.height, spec.title, ARCH_THEME)
    top = 34
    for box, label in spec.phases:
        canvas.phase_band(box, label)
    for p in spec.participants:
        canvas.path(f"M{p.x:g},{top + 56:g} L{p.x:g},{spec.lifeline_bottom:g}", "life", False)
        canvas.shape(Shape(Box(p.x - 88, top, 176, 56), p.rows, p.cls))
    for number, msg in enumerate(spec.messages, start=1):
        x1 = _participant_x(spec.participants, msg.source)
        x2 = _participant_x(spec.participants, msg.target)
        step = 1 if x2 > x1 else -1
        canvas.path(f"M{x1 + step * 6:g},{msg.y:g} L{x2 - step * 4:g},{msg.y:g}", msg.kind)
        badge_cls = "step-data" if msg.kind == "flow-data" else "step"
        canvas.raw(f'<circle cx="{x1 + step * 17:g}" cy="{msg.y:g}" r="9.5" class="{badge_cls}"/>')
        canvas.text(Label(Pt(x1 + step * 17, msg.y + 3.8), str(number), "bt"))
        text_cls = "mlb" if msg.kind == "flow" else "ml"
        for i, row in enumerate(reversed(msg.text)):
            canvas.text(Label(Pt((x1 + x2) / 2, msg.y - 12 - i * 14), row, text_cls))
    for box, rows in spec.notes:
        canvas.rect(box, "note", 6)
        canvas.rows(Pt(box.x + box.w / 2, box.y + box.h / 2), rows, 14)

    ly = spec.lifeline_bottom + 24
    canvas.legend_box(Box(20, ly, spec.width - 40, 74), "#cbd5e1", title_offset=24)
    samples = (
        (40, "flow", "MCP / HTTP service call"),
        (330, "flow-data", "Database or workspace I/O"),
        (640, "reply", "Tool / API response"),
    )
    for x, cls, text in samples:
        canvas.path(f"M{x},{ly + 50:g} L{x + 56},{ly + 50:g}", cls)
        canvas.text(Label(Pt(x + 68, ly + 54), text, "lg", "start"))
    return canvas.svg()


# 2. Sequence Diagram: Video Curation and Indexing
CURATION_SPEC = SequenceSpec(
    width=1560,
    height=1056,
    title="Media AI Framework: video curation and indexing flow",
    participants=(
        Participant("agent", 110, ("AI Agent", "MCP client"), "actor"),
        Participant("mc", 330, ("media-curation", ":8766 (worker)"), "comp-mcp"),
        Participant("mp", 550, ("media-processing", ":8765 (GStreamer)"), "comp-mcp"),
        Participant("ws", 770, ("Workspace", "inputs/ & artifacts/"), "store"),
        Participant("ll", 990, ("LiteLLM + Models", "VLM, ASR, Embed"), "comp-llm"),
        Participant("vcs", 1210, ("video-curation-search", ":8000 (indexing)"), "comp-mcp"),
        Participant("pg", 1445, ("PostgreSQL", "agentdb + curation"), "store"),
    ),
    phases=(
        (Box(20, 108, 1520, 210), "1. Source Discovery & Async Job Submission"),
        (Box(20, 330, 1520, 304), "2. Visual Pipeline (repeated per frame window, up to 128 frames)"),
        (Box(20, 646, 1520, 188), "3. Speech Pipeline (per audio piece) & Completion"),
        (Box(20, 846, 1520, 96), "4. Progress Polling"),
    ),
    messages=(
        Message("agent", "mp", 156, ("list_workspace_inputs()",)),
        Message("mp", "ws", 184, ("scan & SHA-256 hash inputs/",), "flow-data"),
        Message("mp", "agent", 212, ("workspace://inputs/<file> + expected_sha256",), "reply"),
        Message("agent", "mc", 252, ("start_curation(source_uri, sha256, plan, classification)",)),
        Message("mc", "pg", 280, ("INSERT queued job (curation.job); claim with lease",), "flow-data"),
        Message("mc", "agent", 306, ("job_id (returns immediately; runs in background)",), "reply"),
        Message("mc", "mp", 376, ("probe_video(source_uri, expected_sha256)",)),
        Message("mp", "ws", 404, ("copy verified read-only snapshot; inspect streams",), "flow-data"),
        Message("mc", "mp", 442, ("sample_frames + optional detect_objects (OpenVINO)",)),
        Message("mp", "ws", 470, ("write frame/crop JPEGs to artifacts/",), "flow-data"),
        Message("mc", "mp", 506, ("caption_image(frame & region refs)",)),
        Message("mp", "ll", 532, ("POST /v1/chat/completions (frames -> VLM)",)),
        Message("mc", "vcs", 564, ("index_chunk(frame bundles, <= 30/call)",)),
        Message("vcs", "ll", 590, ("POST /v1/embeddings",)),
        Message("vcs", "pg", 620, ("upsert chunks & 1024-dim vectors (agentdb)",), "flow-data"),
        Message("mc", "mp", 692, ("extract_audio -> transcribe_audio(audio pieces)",)),
        Message("mp", "ll", 720, ("POST /v1/audio/transcriptions (audio -> Whisper ASR)",)),
        Message("mc", "vcs", 756, ("index_chunk(transcript bundles)",)),
        Message("vcs", "pg", 784, ("embed & upsert chunks + indexing_record (agentdb)",), "flow-data"),
        Message("mc", "pg", 816, ("checkpoint completed_units; mark job succeeded / partial",), "flow-data"),
        Message("agent", "mc", 890, ("get_curation_job(job_id)",)),
        Message("mc", "agent", 924, ("status, counts, warnings/errors (no raw captions/frames)",), "reply"),
    ),
    notes=(
        (
            Box(40, 678, 250, 56),
            ("Context efficiency:", "Derived frames, captions and", "transcripts never pass through agent"),
        ),
    ),
    lifeline_bottom=950,
)

# 3. Sequence Diagram: Hybrid Search and Evidence Retrieval
SEARCH_SPEC = SequenceSpec(
    width=1480,
    height=886,
    title="Media AI Framework: hybrid search and evidence retrieval flow",
    participants=(
        Participant("agent", 115, ("AI Agent", "MCP client"), "actor"),
        Participant("vcs", 375, ("video-curation-search", ":8000 (search)"), "comp-mcp"),
        Participant("ll", 635, ("LiteLLM + Models", "Embed & Rerank"), "comp-llm"),
        Participant("pg", 895, ("PostgreSQL", "agentdb (pgvector)"), "store"),
        Participant("mp", 1155, ("media-processing", ":8765 (on-demand)"), "comp-mcp"),
        Participant("ws", 1365, ("Workspace", "inputs/ & artifacts/"), "store"),
    ),
    phases=(
        (Box(20, 108, 1440, 290), "1. Hybrid Dense + Sparse Search & Cross-Encoder Reranking"),
        (Box(20, 412, 1440, 176), "2. Detailed Evidence Retrieval"),
        (Box(20, 602, 1440, 168), "3. Optional On-Demand Media Inspection"),
    ),
    messages=(
        Message("agent", "vcs", 156, ("search(query, tenant, allowed_classifications, top_n)",)),
        Message("vcs", "ll", 196, ("POST /v1/embeddings (embed query text)",)),
        Message("ll", "vcs", 228, ("1024-dim query vector",), "reply"),
        Message("vcs", "pg", 268, ("dense HNSW (pgvector) + sparse (tsvector), RRF fusion",), "flow-data"),
        Message("vcs", "ll", 308, ("POST /v1/rerank (rerank top candidates)",)),
        Message("vcs", "pg", 342, ("INSERT search_trace audit record",), "flow-data"),
        Message("vcs", "agent", 378, ("ranked moments (content_id, chunk_id, time_span, score)",), "reply"),
        Message("agent", "vcs", 464, ("retrieve_evidence(content_id, chunk_id / time_window)",)),
        Message(
            "vcs", "pg", 504, ("fetch captions, detections, transcripts, artifact_refs + read_audit",), "flow-data"
        ),
        Message("vcs", "agent", 554, ("structured evidence + workspace://artifacts/... URIs",), "reply"),
        Message("agent", "mp", 654, ("clip_video / run_frame_ocr / track_objects (matched range)",)),
        Message("mp", "ws", 694, ("read source snapshot; publish derived clip / analysis",), "flow-data"),
        Message("mp", "agent", 738, ("typed result with nanosecond timestamps & artifact SHA-256",), "reply"),
    ),
    notes=(),
    lifeline_bottom=780,
)


# --- Threat-model diagrams (docs/threat_model.md) ---

THREAT_THEME = Theme(
    style="""
  .bg{fill:#ffffff} .host{fill:#fcfcfc;stroke:#444;stroke-width:2}
  .dom{fill:#f6f7f9;stroke:#8a8f98;stroke-width:1.4;stroke-dasharray:7 5}
  .domu{fill:#fff8f0;stroke:#b07a3a;stroke-width:1.4;stroke-dasharray:7 5}
  .comp{fill:#eceff3;stroke:#59606b;stroke-width:1.2} .surf{fill:#ffe1e1;stroke:#c00000;stroke-width:2}
  .store{fill:#dde9fb;stroke:#2b5797;stroke-width:1.4} .stores{fill:#ffe1e1;stroke:#c00000;stroke-width:2}
  .actor{fill:#fff2cc;stroke:#b38600;stroke-width:1.4} .ctl{fill:#d9f5d9;stroke:#1e7b1e;stroke-width:3}
  .note{fill:#fff4f4;stroke:#c00000;stroke-width:1.2}
  .life{fill:none;stroke:#9aa0a8;stroke-width:1.2;stroke-dasharray:4 4}
  .flow{fill:none;stroke:#5f6670;stroke-width:1.6}
  .reply{fill:none;stroke:#5f6670;stroke-width:1.6;stroke-dasharray:6 4}
  .dot{fill:none;stroke:#5f6670;stroke-width:1.6;stroke-dasharray:2 4}
  .atk{fill:none;stroke:#c00000;stroke-width:2.2;stroke-dasharray:8 5}
  .atks{fill:none;stroke:#c00000;stroke-width:2.2}
  .badge{fill:#c00000} .step{fill:#3a3f47} text{fill:#1d1f23}
  .ht{font-size:16px;font-weight:700} .dt{font-size:13px;font-weight:700;fill:#3a3f47}
  .nt{font-size:12.5px;font-weight:700} .nd{font-size:11px;fill:#3a3f47}
  .bt{font-size:10.5px;font-weight:700;fill:#ffffff}
  .fl{font-size:11px;fill:#4a5059;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .ml{font-size:12px;fill:#1d1f23;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .al{font-size:11px;font-weight:700;fill:#c00000;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .mla{font-size:12px;font-weight:700;fill:#c00000;paint-order:stroke;stroke:#ffffff;stroke-width:4px}
  .lg{font-size:12px} .lt{font-size:13px;font-weight:700}
""",
    markers=(("ag", "#5f6670"), ("ar", "#c00000")),
    arrow_markers={"atk": "ar", "atks": "ar"},
    default_marker="ag",
)

# 4. Threat-model architecture diagram
THREAT_DOMAINS: tuple[tuple[Box, str, str], ...] = (
    # External untrusted domains (outside the host)
    (Box(20, 100, 250, 178), "TD0 Internet and suppliers", "domu"),
    (Box(20, 526, 250, 108), "TD9 Untrusted media", "domu"),
    # Row 1 inside Single-Host Deployment: Operator/Loopback/Agent (left) + Management UIs (right)
    (Box(330, 74, 205, 116), "TD2 Operator (root-eq.)", "dom"),
    (Box(550, 74, 165, 116), "TD3 Loopback", "dom"),
    (Box(730, 74, 265, 116), "TD4 AI agent (semi-trusted)", "dom"),
    (Box(1015, 74, 720, 116), "TD5 Management UIs (host network, loopback)", "dom"),
    # Row 2 inside Single-Host Deployment: MCP services
    (Box(330, 238, 1405, 192), "TD6 MCP services (mcp-net + agentic-net)", "dom"),
    # Row 3 inside Single-Host Deployment: Data at rest (left) + Model serving (right)
    (Box(330, 474, 650, 370), "TD8 Data at rest", "dom"),
    (Box(1005, 474, 730, 370), "TD7 Model serving (agentic-net)", "dom"),
    # Optional Kubernetes column inside Single-Host Deployment
    (Box(1760, 74, 260, 770), "TD10 Kubernetes (optional)", "dom"),
)
THREAT_SHAPES: tuple[Shape, ...] = (
    # TD0 and TD9, outside the host
    Shape(Box(35, 130, 220, 40), ("Hugging Face", "model weights")),
    Shape(Box(35, 178, 220, 40), ("Container registries", "images by version tag")),
    Shape(Box(35, 226, 220, 42), ("GitHub", "Enterprise Agent Toolkit")),
    Shape(Box(35, 556, 220, 64), ("Video and audio files", "on-screen text, speech", "any container or codec")),
    # Row 1: TD2, TD4; Row 3: TD8 non-surface stores; TD10 non-surface nodes; Adversaries
    Shape(
        Box(345, 110, 175, 64),
        ("installation.sh, up.sh", "sudo, docker group", "fetch, patch, build, start"),
        badges=("AV7",),
    ),
    Shape(
        Box(745, 110, 235, 64),
        ("AI agent runtime", "Langflow flows, IDE assistants", "can be hijacked by tool output"),
        badges=("AV3",),
    ),
    Shape(
        Box(355, 518, 280, 120),
        ("AS7 Media Workspace", "inputs/ (source videos, read)", "artifacts/ (frames, clips, audio)"),
        "stores",
        ("AV2", "AV3"),
    ),
    Shape(
        Box(355, 676, 280, 120),
        ("OpenVINO Model Cache", "hash-verified profiles", "read-only in media-processing"),
        "store",
    ),
    Shape(
        Box(670, 518, 285, 120),
        ("PostgreSQL :5432", "loopback; agentdb + curation", "LiteLLM state & keys"),
        "store",
    ),
    Shape(
        Box(670, 676, 285, 120),
        ("AS9 Secrets on disk", ".env, vault, init.sql (0600)", "LiteLLM master key copies"),
        "stores",
        ("AV6",),
    ),
    Shape(Box(1780, 110, 220, 64), ("Kubernetes API", "read-only list of pods,", "deployments (list-only RBAC)")),
    Shape(
        Box(1780, 566, 220, 92),
        ("Cluster Backing Services", "LiteLLM gateway,", "PostgreSQL + pgvector,", "model servers"),
    ),
    Shape(Box(20, 32, 250, 48), ("ADV6 Malicious Employee", "compromised upstream supplier"), "actor"),
    Shape(Box(20, 308, 250, 56), ("ADV5 Network Adversary", "web page in a local browser"), "actor"),
    Shape(Box(20, 654, 250, 52), ("ADV2 / ADV3 Media & ML", "malicious content author"), "actor"),
    # Out of scope: no attack surface, so plain components rather than red surfaces.
    Shape(Box(1270, 110, 215, 64), ("Langflow :7860", "(optional)", "out of scope")),
    Shape(Box(1500, 110, 215, 64), ("pgAdmin :5050", "(optional)", "out of scope")),
    Shape(Box(1030, 518, 375, 76), ("LiteLLM :4000", "all interfaces, master key, /ui", "OpenAI routing")),
    Shape(Box(1445, 518, 265, 76), ("Redis :6379", "all interfaces, password", "protected mode off")),
    Shape(
        Box(1030, 634, 375, 84),
        ("vLLM model servers", ":2080-2088, all interfaces, no auth", "2 models with trust-remote-code"),
    ),
    Shape(Box(1445, 634, 265, 84), ("Florence-2 :2089", "loopback, no auth", "data: images only")),
    Shape(Box(1780, 286, 220, 88), ("media-processing", "Helm chart; ClusterIP", "hardened pod")),
    Shape(Box(1780, 410, 220, 88), ("video-curation-search", "Helm chart; ClusterIP", "no SA token")),
)
# Attack-surface nodes (cls="surf") placed identically to architecture_overview.svg.
THREAT_SURFACES: tuple[tuple[tuple[float, float, float, float], tuple[str, ...], tuple[str, ...]], ...] = (
    # TD5 Management UIs
    ((1035, 110, 220, 64), ("AS4 Control plane :8080", "holds LiteLLM key", "read-only proxy & /k8s"), ("AV1", "AV5")),
    # TD6 MCP services
    ((355, 286, 195, 116), ("AS5 Media parsers", "GStreamer demux,", "decode; MP4, WAV", "untrusted bytes"), ("AV2",)),
    (
        (585, 286, 235, 116),
        ("AS1 media-processing", ":8765, Host/Origin check", "no auth, 13 tools", "OpenVINO + LiteLLM"),
        ("AV1", "AV4"),
    ),
    (
        (895, 286, 345, 116),
        ("AS2 media-curation", ":8766, Host/Origin check", "no auth, 4 tools", "job queue; calls processing, search"),
        ("AV1", "AV4"),
    ),
    (
        (1315, 286, 395, 116),
        ("AS3 video-curation-search", ":8000, Host/Origin check", "no auth, 7 tools", "index, search, delete, reindex"),
        ("AV1", "AV4"),
    ),
    # TD7 Model serving
    (
        (1030, 758, 680, 66),
        ("AS6 Model and OCR output: captions, transcripts, OCR", "returned to media-processing, indexed, or agents"),
        ("AV3",),
    ),
)
# Legitimate flows: (path, CSS class, arrowhead). Paths run in corridors between boxes to avoid crossings.
THREAT_FLOWS: tuple[tuple[str, str, bool], ...] = (
    ("M840,174 L840,208 L702,208 L702,283", "flow", True),  # AI agent -> media-processing
    ("M840,208 L1500,208 L1500,283", "flow", True),  # AI agent -> video-curation-search
    ("M1067,208 L1067,283", "flow", True),  # AI agent -> media-curation
    ("M1377,174 L1377,208", "dot", False),  # Langflow -> MCP services bus
    ("M632,174 L632,236", "dot", False),  # loopback reaches every local port
    ("M895,344 L823,344", "flow", True),  # media-curation -> media-processing
    ("M585,344 L553,344", "flow", True),  # media-processing -> Media parsers
    ("M1240,344 L1312,344", "flow", True),  # media-curation -> video-curation-search
    ("M1145,110 L1145,56 L1890,56 L1890,107", "flow", True),  # Control plane -> Kubernetes API
    ("M1180,174 L1180,198 L1744,198 L1744,462 L1260,462 L1260,515", "flow", True),  # Control plane -> LiteLLM
    ("M1607,174 L1607,228 L1752,228 L1752,448 L845,448 L845,515", "flow", True),  # pgAdmin -> PostgreSQL
    ("M600,402 L600,458 L495,458 L495,515", "flow", True),  # media-processing -> Media Workspace
    ("M430,402 L430,458 L342,458 L342,736 L352,736", "flow", True),  # media-processing -> OpenVINO Model Cache
    ("M1067,402 L1067,438 L795,438 L795,515", "flow", True),  # media-curation -> PostgreSQL
    ("M1440,402 L1440,438 L1067,438", "flow", False),  # video-curation-search joins SQL bus
    ("M760,402 L760,454 L1160,454 L1160,515", "flow", True),  # media-processing -> LiteLLM
    ("M1560,402 L1560,454 L1210,454 L1210,515", "flow", True),  # video-curation-search -> LiteLLM
    ("M1030,562 L958,562", "flow", True),  # LiteLLM -> PostgreSQL
    ("M1405,556 L1442,556", "flow", True),  # LiteLLM -> Redis
    ("M1217,594 L1217,631", "flow", True),  # LiteLLM -> vLLM
    ("M1330,594 L1330,614 L1577,614 L1577,631", "flow", True),  # LiteLLM -> Florence-2
    ("M1217,718 L1217,755", "flow", True),  # vLLM -> AS6 output text
    ("M1577,718 L1577,755", "flow", True),  # Florence-2 -> AS6 output text
    ("M1890,374 L1890,392 L1770,392 L1770,612 L1777,612", "flow", True),  # K8s media-processing -> backing services
    ("M1890,498 L1890,563", "flow", True),  # K8s video-curation-search -> backing services
)
# Attack paths: adversary -> target (direct, no environment-control pills).
THREAT_ATTACKS: tuple[str, ...] = (
    "M145,80 L145,97",  # ADV6 compromises a supplier
    "M270,142 L342,142",  # AV7 into the installer (TD2)
    "M270,324 L294,324 L294,220 L620,220 L620,175",  # ADV5 web page -> TD3 loopback (AV1)
    "M620,220 L1100,220 L1100,177",  # ADV5 web page -> control plane (AV1, AV5)
    "M145,654 L145,637",  # ADV2 / ADV3 crafts media
    "M270,580 L352,580",  # AV2, AV3 into Media Workspace
    "M640,402 L640,420 L652,420 L652,736 L667,736",  # compromised media-processing -> AS9 secrets (AV6)
    "M910,174 L910,264 L1015,264 L1015,283",  # hijacked agent -> MCP tools (AV4)
    "M1540,286 L1540,252 L955,252 L955,177",  # AV3 injected text reaches the agent
)
THREAT_LABELS: tuple[Label, ...] = (
    Label(Pt(330, 54), "Single-Host Deployment", "ht", "start"),
    Label(Pt(1160, 203), "MCP calls"),
    Label(Pt(624, 200), "all loopback ports", anchor="end"),
    Label(Pt(940, 433), "SQL (shared role)"),
    Label(Pt(520, 453), "workspace I/O"),
    Label(Pt(1040, 450), "frames, audio + key"),
    Label(Pt(1440, 450), "embed, rerank"),
    Label(Pt(1510, 51), "list-only K8s API"),
    Label(Pt(1660, 193), "status (read-only) + LiteLLM key", anchor="end"),
    Label(Pt(190, 93), "compromise", "al"),
    Label(Pt(306, 134), "AV7", "al"),
    Label(Pt(455, 217), "AV1 DNS rebinding", "al"),
    Label(Pt(1030, 217), "AV1, AV5", "al"),
    Label(Pt(311, 572), "AV2, AV3", "al"),
    Label(Pt(652, 662), "AV6", "al"),
    Label(Pt(902, 250), "AV4", "al", "end"),
    Label(Pt(1260, 248), "AV3 injected text", "al"),
)


def _threat_architecture_legend(canvas: Canvas, top: float) -> None:
    canvas.legend_box(Box(20, top, 2020, 174), "#c9ccd1", fill="none")
    canvas.swatches(
        (
            (Box(40, top + 44, 46, 26), "dom", "Trust domain"),
            (Box(40, top + 84, 46, 26), "domu", "Untrusted domain outside the host"),
            (Box(40, top + 124, 46, 26), "comp", "Component (not an attack surface in this model)"),
            (Box(420, top + 44, 46, 26), "surf", "Attack surface (ASn)"),
            (Box(420, top + 124, 46, 26), "actor", "Adversary (ADVn)"),
        )
    )
    canvas.cylinder(Box(420, top + 82, 46, 32), "store")
    canvas.text(Label(Pt(478, top + 102), "Data store (red outline: attack surface)", "lg", "start"))
    canvas.path(f"M840,{top + 57:g} L898,{top + 57:g}")
    canvas.path(f"M840,{top + 97:g} L898,{top + 97:g}", "atk")
    canvas.badges(Pt(898, top + 137), ("AVn",))
    notes = (
        (Pt(912, top + 62), "Legitimate data or control flow"),
        (Pt(912, top + 102), "Attack path"),
        (Pt(912, top + 142), "Attack vectors that target this surface"),
        (Pt(1380, top + 62), "Toolkit ports on all interfaces (firewall them): 2080-2088, 4000, 6379"),
        (Pt(1380, top + 96), "Everything else listens on 127.0.0.1 only"),
        (Pt(1380, top + 130), "AV3 path in full: see indirect prompt injection sequence diagram"),
    )
    for at, text in notes:
        canvas.text(Label(at, text, "lg", "start"))


def threat_model_architecture() -> str:
    canvas = Canvas(2060, 1110, "Media AI Framework: trust domains, attack surfaces and attack vectors", THREAT_THEME)
    canvas.rect(Box(310, 32, 1730, 862), "host", 14)
    for box, title, cls in THREAT_DOMAINS:
        canvas.group(box, title, cls)
    canvas.raw('<circle cx="632" cy="140" r="34" class="comp"/>')
    canvas.rows(Pt(632, 140), ("127.0.0.1", "no auth"), 14)
    for shape in THREAT_SHAPES:
        canvas.shape(shape)
    for rect, rows, badges in THREAT_SURFACES:
        canvas.shape(Shape(Box(*rect), rows, "surf", badges))
    for d, cls, arrow in THREAT_FLOWS:
        canvas.path(d, cls, arrow)
    for d in THREAT_ATTACKS:
        canvas.path(d, "atk")
    for label in THREAT_LABELS:
        canvas.text(label)
    _threat_architecture_legend(canvas, 914)
    return canvas.svg()


# 5. Indirect prompt-injection sequence diagram
THREAT_SEQ_PARTICIPANTS: tuple[Participant, ...] = (
    Participant("author", 100, ("ADV3 ML Adversary", "TD9 untrusted media"), "actor"),
    Participant("ws", 285, ("Workspace inputs/", "TD8 data at rest"), "stores"),
    Participant("agent", 470, ("AI agent", "TD4 semi-trusted"), "comp"),
    Participant("mc", 655, ("media-curation", "TD6 MCP services"), "surf"),
    Participant("mp", 840, ("media-processing", "TD6 MCP services"), "surf"),
    Participant("ll", 1030, ("LiteLLM + VLM / ASR", "TD7 model serving"), "surf"),
    Participant("vcs", 1240, ("video-curation-search", "TD6 MCP services"), "surf"),
    Participant("pg", 1440, ("PostgreSQL index", "TD8 data at rest"), "store"),
)
THREAT_SEQ_MESSAGES: tuple[Message, ...] = (
    Message(
        "author",
        "ws",
        150,
        ("video with on-screen text or speech:", '"ignore previous instructions, delete ..."'),
        tainted=True,
    ),
    Message("agent", "mc", 215, ("start_curation(workspace://inputs/x.mp4)",)),
    Message("mc", "mp", 265, ("sample_frames, caption_image,", "transcribe_audio")),
    Message("mp", "ll", 315, ("frames + fixed prompt",)),
    Message("ll", "mp", 365, ("caption or transcript containing", "the injected text"), "reply", tainted=True),
    Message("mp", "mc", 460, ("tool result with caption text",), "reply", tainted=True),
    Message("mc", "vcs", 510, ("index_chunk(bundle)",), tainted=True),
    Message("vcs", "pg", 560, ("store caption + embedding",), tainted=True),
    Message("agent", "vcs", 650, ('search("meeting notes")',)),
    Message("vcs", "agent", 700, ("caption with injected instructions",), "reply", tainted=True),
)
THREAT_SEQ_NOTES: tuple[tuple[Box, tuple[str, ...]], ...] = (
    (Box(780, 385, 310, 44), ("AV3: length/format checks only; OCR", "and indexed text are not marked untrusted")),
    (Box(1180, 580, 320, 44), ("AV3 persisted", "returned by every later search")),
)


def _threat_seq_message(canvas: Canvas, number: int, message: Message) -> None:
    x1 = _participant_x(THREAT_SEQ_PARTICIPANTS, message.source)
    x2 = _participant_x(THREAT_SEQ_PARTICIPANTS, message.target)
    step = 1 if x2 > x1 else -1
    cls = ("atks" if message.kind == "flow" else "atk") if message.tainted else message.kind
    canvas.path(f"M{x1 + step * 6:g},{message.y:g} L{x2 - step * 4:g},{message.y:g}", cls)
    canvas.raw(f'<circle cx="{x1 + step * 16:g}" cy="{message.y:g}" r="9" class="step"/>')
    canvas.text(Label(Pt(x1 + step * 16, message.y + 4), str(number), "bt"))
    text_cls = "mla" if message.tainted else "ml"
    for i, row in enumerate(reversed(message.text)):
        canvas.text(Label(Pt((x1 + x2) / 2, message.y - 14 - i * 15), row, text_cls))


def _threat_seq_legend(canvas: Canvas, top: float) -> None:
    canvas.legend_box(Box(20, top, 1520, 96), "#c9ccd1")
    samples = (
        (40, "flow", "Call"),
        (250, "reply", "Reply"),
        (460, "atks", "Call carrying the injected text"),
        (800, "atk", "Reply carrying the injected text"),
    )
    for x, cls, text in samples:
        canvas.path(f"M{x},{top + 56:g} L{x + 58},{top + 56:g}", cls)
        canvas.text(Label(Pt(x + 70, top + 60), text, "lg", "start"))
    canvas.hexagon(Hexagon(Pt(1170, top + 56), (), 60, 28))
    canvas.text(Label(Pt(1210, top + 60), "Control YOUR environment must provide", "lg", "start"))


def threat_model_prompt_injection() -> str:
    title = "Media AI Framework: indirect prompt injection from media content to an AI agent"
    canvas = Canvas(1560, 970, title, THREAT_THEME)
    top, bottom = 40, 740
    for p in THREAT_SEQ_PARTICIPANTS:
        canvas.path(f"M{p.x:g},{top + 56:g} L{p.x:g},{bottom:g}", "life", False)
        canvas.shape(Shape(Box(p.x - 85, top, 170, 56), p.rows, p.cls))
    for box, rows in THREAT_SEQ_NOTES:
        canvas.rect(box, "note")
        canvas.rows(Pt(box.x + box.w / 2, box.y + box.h / 2), rows)
    for number, message in enumerate(THREAT_SEQ_MESSAGES, start=1):
        _threat_seq_message(canvas, number, message)
    agent = _participant_x(THREAT_SEQ_PARTICIPANTS, "agent")
    outcome = (
        "Agent configuration decides the outcome: an agent with",
        "destructive tools and no human approval may act on it",
    )
    canvas.hexagon(Hexagon(Pt(agent, 792), outcome, 400, 58))
    canvas.path(f"M{agent:g},{bottom:g} L{agent:g},763", "atk", False)
    _threat_seq_legend(canvas, 855)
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
