"""12 diverse Vietnamese document HTML/CSS themes + Playwright & Pillow renderers."""

from __future__ import annotations

import io
import os
import random
from dataclasses import dataclass
from typing import Any

from jinja2 import Template
from PIL import Image, ImageDraw, ImageFont

from .domains import DocumentSpec

_VN_FONTS_SANS = [
    "'Segoe UI', 'Noto Sans', 'Liberation Sans', 'DejaVu Sans', Arial, Tahoma, sans-serif",
    "Arial, 'Liberation Sans', 'Noto Sans', 'DejaVu Sans', Helvetica, sans-serif",
    "Tahoma, 'Noto Sans', 'DejaVu Sans', Geneva, sans-serif",
    "Calibri, 'Segoe UI', 'Liberation Sans', 'Noto Sans', sans-serif",
    "Verdana, 'DejaVu Sans', 'Noto Sans', Arial, sans-serif",
]
_VN_FONTS_SERIF = [
    "'Times New Roman', 'Liberation Serif', 'Noto Serif', 'DejaVu Serif', Times, serif",
    "Georgia, 'Noto Serif', 'Liberation Serif', 'DejaVu Serif', serif",
]
_VN_FONTS_MONO = [
    "Consolas, 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace",
    "'Courier New', 'Liberation Mono', 'DejaVu Sans Mono', Courier, monospace",
]

ALL_THEMES: list[str] = [
    "classic_admin_a4",
    "modern_invoice",
    "thermal_pos",
    "compact_slip",
    "boxed_form",
    "two_column_contract",
    "vn_quoc_hieu_admin",
    "horizontal_compact_card",
    "borderless_pos_receipt",
    "dotted_handfill_form",
    "corporate_sidebar_invoice",
    "dense_grid_ledger",
]

_THEME_WIDTHS: dict[str, tuple[int, int]] = {
    "thermal_pos": (430, 560),
    "borderless_pos_receipt": (480, 620),
    "compact_slip": (680, 860),
    "horizontal_compact_card": (720, 920),
    "modern_invoice": (820, 1020),
    "classic_admin_a4": (840, 1060),
    "vn_quoc_hieu_admin": (840, 1060),
    "boxed_form": (800, 980),
    "dotted_handfill_form": (800, 980),
    "two_column_contract": (860, 1080),
    "corporate_sidebar_invoice": (840, 1040),
    "dense_grid_ledger": (860, 1080),
}

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #ffffff;
    font-family: {{ font_family }};
    color: {{ text_color }};
    padding: 0;
    margin: 0;
  }
  .doc-card {
    position: relative;
    width: {{ width_px }}px;
    background: {{ bg_color }};
    padding: {{ pad_v }}px {{ pad_h }}px;
    font-size: {{ font_size }}px;
    line-height: {{ line_height }};
    overflow: hidden;
    {% if outer_border %}border: {{ outer_border }};{% endif %}
    {% if left_accent %}border-left: 8px solid {{ accent_color }};{% endif %}
  }
  .watermark {
    position: absolute;
    top: 44%;
    left: 50%;
    transform: translate(-50%, -50%) rotate(-24deg);
    font-size: {{ (font_size * 3.1)|int }}px;
    font-weight: 800;
    color: rgba(180, 35, 35, 0.11);
    letter-spacing: 6px;
    white-space: nowrap;
    pointer-events: none;
    user-select: none;
  }
  .quoc-hieu {
    text-align: center;
    font-size: {{ font_size - 1 }}px;
    margin-bottom: 8px;
  }
  .quoc-hieu .qh-top { font-weight: 700; text-transform: uppercase; }
  .quoc-hieu .qh-sub { font-weight: 700; text-decoration: underline; }
  .header-block {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 10px;
    {% if theme in ['modern_invoice', 'corporate_sidebar_invoice'] %}
    border-bottom: 2px solid {{ accent_color }};
    padding-bottom: 8px;
    {% elif theme in ['thermal_pos', 'borderless_pos_receipt'] %}
    border-bottom: 1px dashed #444;
    padding-bottom: 8px;
    flex-direction: column;
    align-items: center;
    text-align: center;
    {% else %}
    border-bottom: 1px solid #aaa;
    padding-bottom: 7px;
    {% endif %}
  }
  .header-info {
    font-size: {{ font_size - 1 }}px;
    font-weight: 600;
    color: #222;
    white-space: pre-line;
  }
  .header-labeled-col {
    text-align: right;
    font-size: {{ font_size - 1 }}px;
    flex-shrink: 0;
  }
  .doc-title {
    font-size: {{ font_size + 5 }}px;
    font-weight: 800;
    text-align: {{ title_align }};
    color: {{ accent_color if theme in ['modern_invoice', 'corporate_sidebar_invoice'] else text_color }};
    margin: 6px 0 10px 0;
    letter-spacing: 0.4px;
  }
  .fields-grid {
    {% if field_layout == 'two_col_inline' %}
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 20px;
    row-gap: {{ field_gap + 1 }}px;
    {% elif field_layout == 'three_col_inline' %}
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    column-gap: 14px;
    row-gap: {{ field_gap + 1 }}px;
    {% else %}
    display: flex;
    flex-direction: column;
    gap: {{ field_gap }}px;
    {% endif %}
    margin-bottom: 10px;
    {% if theme == 'boxed_form' %}
    border: 1px solid #444;
    padding: 8px 10px;
    {% elif theme == 'dense_grid_ledger' %}
    border: 1px solid #333;
    padding: 6px 8px;
    background: #fafafa;
    {% endif %}
  }
  .field-row {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    align-items: baseline;
    {% if theme == 'dotted_handfill_form' %}
    border-bottom: 1px dotted #999;
    padding-bottom: 2px;
    {% endif %}
  }
  .field-row-stacked {
    display: flex;
    flex-direction: column;
    gap: 1px;
    border-bottom: 1px solid #e5e7eb;
    padding-bottom: 3px;
  }
  .field-label { font-weight: 700; }
  .field-label-small {
    font-size: {{ [font_size - 3, 9]|max }}px;
    color: #555;
    text-transform: uppercase;
    letter-spacing: 0.3px;
    font-weight: 600;
  }
  .field-val-bold { font-weight: 700; }
  table.kv-grid-table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 10px;
    font-size: {{ font_size - 1 }}px;
  }
  table.kv-grid-table td {
    border: 1px solid #888;
    padding: 4px 7px;
    vertical-align: top;
  }
  table.kv-grid-table td.kv-k {
    font-weight: 700;
    background: #f8fafc;
    width: 24%;
  }
  .visual-qr {
    width: 34px;
    height: 34px;
    border: 2px solid #222;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    padding: 2px;
    flex-shrink: 0;
  }
  .visual-qr span { background: #222; display: block; }
  .visual-qr span.off { background: transparent; }
  .visual-barcode {
    display: flex;
    align-items: stretch;
    height: 18px;
    gap: 2px;
    opacity: 0.78;
  }
  .visual-barcode span { background: #222; display: inline-block; }
  .nested-container {
    display: {% if theme in ['two_column_contract', 'vn_quoc_hieu_admin', 'horizontal_compact_card'] %}grid{% else %}flex{% endif %};
    {% if theme in ['two_column_contract', 'vn_quoc_hieu_admin', 'horizontal_compact_card'] %}
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    {% else %}
    flex-direction: column;
    gap: 8px;
    {% endif %}
    margin: 8px 0;
  }
  .nested-box {
    border: 1px solid #999;
    padding: 7px 10px;
    border-radius: 2px;
  }
  .nested-title {
    font-weight: 800;
    margin-bottom: 4px;
    border-bottom: 1px solid #ddd;
    padding-bottom: 2px;
    color: {{ accent_color if theme in ['modern_invoice', 'corporate_sidebar_invoice'] else text_color }};
  }
  .table-title {
    font-weight: 800;
    margin: 8px 0 5px 0;
  }
  table.doc-table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 8px;
    font-size: {{ font_size - 1 }}px;
  }
  table.doc-table th, table.doc-table td {
    {% if table_style == 'borderless_modern' %}
    border: none;
    border-bottom: 1px solid #d1d5db;
    padding: 4px 6px;
    {% elif table_style == 'compact_dense' %}
    border: 1px solid #666;
    padding: 2px 5px;
    {% elif theme in ['thermal_pos', 'borderless_pos_receipt'] %}
    border-bottom: 1px dashed #777;
    padding: 4px 5px;
    {% else %}
    border: 1px solid #555;
    padding: 5px 7px;
    {% endif %}
    text-align: left;
  }
  table.doc-table th {
    background: {{ th_bg }};
    color: {{ th_fg }};
    font-weight: 700;
  }
  {% if theme in ['corporate_sidebar_invoice', 'modern_invoice'] %}
  table.doc-table tbody tr:nth-child(even) { background: #f8fafc; }
  {% endif %}
  .total-line {
    font-size: {{ font_size + 1 }}px;
    font-weight: 800;
    text-align: right;
    margin: 6px 0 8px 0;
    {% if theme in ['thermal_pos', 'borderless_pos_receipt'] %}
    border-top: 1px dashed #333;
    padding-top: 6px;
    {% endif %}
  }
  .footer-note {
    font-size: {{ font_size - 1 }}px;
    margin-top: 6px;
    font-style: italic;
    color: #333;
    border-top: 1px dotted #bbb;
    padding-top: 4px;
  }
  .bottom-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 8px;
    font-size: {{ font_size - 2 }}px;
    color: #666;
  }
</style>
</head>
<body>
<div class="doc-card" id="doc-card">
  {% if doc.ignored_watermark %}
  <div class="watermark">{{ doc.ignored_watermark }}</div>
  {% endif %}

  {% if doc.header_info or doc.header_labeled_fields %}
  <div class="header-block">
    <div class="header-info">{{ doc.header_info or '' }}</div>
    {% if show_qr %}
    <div class="visual-qr" aria-hidden="true"><span></span><span class="off"></span><span></span><span></span><span></span><span></span><span class="off"></span><span></span><span class="off"></span><span></span><span></span><span class="off"></span><span></span><span class="off"></span><span></span><span></span></div>
    {% endif %}
    {% if doc.header_labeled_fields %}
    <div class="header-labeled-col">
      {% for hf in doc.header_labeled_fields %}
      <div><span class="field-label">{{ hf.label_vn }}:</span> {{ hf.value if hf.value is not none else hf.placeholder }}</div>
      {% endfor %}
    </div>
    {% endif %}
  </div>
  {% endif %}

  <div class="doc-title">{{ doc.document_title }}</div>

  {% if doc.flat_fields %}
  {% if field_presentation == 'kv_table_grid' %}
  <table class="kv-grid-table">
    <tbody>
      {% for row_pair in kv_rows %}
      <tr>
        {% for fld in row_pair %}
        <td class="kv-k">{{ fld.label_vn }}</td>
        <td>{{ fld.value if fld.value is not none else fld.placeholder }}</td>
        {% endfor %}
        {% if row_pair|length == 1 %}<td class="kv-k"></td><td></td>{% endif %}
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% elif field_presentation == 'stacked_above' %}
  <div class="fields-grid">
    {% for fld in doc.flat_fields %}
    <div class="field-row-stacked">
      <span class="field-label-small">{{ fld.label_vn }}</span>
      <span class="field-val-bold">{{ fld.value if fld.value is not none else fld.placeholder }}</span>
    </div>
    {% endfor %}
  </div>
  {% else %}
  <div class="fields-grid">
    {% for fld in doc.flat_fields %}
    <div class="field-row">
      <span class="field-label">{{ fld.label_vn }}:</span>
      <span>{{ fld.value if fld.value is not none else fld.placeholder }}</span>
    </div>
    {% endfor %}
  </div>
  {% endif %}
  {% endif %}

  {% if doc.nested_sections %}
  <div class="nested-container">
    {% for sec in doc.nested_sections %}
    <div class="nested-box">
      <div class="nested-title">{{ sec.section_label_vn }}</div>
      {% for fld in sec.fields %}
      <div class="field-row">
        <span class="field-label">{{ fld.label_vn }}:</span>
        <span>{{ fld.value if fld.value is not none else fld.placeholder }}</span>
      </div>
      {% endfor %}
    </div>
    {% endfor %}
  </div>
  {% endif %}

  {% if doc.table %}
  <div class="table-title">{{ doc.table.title_vn }}</div>
  <table class="doc-table">
    <thead>
      <tr>
        {% for col_vn, _ in doc.table.columns %}
        <th>{{ col_vn }}</th>
        {% endfor %}
      </tr>
    </thead>
    <tbody>
      {% for row in doc.table.rows %}
      <tr>
        {% for cell in row %}
        <td>{{ cell }}</td>
        {% endfor %}
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% if doc.table.total_label_vn and doc.table.total_value_str is not none %}
  <div class="total-line">{{ doc.table.total_label_vn }}: {{ doc.table.total_value_str }}</div>
  {% endif %}
  {% endif %}

  {% if doc.footer_note %}
  <div class="footer-note">{{ doc.footer_note }}</div>
  {% endif %}

  {% if doc.ignored_slogan or doc.ignored_page_num or show_barcode %}
  <div class="bottom-meta">
    <span>{{ doc.ignored_slogan or '' }}</span>
    {% if show_barcode %}
    <div class="visual-barcode" aria-hidden="true"><span style="width:2px"></span><span style="width:1px"></span><span style="width:3px"></span><span style="width:1px"></span><span style="width:2px"></span><span style="width:4px"></span><span style="width:1px"></span><span style="width:2px"></span><span style="width:3px"></span><span style="width:1px"></span><span style="width:2px"></span></div>
    {% endif %}
    <span>{{ doc.ignored_page_num or '' }}</span>
  </div>
  {% endif %}
</div>
</body>
</html>
"""
)


def render_document_html(
    doc: DocumentSpec,
    rng: random.Random,
    theme: str | None = None,
    diverse_layout: bool = False,
) -> tuple[str, str]:
    """Render DocumentSpec into styled HTML + chosen theme name across 12 layout themes."""
    if theme:
        chosen_theme = theme
    else:
        pool = list(doc.preferred_themes or [])
        # 30% chance to sample from all 12 themes so layouts never overfit to domain
        if not pool or rng.random() < 0.30:
            chosen_theme = rng.choice(ALL_THEMES)
        else:
            chosen_theme = rng.choice(pool)

    w_min, w_max = _THEME_WIDTHS.get(chosen_theme, (760, 960))
    width_px = rng.randint(w_min, w_max)

    # Randomize field layout mode (crucial: BTC uses 2-col inline rows in golden_01!)
    if chosen_theme in ("thermal_pos", "borderless_pos_receipt"):
        field_layout = rng.choice(["vertical_stack", "vertical_stack", "two_col_inline"])
    elif chosen_theme in ("horizontal_compact_card", "dense_grid_ledger"):
        field_layout = rng.choice(["two_col_inline", "three_col_inline"])
    else:
        field_layout = rng.choice(["vertical_stack", "two_col_inline", "two_col_inline", "three_col_inline"])

    left_accent = chosen_theme == "corporate_sidebar_invoice"
    if chosen_theme == "thermal_pos":
        font_family = rng.choice(_VN_FONTS_MONO)
        bg_color = rng.choice(["#fcfcfc", "#f9f8f3"])
        accent_color = "#111111"
        th_bg, th_fg = "transparent", "#111111"
        outer_border = "1px dashed #666"
        title_align = "center"
    elif chosen_theme == "borderless_pos_receipt":
        font_family = rng.choice(_VN_FONTS_SANS + _VN_FONTS_MONO)
        bg_color = "#fbfbfb"
        accent_color = "#111111"
        th_bg, th_fg = "#eef1f4", "#111111"
        outer_border = "1px dashed #888"
        title_align = "center"
    elif chosen_theme == "horizontal_compact_card":
        font_family = rng.choice(_VN_FONTS_SANS)
        bg_color = rng.choice(["#fffef5", "#f8fafc", "#ffffff"])
        accent_color = "#1e293b"
        th_bg, th_fg = "#f1f5f9", "#111827"
        outer_border = "1px solid #64748b"
        title_align = "center"
    elif chosen_theme in ("modern_invoice", "corporate_sidebar_invoice"):
        font_family = rng.choice(_VN_FONTS_SANS)
        bg_color = "#ffffff"
        accent_color = rng.choice(["#0f4c81", "#1b4965", "#2d6a4f", "#7f1d1d"])
        th_bg, th_fg = accent_color, "#ffffff"
        outer_border = "1px solid #d1d5db"
        title_align = rng.choice(["left", "center"])
    elif chosen_theme in ("classic_admin_a4", "vn_quoc_hieu_admin", "dotted_handfill_form"):
        font_family = rng.choice(_VN_FONTS_SERIF + _VN_FONTS_SANS)
        bg_color = "#ffffff"
        accent_color = "#111827"
        th_bg, th_fg = "#f3f4f6", "#111827"
        outer_border = "1px solid #9ca3af" if rng.random() < 0.6 else ""
        title_align = "center"
    elif chosen_theme in ("boxed_form", "dense_grid_ledger"):
        font_family = rng.choice(_VN_FONTS_SANS)
        bg_color = "#ffffff"
        accent_color = "#1f2937"
        th_bg, th_fg = "#e5e7eb", "#111827"
        outer_border = "2px solid #222"
        title_align = "center"
    else:
        font_family = rng.choice(_VN_FONTS_SANS + _VN_FONTS_SERIF)
        bg_color = "#ffffff"
        accent_color = "#1e3a8a"
        th_bg, th_fg = "#f1f5f9", "#0f172a"
        outer_border = "1px solid #cbd5e1"
        title_align = "center"

    if diverse_layout:
        field_presentation = rng.choice(["inline", "stacked_above", "kv_table_grid"])
        if field_presentation == "stacked_above" and field_layout == "vertical_stack":
            field_layout = rng.choice(["two_col_inline", "three_col_inline"])
        table_style = rng.choice(["standard", "borderless_modern", "compact_dense"])
        font_sz = rng.randint(11, 16)
        show_qr = rng.random() < 0.30
        show_barcode = rng.random() < 0.25
        kv_rows = [doc.flat_fields[i : i + 2] for i in range(0, len(doc.flat_fields), 2)]
    else:
        field_presentation = "inline"
        table_style = "standard"
        font_sz = rng.randint(13, 16)
        show_qr = False
        show_barcode = False
        kv_rows = []

    html = _HTML_TEMPLATE.render(
        doc=doc,
        theme=chosen_theme,
        width_px=width_px,
        font_family=font_family,
        text_color="#111111",
        bg_color=bg_color,
        accent_color=accent_color,
        th_bg=th_bg,
        th_fg=th_fg,
        outer_border=outer_border,
        left_accent=left_accent,
        field_layout=field_layout,
        field_presentation=field_presentation,
        table_style=table_style,
        kv_rows=kv_rows,
        show_qr=show_qr,
        show_barcode=show_barcode,
        title_align=title_align,
        pad_v=rng.randint(14, 26),
        pad_h=rng.randint(18, 30),
        font_size=font_sz,
        line_height=rng.choice(["1.28", "1.36", "1.46"]) if diverse_layout else rng.choice(["1.32", "1.42", "1.5"]),
        field_gap=rng.randint(3, 6),
    )
    return html, chosen_theme


def _find_vietnamese_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\timesbd.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\times.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _pillow_fallback_render(doc: DocumentSpec, width: int = 860) -> Image.Image:
    """Clean Vietnamese-capable Pillow fallback renderer when Playwright browser is absent."""
    font_reg = _find_vietnamese_font(18, bold=False)
    font_bold = _find_vietnamese_font(18, bold=True)
    font_title = _find_vietnamese_font(24, bold=True)

    lines: list[tuple[str, Any, tuple[int, int, int]]] = []
    if doc.header_info:
        for part in doc.header_info.splitlines():
            lines.append((part, font_bold, (30, 30, 30)))
    for hf in doc.header_labeled_fields:
        val = hf.value if hf.value is not None else hf.placeholder
        lines.append((f"{hf.label_vn}: {val}", font_reg, (20, 20, 20)))
    lines.append((doc.document_title, font_title, (15, 45, 95)))
    for fld in doc.flat_fields:
        val = fld.value if fld.value is not None else fld.placeholder
        lines.append((f"{fld.label_vn}: {val}", font_reg, (20, 20, 20)))
    for sec in doc.nested_sections:
        lines.append((f"[{sec.section_label_vn}]", font_bold, (15, 45, 95)))
        for fld in sec.fields:
            val = fld.value if fld.value is not None else fld.placeholder
            lines.append((f"  {fld.label_vn}: {val}", font_reg, (20, 20, 20)))
    if doc.table:
        lines.append((doc.table.title_vn, font_bold, (20, 20, 20)))
        lines.append((" | ".join(c_vn for c_vn, _ in doc.table.columns), font_bold, (20, 20, 20)))
        for row in doc.table.rows:
            lines.append((" | ".join(row), font_reg, (30, 30, 30)))
        if doc.table.total_label_vn and doc.table.total_value_str is not None:
            lines.append((f"{doc.table.total_label_vn}: {doc.table.total_value_str}", font_bold, (15, 15, 15)))
    if doc.footer_note:
        lines.append((doc.footer_note, font_reg, (60, 60, 60)))
    if doc.ignored_slogan or doc.ignored_page_num:
        meta = "   ".join(x for x in [doc.ignored_slogan, doc.ignored_page_num] if x)
        lines.append((meta, font_reg, (110, 110, 110)))

    height = max(180, 48 + len(lines) * 30)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 22
    for text, fnt, col in lines:
        draw.text((24, y), text, font=fnt, fill=col)
        y += 34 if fnt is font_title else 28
    return img


@dataclass
class HtmlRenderer:
    """Reusable Playwright browser renderer with automatic Edge/Chrome/Pillow fallback."""

    use_playwright: bool = True

    def __post_init__(self) -> None:
        self._pw = None
        self._browser = None
        self._page = None
        self.backend_used = "pillow_fallback"
        if self.use_playwright:
            self._init_playwright()

    def _init_playwright(self) -> None:
        try:
            from playwright.sync_api import sync_playwright

            self._pw = sync_playwright().start()
            for launch_kwargs, name in [
                ({}, "playwright_chromium"),
                ({"channel": "msedge"}, "playwright_msedge"),
                ({"channel": "chrome"}, "playwright_chrome"),
            ]:
                try:
                    self._browser = self._pw.chromium.launch(headless=True, **launch_kwargs)
                    self._page = self._browser.new_page(
                        viewport={"width": 1400, "height": 1800},
                        device_scale_factor=1.5,
                    )
                    self.backend_used = name
                    return
                except Exception:
                    continue
        except Exception:
            pass
        self.close()

    def render(
        self,
        doc: DocumentSpec,
        rng: random.Random,
        theme: str | None = None,
        diverse_layout: bool = False,
    ) -> tuple[Image.Image, str]:
        html, chosen_theme = render_document_html(doc, rng=rng, theme=theme, diverse_layout=diverse_layout)
        if self._page is not None:
            try:
                self._page.set_content(html, wait_until="load")
                loc = self._page.locator("#doc-card")
                png_bytes = loc.screenshot(type="png")
                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                return img, chosen_theme
            except Exception:
                pass
        return _pillow_fallback_render(doc), chosen_theme

    def close(self) -> None:
        try:
            if self._browser is not None:
                self._browser.close()
        except Exception:
            pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:
            pass
        self._browser = None
        self._page = None
        self._pw = None

    def __enter__(self) -> "HtmlRenderer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
