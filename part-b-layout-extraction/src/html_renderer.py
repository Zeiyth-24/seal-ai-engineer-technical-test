"""Render hasil ekstraksi slide (inpainted background + text overlays) menjadi HTML interaktif."""

import base64
from pathlib import Path

import cv2
import numpy as np
from jinja2 import Template

from src.models import TextBlock

SLIDE_HTML_TEMPLATE = Template("""\
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{{ slide_title }} — Layout-Aware Editable Slide</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400;0,500;0,600;0,700;1,400;1,700&family=Plus+Jakarta+Sans:wght@400;600;700&family=Roboto:wght@400;500;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --canvas-w: {{ width }}px;
      --canvas-h: {{ height }}px;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background: #0f172a;
      color: #e2e8f0;
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 16px 20px 40px;
      gap: 14px;
    }

    .topbar {
      width: 100%;
      max-width: 1240px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      padding: 10px 16px;
    }

    .topbar-title {
      font-size: 14px;
      font-weight: 600;
      color: #f8fafc;
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .badge {
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      background: #0ea5e922;
      color: #38bdf8;
      border: 1px solid #0ea5e955;
    }

    .topbar-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .btn {
      appearance: none;
      border: 1px solid #475569;
      background: #0f172a;
      color: #e2e8f0;
      font-family: inherit;
      font-size: 12px;
      font-weight: 500;
      padding: 6px 12px;
      border-radius: 8px;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }

    .btn:hover {
      background: #334155;
    }

    .btn.active {
      background: #0284c7;
      border-color: #38bdf8;
      color: #ffffff;
    }

    .stage-shell {
      width: 100%;
      max-width: 1240px;
      position: relative;
      display: flex;
      justify-content: center;
    }

    .stage-viewport {
      position: relative;
      overflow: visible;
      border-radius: 10px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
      background: #ffffff;
    }

    .slide-canvas {
      position: relative;
      width: var(--canvas-w);
      height: var(--canvas-h);
      transform-origin: top left;
      overflow: hidden;
      border-radius: 10px;
      user-select: none;
    }

    .bg-layer {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: fill;
      pointer-events: none;
      display: block;
    }

    .original-overlay {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: fill;
      pointer-events: none;
      opacity: 0;
      transition: opacity 0.2s ease;
      z-index: 30;
    }

    .slide-canvas.show-original .original-overlay {
      opacity: 1;
    }

    .text-layer {
      position: absolute;
      inset: 0;
      z-index: 10;
    }

    .text-block {
      position: absolute;
      margin: 0;
      padding: 2px 4px;
      font-family: 'Inter', 'Plus Jakarta Sans', 'Roboto', sans-serif;
      white-space: pre-wrap;
      word-break: break-word;
      outline: none;
      border: 2px solid transparent;
      border-radius: 4px;
      cursor: text;
      user-select: text;
      transition: border-color 0.12s ease, background-color 0.12s ease;
    }

    .text-block:hover {
      border-color: rgba(14, 165, 233, 0.55);
      background-color: rgba(14, 165, 233, 0.06);
    }

    .text-block.selected,
    .text-block:focus {
      border: 2px dashed #0284c7;
      background-color: rgba(14, 165, 233, 0.08);
      z-index: 20;
    }

    .slide-canvas.debug-boxes .text-block {
      border: 2px solid rgba(239, 68, 68, 0.85);
      background-color: rgba(239, 68, 68, 0.08);
    }

    /* Floating text formatting toolbar */
    .floating-toolbar {
      position: fixed;
      z-index: 100;
      display: none;
      align-items: center;
      gap: 6px;
      background: #ffffff;
      color: #0f172a;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 6px 10px;
      box-shadow: 0 12px 32px rgba(15, 23, 42, 0.28);
    }

    .floating-toolbar.visible {
      display: flex;
    }

    .tb-select {
      font-family: inherit;
      font-size: 13px;
      padding: 4px 8px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      background: #f8fafc;
      color: #0f172a;
    }

    .tb-divider {
      width: 1px;
      height: 22px;
      background: #e2e8f0;
      margin: 0 2px;
    }

    .tb-btn {
      appearance: none;
      border: 1px solid transparent;
      background: transparent;
      color: #0f172a;
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      min-width: 28px;
      height: 28px;
      padding: 0 6px;
      border-radius: 6px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    .tb-btn:hover {
      background: #f1f5f9;
    }

    .tb-btn.active {
      background: #10b981;
      color: #ffffff;
    }

    .tb-size {
      min-width: 34px;
      text-align: center;
      font-size: 13px;
      font-weight: 600;
      color: #0f172a;
    }

    .tb-color {
      width: 26px;
      height: 26px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 1px;
      cursor: pointer;
      background: transparent;
    }

    .hint {
      font-size: 12px;
      color: #94a3b8;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-title">
      <span>{{ slide_title }}</span>
      <span class="badge">{{ blocks | length }} Text Blocks</span>
    </div>
    <div class="topbar-actions">
      <button type="button" class="btn" id="btnCompare">Bandingkan Asli</button>
      <button type="button" class="btn" id="btnBoxes">Tampilkan BBox</button>
      <button type="button" class="btn" id="btnReset">Reset Teks</button>
      <button type="button" class="btn" id="btnDownload">Unduh HTML</button>
    </div>
  </header>

  <main class="stage-shell" id="stageShell">
    <div class="stage-viewport" id="stageViewport">
      <div class="slide-canvas" id="slideCanvas">
        <!-- Background Layer: Clean Inpainted Image -->
        <img class="bg-layer" src="data:image/jpeg;base64,{{ bg_base64 }}" alt="Clean Slide Background" />
        <!-- Original Slide Reference for Comparison -->
        <img class="original-overlay" src="data:image/jpeg;base64,{{ original_base64 }}" alt="Original Slide" />

        <!-- Text Layer: Editable Overlays -->
        <div class="text-layer" id="textLayer">
          {% for block in blocks %}
          <span
            id="{{ block.block_id }}"
            class="text-block"
            contenteditable="true"
            spellcheck="false"
            data-original-text="{{ block.text | e }}"
            style="
              left: {{ block.bbox.x | round(1) }}px;
              top: {{ block.bbox.y | round(1) }}px;
              width: {{ (block.bbox.width + 16) | round(1) }}px;
              min-height: {{ block.bbox.height | round(1) }}px;
              color: {{ block.text_color_hex }};
              font-size: {{ block.font_size_px }}px;
              font-weight: {{ block.font_weight }};
              line-height: {{ block.line_height }};
              text-align: {{ block.text_align }};
            "
          >{{ block.text | e }}</span>
          {% endfor %}
        </div>
      </div>
    </div>
  </main>

  <p class="hint">Klik teks mana saja pada slide untuk mengedit isi, font, ukuran, warna, dan perataan tanpa merusak background.</p>

  <!-- Floating Formatting Toolbar -->
  <div class="floating-toolbar" id="floatingToolbar" role="toolbar" aria-label="Text formatting">
    <select class="tb-select" id="tbFont" title="Font Family">
      <option value="'Inter', sans-serif">Inter</option>
      <option value="'Plus Jakarta Sans', sans-serif">Plus Jakarta Sans</option>
      <option value="'Roboto', sans-serif">Roboto</option>
      <option value="Georgia, serif">Georgia</option>
      <option value="ui-monospace, monospace">Monospace</option>
    </select>
    <div class="tb-divider"></div>
    <button type="button" class="tb-btn" id="tbSizeDec" title="Perkecil Font">−</button>
    <span class="tb-size" id="tbSizeVal">32</span>
    <button type="button" class="tb-btn" id="tbSizeInc" title="Perbesar Font">+</button>
    <div class="tb-divider"></div>
    <button type="button" class="tb-btn" id="tbBold" title="Bold">B</button>
    <button type="button" class="tb-btn" id="tbItalic" title="Italic" style="font-style:italic">I</button>
    <button type="button" class="tb-btn" id="tbUnderline" title="Underline" style="text-decoration:underline">U</button>
    <input type="color" class="tb-color" id="tbColor" title="Warna Teks" />
    <div class="tb-divider"></div>
    <button type="button" class="tb-btn" data-align="left" title="Rata Kiri">⫷</button>
    <button type="button" class="tb-btn" data-align="center" title="Rata Tengah">☰</button>
    <button type="button" class="tb-btn" data-align="right" title="Rata Kanan">⫸</button>
  </div>

  <script>
    (function () {
      const CANVAS_W = {{ width }};
      const CANVAS_H = {{ height }};
      const stageShell = document.getElementById('stageShell');
      const stageViewport = document.getElementById('stageViewport');
      const slideCanvas = document.getElementById('slideCanvas');
      const toolbar = document.getElementById('floatingToolbar');
      const textBlocks = Array.from(document.querySelectorAll('.text-block'));

      let activeBlock = null;

      function fitCanvas() {
        const availableWidth = stageShell.clientWidth;
        const scale = Math.min(1, availableWidth / CANVAS_W);
        slideCanvas.style.transform = `scale(${scale})`;
        stageViewport.style.width = `${CANVAS_W * scale}px`;
        stageViewport.style.height = `${CANVAS_H * scale}px`;
      }

      window.addEventListener('resize', fitCanvas);
      fitCanvas();

      function rgbToHex(rgbString) {
        const match = rgbString.match(/\\d+/g);
        if (!match || match.length < 3) return '#000000';
        return '#' + match.slice(0, 3).map((v) => Number(v).toString(16).padStart(2, '0')).join('');
      }

      function syncToolbar(el) {
        const style = window.getComputedStyle(el);
        const size = Math.round(parseFloat(style.fontSize) || 24);
        document.getElementById('tbSizeVal').textContent = String(size);
        document.getElementById('tbColor').value = rgbToHex(style.color);

        const isBold = Number(style.fontWeight) >= 600 || style.fontWeight === 'bold';
        document.getElementById('tbBold').classList.toggle('active', isBold);
        document.getElementById('tbItalic').classList.toggle('active', style.fontStyle === 'italic');
        document.getElementById('tbUnderline').classList.toggle('active', style.textDecorationLine.includes('underline'));

        toolbar.querySelectorAll('[data-align]').forEach((btn) => {
          btn.classList.toggle('active', style.textAlign === btn.dataset.align);
        });
      }

      function positionToolbar(el) {
        const rect = el.getBoundingClientRect();
        toolbar.classList.add('visible');
        const tbRect = toolbar.getBoundingClientRect();
        const top = Math.max(12, rect.top - tbRect.height - 10);
        const left = Math.max(12, Math.min(window.innerWidth - tbRect.width - 12, rect.left + rect.width / 2 - tbRect.width / 2));
        toolbar.style.top = `${top}px`;
        toolbar.style.left = `${left}px`;
      }

      function selectBlock(el) {
        textBlocks.forEach((b) => b.classList.remove('selected'));
        activeBlock = el;
        el.classList.add('selected');
        syncToolbar(el);
        positionToolbar(el);
      }

      textBlocks.forEach((block) => {
        block.addEventListener('focus', () => selectBlock(block));
        block.addEventListener('click', (ev) => {
          ev.stopPropagation();
          selectBlock(block);
        });
      });

      document.addEventListener('click', (ev) => {
        if (!toolbar.contains(ev.target) && !ev.target.classList.contains('text-block')) {
          textBlocks.forEach((b) => b.classList.remove('selected'));
          activeBlock = null;
          toolbar.classList.remove('visible');
        }
      });

      toolbar.addEventListener('mousedown', (ev) => {
        if (ev.target.tagName !== 'SELECT' && ev.target.tagName !== 'INPUT') {
          ev.preventDefault();
        }
      });

      document.getElementById('tbFont').addEventListener('change', (ev) => {
        if (activeBlock) activeBlock.style.fontFamily = ev.target.value;
      });

      function adjustFontSize(delta) {
        if (!activeBlock) return;
        const current = parseFloat(window.getComputedStyle(activeBlock).fontSize) || 24;
        const next = Math.max(10, Math.min(180, Math.round(current + delta)));
        activeBlock.style.fontSize = `${next}px`;
        syncToolbar(activeBlock);
      }

      document.getElementById('tbSizeDec').addEventListener('click', () => adjustFontSize(-2));
      document.getElementById('tbSizeInc').addEventListener('click', () => adjustFontSize(2));

      document.getElementById('tbBold').addEventListener('click', () => {
        if (!activeBlock) return;
        const isBold = Number(window.getComputedStyle(activeBlock).fontWeight) >= 600;
        activeBlock.style.fontWeight = isBold ? '400' : '700';
        syncToolbar(activeBlock);
      });

      document.getElementById('tbItalic').addEventListener('click', () => {
        if (!activeBlock) return;
        const isItalic = window.getComputedStyle(activeBlock).fontStyle === 'italic';
        activeBlock.style.fontStyle = isItalic ? 'normal' : 'italic';
        syncToolbar(activeBlock);
      });

      document.getElementById('tbUnderline').addEventListener('click', () => {
        if (!activeBlock) return;
        const hasUnderline = window.getComputedStyle(activeBlock).textDecorationLine.includes('underline');
        activeBlock.style.textDecoration = hasUnderline ? 'none' : 'underline';
        syncToolbar(activeBlock);
      });

      document.getElementById('tbColor').addEventListener('input', (ev) => {
        if (activeBlock) activeBlock.style.color = ev.target.value;
      });

      toolbar.querySelectorAll('[data-align]').forEach((btn) => {
        btn.addEventListener('click', () => {
          if (!activeBlock) return;
          activeBlock.style.textAlign = btn.dataset.align;
          syncToolbar(activeBlock);
        });
      });

      document.getElementById('btnCompare').addEventListener('click', (ev) => {
        slideCanvas.classList.toggle('show-original');
        ev.currentTarget.classList.toggle('active');
      });

      document.getElementById('btnBoxes').addEventListener('click', (ev) => {
        slideCanvas.classList.toggle('debug-boxes');
        ev.currentTarget.classList.toggle('active');
      });

      document.getElementById('btnReset').addEventListener('click', () => {
        textBlocks.forEach((block) => {
          block.textContent = block.dataset.originalText || '';
        });
      });

      document.getElementById('btnDownload').addEventListener('click', () => {
        const blob = new Blob([document.documentElement.outerHTML], { type: 'text/html;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = {{ output_filename | tojson }};
        link.click();
        URL.revokeObjectURL(url);
      });
    })();
  </script>
</body>
</html>
""")

INDEX_HTML_TEMPLATE = Template("""\
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Layout-Aware Text Extraction — Slide Gallery</title>
  <style>
    body {
      margin: 0;
      font-family: system-ui, -apple-system, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      padding: 32px 24px;
    }
    .container {
      max-width: 1100px;
      margin: 0 auto;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 26px;
    }
    p.sub {
      margin: 0 0 28px;
      color: #94a3b8;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
      gap: 20px;
    }
    .card {
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 12px;
      overflow: hidden;
      text-decoration: none;
      color: inherit;
      transition: transform 0.15s ease, border-color 0.15s ease;
      display: flex;
      flex-direction: column;
    }
    .card:hover {
      transform: translateY(-3px);
      border-color: #38bdf8;
    }
    .card-body {
      padding: 16px;
    }
    .card-title {
      font-weight: 600;
      font-size: 16px;
      margin-bottom: 6px;
    }
    .card-meta {
      font-size: 13px;
      color: #94a3b8;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>Layout-Aware Slide Text Extraction</h1>
    <p class="sub">Klik salah satu slide di bawah ini untuk membuka versi HTML interaktif (background bersih hasil inpainting + teks dapat diedit).</p>
    <div class="grid">
      {% for slide in slides %}
      <a class="card" href="{{ slide.filename }}">
        <div class="card-body">
          <div class="card-title">{{ slide.title }}</div>
          <div class="card-meta">{{ slide.blocks_count }} blok teks diekstrak · {{ slide.width }}×{{ slide.height }}px</div>
        </div>
      </a>
      {% endfor %}
    </div>
  </div>
</body>
</html>
""")


def _encode_bgr_as_jpeg_base64(image_bgr: np.ndarray, quality: int = 92) -> str:
    ok, buffer = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Gagal mengencode gambar ke JPEG.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def render_slide_html(
    slide_title: str,
    output_path: Path,
    inpainted_bgr: np.ndarray,
    original_bgr: np.ndarray,
    blocks: list[TextBlock],
) -> Path:
    """Tulis file HTML interaktif mandiri untuk satu slide."""
    height, width = inpainted_bgr.shape[:2]
    html_content = SLIDE_HTML_TEMPLATE.render(
        slide_title=slide_title,
        output_filename=output_path.name,
        width=width,
        height=height,
        bg_base64=_encode_bgr_as_jpeg_base64(inpainted_bgr),
        original_base64=_encode_bgr_as_jpeg_base64(original_bgr, quality=85),
        blocks=blocks,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_content, encoding="utf-8")
    return output_path


def render_gallery_index(output_dir: Path, slides_meta: list[dict[str, object]]) -> Path:
    """Buat halaman index.html untuk menavigasi seluruh slide hasil konversi."""
    index_path = output_dir / "index.html"
    index_path.write_text(INDEX_HTML_TEMPLATE.render(slides=slides_meta), encoding="utf-8")
    return index_path
