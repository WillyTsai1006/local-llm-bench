from html import escape
from pathlib import Path
from typing import Sequence


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if vmax <= vmin:
        return [vmin]
    step = (vmax - vmin) / max(count - 1, 1)
    return [vmin + i * step for i in range(count)]


def save_line_chart_svg(
    output_path: str,
    title: str,
    x_label: str,
    y_label: str,
    series: list[dict],
    width: int = 760,
    height: int = 440,
) -> Path:
    """Render a clean, self-contained SVG multi-series line chart with gridlines & legend.

    Each item in `series` is:
      {"name": str, "x": list[float], "y": list[float], "color": str (optional)}
    """
    palette = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c", "#0891b2"]
    pad_l, pad_r, pad_t, pad_b = 75, 30, 55, 70
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_x = [xv for s in series for xv in s["x"]]
    all_y = [yv for s in series for yv in s["y"]]
    if not all_x or not all_y:
        raise ValueError("Cannot plot empty series.")

    x_min, x_max = min(all_x), max(all_x)
    y_min = 0.0 if min(all_y) >= 0 else min(all_y)
    y_max = max(all_y) * 1.12 if max(all_y) > 0 else 1.0
    if x_max == x_min:
        x_min -= 1.0
        x_max += 1.0
    if y_max == y_min:
        y_max += 1.0

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{escape(title)}</text>',
    ]

    # Y gridlines and ticks
    for tick in _nice_ticks(y_min, y_max, 5):
        py = sy(tick)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#4b5563">{tick:.2f}</text>')

    # X gridlines and ticks
    unique_x = sorted(set(all_x))
    x_ticks = unique_x if len(unique_x) <= 8 else _nice_ticks(x_min, x_max, 6)
    for tick in x_ticks:
        px = sx(tick)
        lines.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" stroke="#f3f4f6" stroke-width="1"/>')
        lbl = f"{int(tick)}" if float(tick).is_integer() else f"{tick:.2f}"
        lines.append(f'<text x="{px:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#4b5563">{lbl}</text>')

    # Axes
    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>')

    # Axis Labels
    lines.append(f'<text x="{pad_l + plot_w/2:.1f}" y="{height - 15}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#1f2937">{escape(x_label)}</text>')
    lines.append(f'<text x="18" y="{pad_t + plot_h/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#1f2937" transform="rotate(-90 18 {pad_t + plot_h/2:.1f})">{escape(y_label)}</text>')

    # Series
    for idx, s in enumerate(series):
        color = s.get("color", palette[idx % len(palette)])
        pts = sorted(zip(s["x"], s["y"]), key=lambda p: p[0])
        poly = " ".join(f"{sx(px):.1f},{sy(py):.1f}" for px, py in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>')
        for px, py in pts:
            lines.append(f'<circle cx="{sx(px):.1f}" cy="{sy(py):.1f}" r="4" fill="{color}"/>')

    # Legend
    if len(series) > 1 or series[0].get("name"):
        lx = pad_l + 12
        ly = pad_t + 12
        for idx, s in enumerate(series):
            color = s.get("color", palette[idx % len(palette)])
            name = s.get("name", f"Series {idx+1}")
            lines.append(f'<rect x="{lx}" y="{ly + idx*18 - 8}" width="12" height="12" fill="{color}"/>')
            lines.append(f'<text x="{lx + 18}" y="{ly + idx*18 + 2}" font-family="sans-serif" font-size="11" fill="#111827">{escape(name)}</text>')

    lines.append("</svg>")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def save_telemetry_timeline_svg(
    output_path: str,
    title: str,
    elapsed_s: Sequence[float],
    gpu_mem_mib: Sequence[float | None],
    gpu_util_pct: Sequence[float | None],
    gpu_power_w: Sequence[float | None],
    gpu_temp_c: Sequence[float | None],
) -> Path:
    """Render a 2-series GPU telemetry timeline SVG (VRAM GiB or Util % & Power W)."""
    series: list[dict] = []
    if any(v is not None for v in gpu_util_pct):
        pts = [(t, v) for t, v in zip(elapsed_s, gpu_util_pct) if v is not None]
        series.append({"name": "GPU Util (%)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#2563eb"})
    if any(v is not None for v in gpu_power_w):
        pts = [(t, v) for t, v in zip(elapsed_s, gpu_power_w) if v is not None]
        series.append({"name": "Power (W)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#dc2626"})
    if any(v is not None for v in gpu_temp_c):
        pts = [(t, v) for t, v in zip(elapsed_s, gpu_temp_c) if v is not None]
        series.append({"name": "Temp (C)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#ea580c"})
    if any(v is not None for v in gpu_mem_mib):
        pts = [(t, v / 1024.0 * 100.0) for t, v in zip(elapsed_s, gpu_mem_mib) if v is not None]
        series.append({"name": "VRAM Used (x0.01 GiB)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#16a34a"})

    if not series:
        raise ValueError("No valid telemetry samples to plot.")
    return save_line_chart_svg(
        output_path=output_path,
        title=title,
        x_label="Elapsed Time (s)",
        y_label="Sensor Value",
        series=series,
    )



def save_bar_chart_svg(
    output_path: str,
    title: str,
    x_label: str,
    y_label: str,
    categories: Sequence[str],
    values: Sequence[float],
    color: str = "#2563eb",
    width: int = 760,
    height: int = 440,
) -> Path:
    pad_l, pad_r, pad_t, pad_b = 75, 30, 55, 80
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not categories or len(categories) != len(values):
        raise ValueError("Categories and values must be non-empty and equal length.")

    y_min = 0.0
    y_max = max(values) * 1.15 if max(values) > 0 else 1.0

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">{escape(title)}</text>',
    ]

    for tick in _nice_ticks(y_min, y_max, 5):
        py = sy(tick)
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11" fill="#4b5563">{tick:.2f}</text>')

    lines.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>')
    lines.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#374151" stroke-width="1.5"/>')

    slot_w = plot_w / len(categories)
    bar_w = min(slot_w * 0.55, 70.0)
    for idx, (cat, val) in enumerate(zip(categories, values)):
        cx = pad_l + idx * slot_w + slot_w / 2.0
        bx = cx - bar_w / 2.0
        by = sy(val)
        bh = (pad_t + plot_h) - by
        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')
        lines.append(f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#111827">{val:.2f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#374151">{escape(cat)}</text>')

    lines.append(f'<text x="{pad_l + plot_w/2:.1f}" y="{height - 15}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#1f2937">{escape(x_label)}</text>')
    lines.append(f'<text x="18" y="{pad_t + plot_h/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#1f2937" transform="rotate(-90 18 {pad_t + plot_h/2:.1f})">{escape(y_label)}</text>')
    lines.append("</svg>")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def save_telemetry_timeline_svg(
    output_path: str,
    title: str,
    elapsed_s: Sequence[float],
    gpu_mem_mib: Sequence[float | None],
    gpu_util_pct: Sequence[float | None],
    gpu_power_w: Sequence[float | None],
    gpu_temp_c: Sequence[float | None],
) -> Path:
    """Render a 2-series GPU telemetry timeline SVG (VRAM GiB or Util % & Power W)."""
    series: list[dict] = []
    if any(v is not None for v in gpu_util_pct):
        pts = [(t, v) for t, v in zip(elapsed_s, gpu_util_pct) if v is not None]
        series.append({"name": "GPU Util (%)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#2563eb"})
    if any(v is not None for v in gpu_power_w):
        pts = [(t, v) for t, v in zip(elapsed_s, gpu_power_w) if v is not None]
        series.append({"name": "Power (W)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#dc2626"})
    if any(v is not None for v in gpu_temp_c):
        pts = [(t, v) for t, v in zip(elapsed_s, gpu_temp_c) if v is not None]
        series.append({"name": "Temp (C)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#ea580c"})
    if any(v is not None for v in gpu_mem_mib):
        pts = [(t, v / 1024.0 * 100.0) for t, v in zip(elapsed_s, gpu_mem_mib) if v is not None]
        series.append({"name": "VRAM Used (x0.01 GiB)", "x": [p[0] for p in pts], "y": [p[1] for p in pts], "color": "#16a34a"})

    if not series:
        raise ValueError("No valid telemetry samples to plot.")
    return save_line_chart_svg(
        output_path=output_path,
        title=title,
        x_label="Elapsed Time (s)",
        y_label="Sensor Value",
        series=series,
    )

