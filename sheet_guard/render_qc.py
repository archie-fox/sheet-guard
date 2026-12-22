"""Publication-grade Before/After Unwrapping Plate & XY Cross-Section QC Renderer."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sheet_guard.io_tifxyz import ChunkedVolume, TifXYZSurface


def _load_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _stretch_u8(
    arr: np.ndarray, valid: np.ndarray | None = None, p_lo: float = 1.5, p_hi: float = 98.5
) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    mask = np.isfinite(a) & (a > 0.0) if valid is None else (valid & np.isfinite(a))
    if not np.any(mask):
        return np.zeros(a.shape, dtype=np.uint8)
    lo = float(np.percentile(a[mask], p_lo))
    hi = float(np.percentile(a[mask], p_hi))
    if hi - lo < 1e-3:
        lo, hi = 0.0, 255.0
    out = np.clip((a - lo) / max(hi - lo, 1e-3) * 255.0, 0.0, 255.0).astype(np.uint8)
    if valid is not None:
        out = np.where(valid, out, np.uint8(14))
    return out


def render_flattened_ct(
    surface: TifXYZSurface,
    volume: ChunkedVolume,
    *,
    out_hw: tuple[int, int] | None = None,
    max_uv: int = 640,
    slab_offsets_vx: Sequence[float] = (-1.0, 0.0, 1.0),
    highlight_mask: np.ndarray | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Render a fiber-visible flattened CT image along a `.tifxyz` surface."""
    gx, gy, gz, v_up, n_zyx = surface.upsample_valid_aware(out_hw=out_hw, max_uv=max_uv, order=1)
    h, w = gx.shape
    acc = np.zeros((h, w), dtype=np.float32)
    offsets = tuple(float(o) for o in slab_offsets_vx) or (0.0,)

    rr, cc = np.nonzero(v_up)
    if rr.size > 0:
        for dv in offsets:
            qz = gz[rr, cc] + np.float32(dv) * n_zyx[0, rr, cc]
            qy = gy[rr, cc] + np.float32(dv) * n_zyx[1, rr, cc]
            qx = gx[rr, cc] + np.float32(dv) * n_zyx[2, rr, cc]
            acc[rr, cc] += volume.sample_points_trilinear(qz, qy, qx)
        acc[rr, cc] /= float(len(offsets))

    gray = _stretch_u8(acc, valid=v_up)
    rgb = np.stack([gray, gray, gray], axis=-1)

    # Mark invalid/hole cells in subtle deep crimson-slate so missing stripes/holes stand out honestly.
    invalid = ~v_up
    rgb[invalid] = np.array([48, 18, 24], dtype=np.uint8)

    if highlight_mask is not None and highlight_mask.shape == surface.shape:
        hm_img = Image.fromarray(highlight_mask.astype(np.uint8) * 255).resize(
            (w, h), Image.Resampling.NEAREST
        )
        hm = np.asarray(hm_img) > 127
        # Soft amber tint on quarantined/repaired zones.
        rgb[hm] = np.clip(0.72 * rgb[hm].astype(np.float32) + 0.28 * np.array([255, 195, 55]), 0, 255).astype(
            np.uint8
        )

    return Image.fromarray(rgb), acc


def _trace_surface_on_z_slice(
    surface: TifXYZSurface,
    z_slice: float,
    *,
    z_tol: float | None = None,
) -> list[list[tuple[float, float]]]:
    """Extract ordered `(x, y)` polylines where `surface` intersects horizontal plane `z = z_slice`."""
    tol = float(z_tol) if z_tol is not None else max(3.5, 0.85 * surface.step_vox)
    v = surface.valid
    if not np.any(v):
        return []

    # Check whether rows or columns run along Z so we pick the sweep axis orthogonal to Z.
    dz_r = np.abs(np.diff(surface.z, axis=0))[v[:-1, :] & v[1:, :]]
    dz_c = np.abs(np.diff(surface.z, axis=1))[v[:, :-1] & v[:, 1:]]
    med_r = float(np.median(dz_r)) if dz_r.size > 0 else 0.0
    med_c = float(np.median(dz_c)) if dz_c.size > 0 else 0.0

    polylines: list[list[tuple[float, float]]] = []
    if med_r >= med_c:
        # Rows progress along Z -> for each column find crossings or nearest row within z_tol.
        gh, gw = surface.shape
        pts: list[tuple[float, float] | None] = [None] * gw
        for c in range(gw):
            vc = v[:, c]
            if not np.any(vc):
                continue
            zc = surface.z[:, c]
            # Exact linear crossing between adjacent valid rows straddling z_slice.
            found = False
            for r in range(gh - 1):
                if vc[r] and vc[r + 1]:
                    z0, z1 = float(zc[r]), float(zc[r + 1])
                    if (z0 <= z_slice <= z1) or (z1 <= z_slice <= z0):
                        t = (z_slice - z0) / (z1 - z0) if abs(z1 - z0) > 1e-5 else 0.5
                        px = float(surface.x[r, c] + t * (surface.x[r + 1, c] - surface.x[r, c]))
                        py = float(surface.y[r, c] + t * (surface.y[r + 1, c] - surface.y[r, c]))
                        pts[c] = (px, py)
                        found = True
                        break
            if not found:
                idxs = np.flatnonzero(vc)
                k = idxs[int(np.argmin(np.abs(zc[idxs] - z_slice)))]
                if abs(float(zc[k]) - z_slice) <= tol:
                    pts[c] = (float(surface.x[k, c]), float(surface.y[k, c]))
    else:
        gh, gw = surface.shape
        pts = [None] * gh
        for r in range(gh):
            vr = v[r, :]
            if not np.any(vr):
                continue
            zr = surface.z[r, :]
            found = False
            for c in range(gw - 1):
                if vr[c] and vr[c + 1]:
                    z0, z1 = float(zr[c]), float(zr[c + 1])
                    if (z0 <= z_slice <= z1) or (z1 <= z_slice <= z0):
                        t = (z_slice - z0) / (z1 - z0) if abs(z1 - z0) > 1e-5 else 0.5
                        px = float(surface.x[r, c] + t * (surface.x[r, c + 1] - surface.x[r, c]))
                        py = float(surface.y[r, c] + t * (surface.y[r, c + 1] - surface.y[r, c]))
                        pts[r] = (px, py)
                        found = True
                        break
            if not found:
                idxs = np.flatnonzero(vr)
                k = idxs[int(np.argmin(np.abs(zr[idxs] - z_slice)))]
                if abs(float(zr[k]) - z_slice) <= tol:
                    pts[r] = (float(surface.x[r, k]), float(surface.y[r, k]))

    # Split polyline wherever invalid gaps or huge jump seams occur.
    max_seg = max(45.0, 3.5 * surface.step_vox)
    cur: list[tuple[float, float]] = []
    for p in pts:
        if p is None:
            if len(cur) >= 2:
                polylines.append(cur)
            cur = []
            continue
        if cur and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > max_seg:
            if len(cur) >= 2:
                polylines.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if len(cur) >= 2:
        polylines.append(cur)
    return polylines


def render_xy_cross_section(
    volume: ChunkedVolume,
    z_slice: float,
    y_range: tuple[int, int],
    x_range: tuple[int, int],
    overlays: Sequence[tuple[TifXYZSurface, tuple[int, int, int], str]],
    *,
    out_size: tuple[int, int] = (640, 480),
    voxel_size_um: float = 8.64,
    line_width: int = 3,
    z_tol: float | None = None,
) -> Image.Image:
    """Render an exact XY CT slice at `z = z_slice` with color-coded surface cross-section traces."""
    y0, y1 = int(y_range[0]), int(y_range[1])
    x0, x1 = int(x_range[0]), int(x_range[1])
    dy, dx = max(2, y1 - y0), max(2, x1 - x0)
    zi = max(0, min(volume.shape[0] - 1, round(float(z_slice))))
    sub = volume.read_subvolume(zi, y0, x0, 1, dy, dx)[0]
    gray = _stretch_u8(sub, p_lo=2.0, p_hi=98.5)
    rgb = np.stack([gray, gray, gray], axis=-1)

    img = Image.fromarray(rgb)
    out_w, out_h = int(out_size[0]), int(out_size[1])
    # Preserve aspect ratio inside requested box.
    scale = min(out_w / float(dx), out_h / float(dy))
    rw = max(16, int(round(dx * scale)))
    rh = max(16, int(round(dy * scale)))
    img = img.resize((rw, rh), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (out_w, out_h), (14, 16, 20))
    ox = (out_w - rw) // 2
    oy = (out_h - rh) // 2
    canvas.paste(img, (ox, oy))
    draw = ImageDraw.Draw(canvas)

    sx = rw / float(dx)
    sy = rh / float(dy)
    for surf, color, _label in overlays:
        polys = _trace_surface_on_z_slice(surf, float(z_slice), z_tol=z_tol)
        for poly in polys:
            screen_pts = [(ox + (px - x0) * sx, oy + (py - y0) * sy) for px, py in poly]
            draw.line(screen_pts, fill=color, width=int(line_width), joint="curve")

    # Legend pill in top-left corner.
    font = _load_font(13)
    ly = 10
    for _surf, color, label in overlays:
        if not label:
            continue
        draw.rectangle([10, ly, 10 + 18 + len(label) * 8 + 10, ly + 20], fill=(12, 14, 18))
        draw.rectangle([14, ly + 5, 26, ly + 15], fill=color)
        draw.text((32, ly + 2), label, fill=(238, 242, 248), font=font)
        ly += 24

    # 1 mm scale bar in bottom-right corner.
    mm_vx = 1000.0 / max(float(voxel_size_um), 0.1)
    bar_mm = 1.0 if mm_vx * sx <= out_w * 0.4 else (0.5 if 0.5 * mm_vx * sx <= out_w * 0.4 else 0.25)
    bar_px = max(20, int(round(bar_mm * mm_vx * sx)))
    bx1 = out_w - 18
    bx0 = max(18, bx1 - bar_px)
    by = out_h - 20
    draw.rectangle([bx0 - 6, by - 20, bx1 + 6, by + 8], fill=(12, 14, 18))
    draw.line([(bx0, by), (bx1, by)], fill=(255, 255, 255), width=3)
    draw.text((bx0, by - 18), f"{bar_mm:g} mm (z={zi})", fill=(245, 247, 250), font=font)
    return canvas


def _fit_panel(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    w, h = img.size
    sc = min(target_w / float(max(w, 1)), target_h / float(max(h, 1)))
    nw = max(1, int(round(w * sc)))
    nh = max(1, int(round(h * sc)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    out = Image.new("RGB", (target_w, target_h), (14, 16, 20))
    out.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return out


def compose_before_after_plate(
    *,
    title: str,
    subtitle: str,
    flat_before: Image.Image,
    flat_after: Image.Image,
    xy_before: Image.Image,
    xy_after: Image.Image,
    label_flat_before: str = "BEFORE - Raw Public .tifxyz Surface",
    label_flat_after: str = "AFTER - sheet-guard Repaired Surface",
    label_xy_before: str = "BEFORE - XY CT Cross-Section",
    label_xy_after: str = "AFTER - XY CT Cross-Section (Single-Wrap Lock)",
    footer_metrics: str = "",
    output_path: str | Path,
    panel_size: tuple[int, int] = (580, 420),
) -> Path:
    """Compose a 2x2 publication-grade Before/After Unwrapping QC plate."""
    pw, ph = int(panel_size[0]), int(panel_size[1])
    pad = 18
    hdr_h = 68
    cap_h = 28
    ftr_h = 40 if footer_metrics else 14
    total_w = 2 * pw + 3 * pad
    total_h = hdr_h + 2 * (ph + cap_h) + 3 * pad + ftr_h

    canvas = Image.new("RGB", (total_w, total_h), (18, 21, 27))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(14)
    f_cap = _load_font(15)
    f_ftr = _load_font(14)

    draw.text((pad, 12), title, fill=(244, 247, 252), font=f_title)
    draw.text((pad, 40), subtitle, fill=(168, 182, 200), font=f_sub)

    panels = [
        (0, 0, flat_before, label_flat_before, (255, 118, 108)),
        (0, 1, flat_after, label_flat_after, (52, 232, 178)),
        (1, 0, xy_before, label_xy_before, (255, 118, 108)),
        (1, 1, xy_after, label_xy_after, (52, 232, 178)),
    ]
    for row, col, p_img, cap, accent in panels:
        x0 = pad + col * (pw + pad)
        y0 = hdr_h + pad + row * (ph + cap_h + pad)
        draw.rectangle([x0, y0, x0 + pw, y0 + cap_h], fill=(28, 33, 42))
        draw.rectangle([x0, y0, x0 + 5, y0 + cap_h], fill=accent)
        draw.text((x0 + 12, y0 + 5), cap, fill=(238, 242, 248), font=f_cap)
        fitted = _fit_panel(p_img, pw, ph)
        canvas.paste(fitted, (x0, y0 + cap_h))
        draw.rectangle([x0, y0, x0 + pw, y0 + cap_h + ph], outline=(52, 60, 74), width=1)

    if footer_metrics:
        fy = total_h - ftr_h + 8
        draw.rectangle([pad, fy - 4, total_w - pad, total_h - 8], fill=(26, 31, 40))
        draw.text((pad + 10, fy + 2), footer_metrics, fill=(214, 226, 240), font=f_ftr)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, optimize=True)
    return out_p


def compose_hero_multiscroll_plate(
    panel_paths: Sequence[str | Path],
    titles: Sequence[str],
    output_path: str | Path,
    *,
    main_title: str = "sheet-guard: Pure-CPU CT-Guided .tifxyz Repair Across 4 Real Herculaneum Scrolls",
    main_subtitle: str = "Zero PyTorch / Zero GPU | Sheet-Switch Quarantine + Huber-IRLS Retracing + Crest-to-Recto Snapping",
    tile_size: tuple[int, int] = (720, 560),
) -> Path:
    """Assemble a 2x2 Hero Multi-Scroll Showcase Contact Sheet for README top-of-page display."""
    tw, th = int(tile_size[0]), int(tile_size[1])
    pad = 16
    hdr_h = 68
    cap_h = 26
    n = len(panel_paths)
    cols = 2
    rows = max(1, math.ceil(n / cols))
    total_w = cols * tw + (cols + 1) * pad
    total_h = hdr_h + rows * (th + cap_h + pad) + pad

    canvas = Image.new("RGB", (total_w, total_h), (14, 17, 22))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(14)
    f_cap = _load_font(14)

    draw.text((pad, 12), main_title, fill=(246, 249, 254), font=f_title)
    draw.text((pad, 40), main_subtitle, fill=(160, 176, 198), font=f_sub)

    for idx, p in enumerate(panel_paths):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = hdr_h + pad + r * (th + cap_h + pad)
        cap = titles[idx] if idx < len(titles) else Path(p).stem
        draw.rectangle([x0, y0, x0 + tw, y0 + cap_h], fill=(28, 34, 44))
        draw.text((x0 + 10, y0 + 5), cap, fill=(78, 232, 186), font=f_cap)
        im = Image.open(p).convert("RGB")
        canvas.paste(_fit_panel(im, tw, th), (x0, y0 + cap_h))
        draw.rectangle([x0, y0, x0 + tw, y0 + cap_h + th], outline=(58, 68, 84), width=1)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p, optimize=True)
    return out_p
