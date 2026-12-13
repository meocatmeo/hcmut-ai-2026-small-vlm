"""Pure Pillow/NumPy document realism augmentor (with optional Augraphy) & negative generator."""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def _apply_optional_augraphy(img: Image.Image) -> Image.Image | None:
    try:
        from augraphy import AugraphyPipeline, BleedThrough, ColorPaper, InkBleed, NoiseTexturize  # type: ignore

        pipe = AugraphyPipeline(
            ink_phase=[InkBleed(intensity_range=(0.08, 0.2)), BleedThrough(intensity_range=(0.05, 0.12))],
            paper_phase=[ColorPaper(hue_range=(15, 45), saturation_range=(5, 25)), NoiseTexturize(sigma_range=(2, 6))],
        )
        arr = np.array(img.convert("RGB"))
        out = pipe(arr)
        return Image.fromarray(out.astype(np.uint8))
    except Exception:
        return None


def generate_negative_image(rng: random.Random, base_doc_img: Image.Image | None = None) -> tuple[Image.Image, str]:
    """Generate 6 types of negative images whose Part 2 GT is {}."""
    kind = rng.choice(
        [
            "blank_white",
            "extreme_blur_doc",
            "random_noise_pattern",
            "non_doc_color_blocks",
            "extreme_glare_whiteout",
            "photo_desk_no_doc",
        ]
    )
    w = rng.randint(480, 820)
    h = rng.randint(240, 560)

    if kind == "blank_white":
        bg = rng.randint(240, 254)
        arr = np.full((h, w, 3), bg, dtype=np.uint8)
        noise = rng.randint(0, 4)
        if noise:
            arr = np.clip(arr.astype(np.int16) + np.random.default_rng(rng.randint(0, 10**6)).integers(-noise, noise + 1, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr), kind

    if kind == "extreme_blur_doc" and base_doc_img is not None:
        small = base_doc_img.convert("RGB").resize((max(32, base_doc_img.width // 10), max(24, base_doc_img.height // 10)), Image.Resampling.BILINEAR)
        blurred = small.resize(base_doc_img.size, Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=14))
        return blurred, kind

    if kind == "extreme_glare_whiteout":
        np_rng = np.random.default_rng(rng.randint(0, 10**6))
        if base_doc_img is not None:
            base = base_doc_img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
            arr = np.array(base, dtype=np.float32) * 0.15 + 216.0
            arr = arr + np_rng.normal(0.0, 4.0, arr.shape)
            out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            return out.filter(ImageFilter.GaussianBlur(radius=11.0)), kind
        arr = np.clip(235.0 + np_rng.normal(0.0, 5.0, (h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr), kind

    if kind == "photo_desk_no_doc":
        np_rng = np.random.default_rng(rng.randint(0, 10**6))
        tone = rng.choice([(132, 118, 102), (165, 160, 152), (96, 102, 110), (195, 180, 156)])
        arr = np.empty((h, w, 3), dtype=np.float32)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = tone
        # Add subtle wood/fabric grain & vignette (empty surface with no document text)
        grain = np_rng.normal(0.0, 6.0, (h, 1, 3)) + np_rng.normal(0.0, 4.5, (h, w, 3))
        yy, xx = np.ogrid[:h, :w]
        dist = ((xx - w / 2.0) / max(w / 2.0, 1.0)) ** 2 + ((yy - h / 2.0) / max(h / 2.0, 1.0)) ** 2
        arr = (arr + grain) * np.clip(1.05 - 0.18 * dist[:, :, None], 0.7, 1.08)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.2)), kind

    if kind == "random_noise_pattern":
        np_rng = np.random.default_rng(rng.randint(0, 10**6))
        arr = np_rng.integers(180, 250, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(arr), kind

    # non_doc_color_blocks
    img = Image.new("RGB", (w, h), (rng.randint(40, 200), rng.randint(40, 200), rng.randint(40, 200)))
    draw = ImageDraw.Draw(img)
    for _ in range(8):
        x0, y0 = rng.randint(0, w - 40), rng.randint(0, h - 40)
        x1, y1 = min(w, x0 + rng.randint(30, 220)), min(h, y0 + rng.randint(30, 180))
        col = (rng.randint(20, 235), rng.randint(20, 235), rng.randint(20, 235))
        draw.rectangle([x0, y0, x1, y1], fill=col)
    return img.filter(ImageFilter.GaussianBlur(radius=2.0)), kind


def _compute_perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: list[tuple[float, float]],
) -> list[float]:
    """Compute 8 PIL PERSPECTIVE coefficients mapping output (dst) -> input (src)."""
    matrix = []
    rhs = []
    for (x, y), (X, Y) in zip(dst_pts, src_pts):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -X * x, -X * y])
        rhs.append(X)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -Y * x, -Y * y])
        rhs.append(Y)
    A = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(A, b)
    return [float(c) for c in coeffs]


@dataclass
class DocumentAugmentor:
    """Applies realistic camera/scanner degradations and 90/180/270 rotations."""

    seed: int = 42
    rotation_prob: float = 0.18
    use_augraphy_if_available: bool = False

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)

    def _add_stamp(self, img: Image.Image) -> Image.Image:
        out = img.convert("RGBA")
        overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        r = min(out.width, out.height) // 9
        r = max(22, min(r, 56))
        cx = self.rng.randint(int(out.width * 0.55), max(int(out.width * 0.55) + 1, out.width - r - 15))
        cy = self.rng.randint(int(out.height * 0.45), max(int(out.height * 0.45) + 1, out.height - r - 15))
        red = (195, 35, 35, 95)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=red, width=3)
        draw.ellipse([cx - int(r * 0.72), cy - int(r * 0.72), cx + int(r * 0.72), cy + int(r * 0.72)], outline=red, width=1)

        # 5-pointed star at stamp center (Vietnamese official red stamp style)
        r_outer = max(6.0, r * 0.34)
        r_inner = r_outer * 0.42
        star_pts: list[tuple[float, float]] = []
        for i in range(10):
            angle = -math.pi / 2.0 + i * (math.pi / 5.0)
            rad = r_outer if i % 2 == 0 else r_inner
            star_pts.append((cx + rad * math.cos(angle), cy + rad * math.sin(angle)))
        draw.polygon(star_pts, fill=(195, 35, 35, 65), outline=red)
        return Image.alpha_composite(out, overlay).convert("RGB")

    def _add_blue_signature(self, img: Image.Image) -> Image.Image:
        """Draw a translucent blue ballpoint cursive signature matching real signed invoices."""
        out = img.convert("RGBA")
        overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        w, h = out.size
        sig_w = self.rng.randint(max(65, int(w * 0.14)), max(75, int(w * 0.28)))
        sig_h = self.rng.randint(max(24, int(h * 0.08)), max(30, int(h * 0.16)))
        x0 = self.rng.randint(int(w * 0.48), max(int(w * 0.48) + 1, w - sig_w - 14))
        y0 = self.rng.randint(int(h * 0.56), max(int(h * 0.56) + 1, h - sig_h - 14))

        blue = (20, 56, 172, self.rng.randint(150, 185))
        n_pts = self.rng.randint(28, 42)
        freq = self.rng.uniform(3.2, 5.8)
        phase = self.rng.uniform(0.0, math.pi * 2.0)
        tilt = self.rng.uniform(-0.18, 0.14)

        pts: list[tuple[float, float]] = []
        for idx in range(n_pts):
            t = idx / float(n_pts - 1)
            envelope = math.sin(math.pi * t) ** 0.55
            px = x0 + t * sig_w + 0.08 * sig_w * math.sin(freq * math.pi * t + phase) * envelope
            py = (
                y0
                + sig_h * (0.5 + tilt * (t - 0.5))
                + 0.42 * sig_h * math.sin(freq * 1.4 * math.pi * t + phase) * envelope
                + self.rng.uniform(-1.5, 1.5)
            )
            pts.append((px, py))

        stroke_w = 2 if min(w, h) < 700 else 3
        draw.line(pts, fill=blue, width=stroke_w, joint="curve")

        # Add an underline / tail flourish occasionally
        if self.rng.random() < 0.7:
            tail_y = y0 + sig_h * self.rng.uniform(0.75, 0.95)
            tail = [
                (x0 + sig_w * 0.12, tail_y),
                (x0 + sig_w * 0.55, tail_y - self.rng.uniform(2, 6)),
                (x0 + sig_w * 0.96, tail_y - self.rng.uniform(0, 4)),
            ]
            draw.line(tail, fill=blue, width=max(1, stroke_w - 1), joint="curve")

        return Image.alpha_composite(out, overlay).convert("RGB")

    def _add_perspective_desk(self, img: Image.Image) -> Image.Image:
        """Place document on a neutral desk background with subtle 3D camera perspective & shadow."""
        w, h = img.size
        pad_x = self.rng.randint(max(24, int(w * 0.04)), max(36, int(w * 0.08)))
        pad_y = self.rng.randint(max(24, int(h * 0.04)), max(36, int(h * 0.08)))
        cw, ch = w + 2 * pad_x, h + 2 * pad_y

        # Textured desk surface (neutral gray desk, warm slate, or light wood)
        base_tone = self.rng.choice([(145, 148, 152), (168, 162, 152), (124, 130, 138), (186, 174, 156)])
        desk_arr = np.empty((ch, cw, 3), dtype=np.float32)
        desk_arr[:, :, 0] = base_tone[0]
        desk_arr[:, :, 1] = base_tone[1]
        desk_arr[:, :, 2] = base_tone[2]
        desk_arr += self.np_rng.normal(0.0, 4.5, size=(ch, cw, 3))
        canvas = Image.fromarray(np.clip(desk_arr, 0, 255).astype(np.uint8)).convert("RGBA")

        # Subtle 2.0% - 5.5% inward/outward corner warp so text remains completely legible
        dx = max(4.0, w * 0.045)
        dy = max(4.0, h * 0.045)
        dst_pts = [
            (pad_x + self.rng.uniform(-0.25 * dx, 0.85 * dx), pad_y + self.rng.uniform(-0.2 * dy, 0.8 * dy)),
            (pad_x + w - self.rng.uniform(-0.25 * dx, 0.85 * dx), pad_y + self.rng.uniform(-0.2 * dy, 0.8 * dy)),
            (pad_x + w - self.rng.uniform(-0.25 * dx, 0.45 * dx), pad_y + h - self.rng.uniform(-0.2 * dy, 0.6 * dy)),
            (pad_x + self.rng.uniform(-0.25 * dx, 0.45 * dx), pad_y + h - self.rng.uniform(-0.2 * dy, 0.6 * dy)),
        ]
        src_pts = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
        coeffs = _compute_perspective_coeffs(dst_pts, src_pts)

        # Soft drop shadow under the paper quad
        shadow_layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow_layer)
        off_x, off_y = self.rng.randint(4, 9), self.rng.randint(5, 11)
        shadow_pts = [(px + off_x, py + off_y) for px, py in dst_pts]
        shadow_draw.polygon(shadow_pts, fill=(20, 22, 26, 85))
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6.0))
        canvas = Image.alpha_composite(canvas, shadow_layer)

        # Warp document onto transparent RGBA layer and composite onto desk
        rgba_doc = img.convert("RGBA")
        warped = rgba_doc.transform(
            (cw, ch),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BICUBIC,
            fillcolor=(0, 0, 0, 0),
        )
        return Image.alpha_composite(canvas, warped).convert("RGB")

    def _add_lighting_gradient(self, img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        h, w, _ = arr.shape
        gx = np.linspace(self.rng.uniform(0.84, 1.02), self.rng.uniform(0.84, 1.02), w)[None, :, None]
        gy = np.linspace(self.rng.uniform(0.86, 1.02), self.rng.uniform(0.86, 1.02), h)[:, None, None]
        arr = np.clip(arr * gx * gy, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _add_fold_crease(self, img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        h, _w, _ = arr.shape
        y_mid = self.rng.randint(int(h * 0.25), max(int(h * 0.25) + 1, int(h * 0.75)))
        band = np.exp(-0.5 * ((np.arange(h) - y_mid) / 2.2) ** 2)[:, None, None]
        arr = np.clip(arr * (1.0 - 0.14 * band), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _add_paper_margin(self, img: Image.Image) -> Image.Image:
        pad = self.rng.randint(14, 34)
        bg = (self.rng.randint(200, 232), self.rng.randint(196, 226), self.rng.randint(188, 218))
        canvas = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), bg)
        canvas.paste(img, (pad, pad))
        return canvas

    def _add_glare_flash(self, img: Image.Image) -> Image.Image:
        """Simulate 1-2 glossy flash glare hotspots using elliptical Gaussian blending."""
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glare_mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(self.rng.choice([1, 1, 2])):
            cx = self.rng.uniform(0.18 * w, 0.85 * w)
            cy = self.rng.uniform(0.18 * h, 0.85 * h)
            rx = self.rng.uniform(0.14 * w, 0.34 * w)
            ry = self.rng.uniform(0.10 * h, 0.28 * h)
            theta = self.rng.uniform(0.0, math.pi)
            dx, dy = xx - cx, yy - cy
            u = dx * math.cos(theta) + dy * math.sin(theta)
            v = -dx * math.sin(theta) + dy * math.cos(theta)
            dist2 = (u / max(rx, 1.0)) ** 2 + (v / max(ry, 1.0)) ** 2
            intensity = self.rng.uniform(0.55, 0.88)
            glare_mask = np.maximum(glare_mask, intensity * np.exp(-0.5 * dist2))
        tint = np.array(
            [self.rng.uniform(246, 255), self.rng.uniform(244, 255), self.rng.uniform(238, 255)],
            dtype=np.float32,
        )
        m = glare_mask[:, :, None]
        out = arr * (1.0 - m) + tint[None, None, :] * m
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def _add_shadow_cast(self, img: Image.Image) -> Image.Image:
        """Cast soft-edged phone/hand shadow polygon across a portion of the document."""
        w, h = img.size
        mask_img = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(mask_img)
        dark_val = int(round(255 * self.rng.uniform(0.50, 0.74)))
        side = self.rng.choice(["left", "right", "top", "bottom", "corner"])
        if side == "left":
            pts = [(0, 0), (int(w * self.rng.uniform(0.28, 0.56)), 0), (int(w * self.rng.uniform(0.18, 0.52)), h), (0, h)]
        elif side == "right":
            pts = [(int(w * self.rng.uniform(0.45, 0.74)), 0), (w, 0), (w, h), (int(w * self.rng.uniform(0.48, 0.80)), h)]
        elif side == "top":
            pts = [(0, 0), (w, 0), (w, int(h * self.rng.uniform(0.26, 0.52))), (0, int(h * self.rng.uniform(0.22, 0.48)))]
        elif side == "bottom":
            pts = [(0, int(h * self.rng.uniform(0.48, 0.76))), (w, int(h * self.rng.uniform(0.44, 0.74))), (w, h), (0, h)]
        else:
            pts = [(0, int(h * self.rng.uniform(0.35, 0.65))), (int(w * self.rng.uniform(0.55, 0.90)), h), (0, h)]
        draw.polygon(pts, fill=dark_val)
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(10.0, 20.0)))
        mask = (np.array(mask_img, dtype=np.float32) / 255.0)[:, :, None]
        arr = np.array(img.convert("RGB"), dtype=np.float32) * mask
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    def _add_motion_or_defocus_blur(self, img: Image.Image) -> Image.Image:
        """Apply handheld directional motion blur or defocus/photocopy haze."""
        if self.rng.random() < 0.50:
            arr = np.array(img.convert("RGB"), dtype=np.float32)
            h, w, _ = arr.shape
            k_len = self.rng.randint(5, 11)
            angle = self.rng.uniform(0.0, math.pi)
            dx_step = math.cos(angle)
            dy_step = math.sin(angle)
            acc = np.zeros_like(arr)
            half = (k_len - 1) / 2.0
            for idx in range(k_len):
                off = idx - half
                sx = int(round(off * dx_step))
                sy = int(round(off * dy_step))
                # Shift cleanly with edge clamp
                ys = np.clip(np.arange(h) - sy, 0, h - 1)
                xs = np.clip(np.arange(w) - sx, 0, w - 1)
                acc += arr[np.ix_(ys, xs)]
            out = acc / float(k_len)
            return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

        if self.rng.random() < 0.55:
            return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(1.0, 1.9)))
        # Photocopy haze + subtle speckles
        faded = ImageEnhance.Contrast(img.convert("RGB")).enhance(self.rng.uniform(0.48, 0.72))
        arr = np.array(faded, dtype=np.float32)
        h, w, _ = arr.shape
        speck = self.np_rng.random((h, w)) < self.rng.uniform(0.002, 0.007)
        arr[speck] = self.rng.randint(40, 110)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    def _add_severe_lowres(self, img: Image.Image) -> Image.Image:
        """Simulate distant/low-DPI camera capture with downscale-upscale + heavy JPEG."""
        out = img.convert("RGB")
        scale = self.rng.uniform(0.34, 0.56)
        short_orig = max(1, min(out.width, out.height))
        eff_scale = max(scale, 240.0 / float(short_orig))
        eff_scale = min(eff_scale, 0.90)
        nw = max(160, int(round(out.width * eff_scale)))
        nh = max(160, int(round(out.height * eff_scale)))
        down = out.resize((nw, nh), Image.Resampling.BILINEAR)
        if self.rng.random() < 0.55:
            down = down.resize(out.size, Image.Resampling.BILINEAR)
        q = self.rng.randint(24, 48)
        buf = io.BytesIO()
        down.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def _add_page_warp_or_moire(self, img: Image.Image) -> Image.Image:
        """Simulate 2D sinusoidal page curl or diagonal screen-photography Moire interference."""
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape
        if self.rng.random() < 0.50:
            amp = self.rng.uniform(3.0, 8.0)
            phase = self.rng.uniform(0.0, 2.0 * math.pi)
            freq = self.rng.uniform(1.0, 1.8) * math.pi / max(float(w), 1.0)
            xs = np.arange(w, dtype=np.float32)
            ys = np.arange(h, dtype=np.float32)
            dy_shift = (amp * np.sin(freq * xs + phase))[None, :]
            y_src = np.clip(np.round(ys[:, None] + dy_shift).astype(np.int32), 0, h - 1)
            x_src = np.broadcast_to(np.arange(w, dtype=np.int32)[None, :], (h, w))
            warped = arr[y_src, x_src]
            # Subtle lighting modulation matching paper wave
            shade = 1.0 - 0.05 * np.sin(freq * xs + phase)[None, :, None]
            return Image.fromarray(np.clip(warped * shade, 0, 255).astype(np.uint8))

        # Diagonal screen Moire + slight cool monitor tint
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = self.rng.uniform(0.25, 1.35)
        freq = self.rng.uniform(0.22, 0.45)
        amp = self.rng.uniform(5.0, 12.0)
        wave = amp * np.sin(freq * (xx * math.cos(angle) + yy * math.sin(angle)))
        cool = np.array([0.96, 0.99, 1.04], dtype=np.float32)[None, None, :]
        out = arr * cool + wave[:, :, None]
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def augment(self, img: Image.Image, allow_hard_rotation: bool = True) -> tuple[Image.Image, dict]:
        """Augment a clean document image and return (augmented_img, metadata)."""
        out = img.convert("RGB")
        applied: list[str] = []
        rotation_deg = 0

        if self.use_augraphy_if_available and self.rng.random() < 0.35:
            aug = _apply_optional_augraphy(out)
            if aug is not None:
                out = aug
                applied.append("augraphy")

        # Subtle warm paper tint / thermal ink fade
        if self.rng.random() < 0.45:
            tint = np.array(
                [self.rng.uniform(0.95, 1.02), self.rng.uniform(0.94, 1.0), self.rng.uniform(0.88, 0.99)],
                dtype=np.float32,
            )
            arr = np.clip(np.array(out, dtype=np.float32) * tint, 0, 255).astype(np.uint8)
            out = Image.fromarray(arr)
            applied.append("paper_tint")

        if self.rng.random() < 0.4:
            out = self._add_lighting_gradient(out)
            applied.append("lighting")

        if self.rng.random() < 0.28:
            out = self._add_stamp(out)
            applied.append("stamp")

        if self.rng.random() < 0.26:
            out = self._add_blue_signature(out)
            applied.append("blue_signature")

        if self.rng.random() < 0.22:
            out = self._add_fold_crease(out)
            applied.append("crease")

        # Contrast / brightness jitter (simulating thermal fade or phone capture)
        if self.rng.random() < 0.45:
            out = ImageEnhance.Contrast(out).enhance(self.rng.uniform(0.75, 1.18))
            out = ImageEnhance.Brightness(out).enhance(self.rng.uniform(0.92, 1.08))
            applied.append("tone")

        # 3D perspective camera warp on desk background (BTC golden_02 style)
        if self.rng.random() < 0.25:
            out = self._add_perspective_desk(out)
            applied.append("perspective_desk")
        else:
            # Mild camera skew +-3 deg
            if self.rng.random() < 0.35:
                angle = self.rng.uniform(-3.0, 3.0)
                if abs(angle) > 0.4:
                    out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(245, 245, 245))
                    applied.append("skew")

            # Desk/scanner margin
            if self.rng.random() < 0.3:
                out = self._add_paper_margin(out)
                applied.append("margin")

        # Multi-scale downscale stress (25%)
        if self.rng.random() < 0.25:
            scale = self.rng.uniform(0.62, 0.85)
            nw, nh = max(120, int(out.width * scale)), max(80, int(out.height * scale))
            out = out.resize((nw, nh), Image.Resampling.BILINEAR)
            applied.append("downscale")

        # Mild blur & Gaussian noise
        if self.rng.random() < 0.25:
            out = out.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.4, 0.9)))
            applied.append("blur")

        if self.rng.random() < 0.35:
            sigma = self.rng.uniform(2.5, 7.5)
            arr = np.array(out, dtype=np.float32) + self.np_rng.normal(0.0, sigma, size=(out.height, out.width, 3))
            out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            applied.append("noise")

        # Hard 90/180/270 rotation recommended by BTC notebook
        if allow_hard_rotation and self.rng.random() < self.rotation_prob:
            rotation_deg = self.rng.choice([90, 180, 270])
            out = out.rotate(-rotation_deg, expand=True)
            applied.append(f"rot_{rotation_deg}")

        # JPEG compression artifacts
        if self.rng.random() < 0.65:
            q = self.rng.randint(52, 88)
            buf = io.BytesIO()
            out.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            out = Image.open(buf).convert("RGB")
            applied.append(f"jpeg_{q}")

        return out, {"applied": applied, "rotation_deg": rotation_deg}

    def augment_hard(
        self,
        img: Image.Image,
        allow_hard_rotation: bool = True,
        rot_180_bias: bool = True,
    ) -> tuple[Image.Image, dict]:
        """Apply Real5 physical degradations (glare, shadow, blur, low-res, warp/moire) + rotations."""
        out = img.convert("RGB")
        applied: list[str] = []
        rotation_deg = 0

        if self.use_augraphy_if_available and self.rng.random() < 0.35:
            aug = _apply_optional_augraphy(out)
            if aug is not None:
                out = aug
                applied.append("augraphy")

        if self.rng.random() < 0.30:
            out = self._add_stamp(out)
            applied.append("stamp")
        if self.rng.random() < 0.25:
            out = self._add_blue_signature(out)
            applied.append("blue_signature")

        # Handheld geometric perspective / stronger skew (-7..+7 deg)
        if self.rng.random() < 0.35:
            out = self._add_perspective_desk(out)
            applied.append("perspective_desk")
        elif self.rng.random() < 0.45:
            angle = self.rng.uniform(-7.0, 7.0)
            if abs(angle) > 0.6:
                out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(240, 240, 240))
                applied.append("handheld_skew")

        # Compose 2 to 4 Real5 degradations realistically
        degradations = [
            ("glare_flash", self._add_glare_flash),
            ("shadow_cast", self._add_shadow_cast),
            ("motion_or_defocus_blur", self._add_motion_or_defocus_blur),
            ("severe_lowres", self._add_severe_lowres),
            ("page_warp_or_moire", self._add_page_warp_or_moire),
        ]
        k = self.rng.randint(2, 4)
        for name, fn in self.rng.sample(degradations, k=k):
            out = fn(out)
            applied.append(name)

        rot_prob = max(0.28, self.rotation_prob) if rot_180_bias else self.rotation_prob
        if allow_hard_rotation and self.rng.random() < rot_prob:
            pool = [180, 180, 90, 270] if rot_180_bias else [90, 180, 270]
            rotation_deg = self.rng.choice(pool)
            out = out.rotate(-rotation_deg, expand=True)
            applied.append(f"rot_{rotation_deg}")

        return out, {"applied": applied, "rotation_deg": rotation_deg}
