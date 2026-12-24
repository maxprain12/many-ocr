"""What a user can throw at the installed package. Needs only the package: python tests/test_package.py   (or pytest)"""
import io, json, os, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rapidfuzz.distance import Levenshtein as Lv

import many_ocr

TEXT = ["Mesa 12", "2 Agua mineral 3,00", "Total 1.234,56 €", "Tarjeta 1.234,56", "Gracias por su compra"]


def ticket(size=34):
    im = Image.new("RGB", (620, 420), (245, 245, 240)); d = ImageDraw.Draw(im); f = ImageFont.load_default(size)
    for i, t in enumerate(TEXT): d.text((40, 40 + 70 * i), t, font=f, fill=(20, 20, 20))
    return im


def ok(p): return Lv.normalized_similarity(p.text, "\n".join(TEXT)) > .9                          # a smoke test: how well it reads is measured by field.py


def test_reads_both_modes():
    for m in ("fast", "accurate"): p = many_ocr.read(ticket(), m); assert ok(p), p.text


def test_kinds_of_picture():
    im = ticket()
    for v in (im.convert("L"), im.convert("RGBA"), im.convert("P"), im.convert("CMYK"), im.convert("1", dither=Image.Dither.NONE), np.asarray(im), np.asarray(im.convert("L"))): p = many_ocr.read(v); assert len(p.lines) >= 4, (getattr(v, "mode", "array"), p.text)
    b = io.BytesIO(); im.save(b, "WEBP"); b.seek(0); assert ok(many_ocr.read(b))


def test_sixteen_bits():
    a = np.asarray(ticket().convert("L")).astype(np.uint16) * 257; b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); b.seek(0); p = many_ocr.read(b); assert ok(p), p.text


def test_turned_and_boxes():
    a = np.asarray(ticket()); ref = many_ocr.read(a).lines[0].box
    for k in range(4):
        b = np.ascontiguousarray(np.rot90(a, k)); p = many_ocr.read(b); assert ok(p), (k, p.turned, p.text); assert p.turned == (360 - 90 * k) % 360; q = np.array([l.box for l in p.lines]); H, W = b.shape[:2]; assert q.min() > -5 and q[..., 0].max() < W + 5 and q[..., 1].max() < H + 5
    assert np.array(ref).shape == (4, 2)


def test_exif():
    im = ticket().rotate(90, expand=True); e = Image.Exif(); e[274] = 6; b = io.BytesIO(); im.save(b, "JPEG", exif=e, quality=95); b.seek(0); p = many_ocr.read(b); assert ok(p) and p.turned == 0, (p.turned, p.text)


def test_nothing_to_read():
    n = np.random.default_rng(0)
    for a in (np.full((400, 300), 255, np.uint8), np.zeros((400, 300), np.uint8), np.full((1, 1), 9, np.uint8), np.full((5, 3000), 200, np.uint8), n.integers(0, 255, (300, 300), np.uint8)): many_ocr.read(a).to_dict()
    assert many_ocr.read(np.full((400, 300), 255, np.uint8)).text == ""


def test_huge_and_same_twice():
    im = ticket().resize((4960, 3360)); a, b = many_ocr.read(im), many_ocr.read(im); assert ok(a), a.text; assert a.to_dict() == b.to_dict()


def test_decimals():
    from many_ocr.engine import decimals as d
    a = ["1,20", "3,40", "Total 1.234,56 €", "7.90", "8,00"]; assert d(a) == ["1,20", "3,40", "Total 1.234,56 €", "7,90", "8,00"]; assert d(["1,20", "7.90"]) == ["1,20", "7.90"]
    assert d(["12.05.2026", "10:30", "21.00%", "1.500", "4.95"], ",") == ["12.05.2026", "10:30", "21.00%", "1.500", "4,95"]; assert d(["1.234,56"], ".") == ["1,234.56"]


def test_command_line():
    run = lambda *a: subprocess.run([sys.executable, "-m", "many_ocr", *map(str, a)], capture_output=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    with tempfile.TemporaryDirectory() as t:
        t = Path(t) / "mis tiques ñ"; t.mkdir(); ticket().save(t / "café 1.png"); ticket().save(t / "b.jpg"); (t / "rota.jpg").write_bytes(b"not a picture"); (t / "nota.txt").write_text("x")
        r = run(t / "café 1.png"); assert r.returncode == 0 and "1.234,56" in r.stdout, r
        r = run(t / "café 1.png", "--json", "--accurate"); assert json.loads(r.stdout)["lines"][0]["text"]
        r = run(t, "--json"); assert r.returncode == 1 and len(json.loads(r.stdout)) == 2 and "rota.jpg" in r.stderr, r       # the broken one is reported, the rest is read
        r = run(t, "--out", t / "o", "--draw", t / "d"); assert (t / "o/b.txt").exists() and (t / "d/b.png").exists()
        r = run(t / "no.jpg"); assert r.returncode == 1 and "Traceback" not in r.stderr, r


if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try: f(); print("ok  ", n, flush=True)
            except Exception as e: bad += 1; print("FAIL", n, type(e).__name__, str(e)[:400], flush=True)
    print("PKGDONE failures:", bad); sys.exit(bool(bad))
