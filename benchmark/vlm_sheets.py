import cv2; cv2.setNumThreads(1)
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import vlm, cordbig
from field import files
from PIL import ImageOps
O = json.load(open("results_v59_rows.json", encoding="utf-8")); C = {}
def pic(s, i):
    if s == "srd": return ImageOps.exif_transpose(Image.open(files("srd")[i])).convert("RGB")
    if s == "cord800":
        lo = i // 20 * 20
        if lo not in C: C[lo] = [x[0] for x in cordbig.chunk(lo)]
        return Image.fromarray(C[lo][i - lo])
F = ImageFont.truetype("arial.ttf", 13)
def sheet(name, L):
    W = Image.new("RGB", (len(L) * 330, 760), "white"); d = ImageDraw.Draw(W)
    for k, (s, i, n) in enumerate(L):
        im = pic(s, i); im.thumbnail((320, 520)); W.paste(im, (k * 330, 0)); t = O[s][i][2][n]; txt = f"{s} {i} {n}\n" + "\n".join(x[:46] for x in t[:13]); d.text((k * 330 + 2, 526), txt, fill="black", font=F)
    W.save(name)
sheet("v59_eye1.png", [("cord800", i, "spot") for i in (4, 8, 41, 176, 348)])
sheet("v59_eye2.png", [("cord800", 691, "spot"), ("cord800", 406, "spot"), ("cord800", 706, "spot"), ("cord800", 500, "spot"), ("srd", 114, "spot")])
sheet("v59_eye3.png", [("cord800", 25, vlm.OURS), ("cord800", 472, vlm.OURS), ("srd", 184, vlm.OURS), ("cord800", 286, vlm.SMALL), ("srd", 142, vlm.SMALL)])
sheet("v59_eye4.png", [("cord800", i, "spot") for i in (28, 30, 56, 66, 73)])
pic("cord800", 4).save("v59_c4.png"); print("SHEETS")
