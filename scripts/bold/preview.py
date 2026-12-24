"""Build offline multi-person review sheets and paired original/annotated images."""
import argparse
import hashlib
import html
import json
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


BG, PANEL, TEXT, MUTED = "#10171f", "#18222c", "#f6f8fa", "#bbcad7"
PERSON, FACE, INK = "#28f2da", "#ffb839", "#081722"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
TILE = (640, 376)


def font(size, bold=True):
    return ImageFont.truetype(FONT + ("-Bold" if bold else "") + ".ttf", size)


def groups_from(root):
    groups = defaultdict(list)
    for split in ("train", "val", "test"):
        with (root / "annotations" / f"{split}.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                if r["people_in_image"] > 1:
                    groups[r["image_id"]].append(r)
    return [g for g in groups.values() if all(p["valid_person"] for p in g)]


def bucket(group):
    count = sum(r["face_reliable"] for r in group)
    if count == len(group):
        return "pair" if count == 2 else "crowd"
    if not count:
        return "off"
    return "mixed" if len(group) == 2 else "partial"


def select(groups, seed):
    # Fixed hash sample within face coverage strata. Prefer different movies.
    by_type = defaultdict(list)
    for g in groups:
        by_type[bucket(g)].append(g)
    for values in by_type.values():
        values.sort(key=lambda g: hashlib.sha256((seed + g[0]["image_id"]).encode()).digest())
    chosen, movies = [], set()
    for j, name in enumerate(["pair", "crowd", "mixed", "partial", "pair", "mixed",
                              "partial", "off", "pair", "crowd", "mixed", "off",
                              "pair", "crowd", "pair", "partial", "mixed", "partial",
                              "mixed", "off", "crowd", "mixed", "partial", "off"]):
        pool = by_type[name]
        if pool:
            order = ("train", "val", "test")
            g = min(pool, key=lambda g: (g[0]["movie_id"] in movies,
                                         g[0]["split"] != order[j % 3]))
            pool.remove(g)
            movies.add(g[0]["movie_id"])
            chosen.append(g)
    return chosen


def overlap(a, b):
    return (max(0, min(a[2], b[2])-max(a[0], b[0]))
            * max(0, min(a[3], b[3])-max(a[1], b[1])))


def overlay(image, group):
    scale = min(TILE[0] / image.width, TILE[1] / image.height)
    width, height = int(round(image.width*scale)), int(round(image.height*scale))
    result = image.resize((width, height), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(result)
    tags = []
    protect = []
    for kind, color, field in [("P", PERSON, "body_bbox"), ("F", FACE, "face_bbox")]:
        for p in group:
            if kind == "F" and not p["face_reliable"]:
                continue
            a, b, c, e = [round(x*scale) for x in p[field]]
            c, e = max(a, c-1), max(b, e-1)
            box = (a, b, c, e)
            d.rectangle(box, outline=INK, width=4)
            d.rectangle((a+1, b+1, max(a+1, c-1), max(b+1, e-1)), outline=color, width=2)
            if kind == "F":
                protect.append(box)
            tags.append((box, kind + str(p["person_id"]), color))
    face_font = font(14)
    used = []
    for (a, b, c, e), tag, color in reversed(tags):
        w, h = int(d.textlength(tag, font=face_font))+12, 21
        if tag[0] == "F":
            corners = [(a, b-h), (c+1, b), (a-w, b), (a, e+1), (c-w, b-h)]
        else:
            corners = [(a, e-h), (c-w, e-h), (a, b), (c-w, b), (a, e+1)]
        options = []
        for x, y in corners:
            x = min(max(x, 0), width-w)
            y = min(max(y, 0), height-h)
            options.append((x, y, x+w, y+h))
        rect = min(options, key=lambda rect: sum(overlap(rect, q) for q in protect + used))
        used.append(rect)
        d.rounded_rectangle(rect, radius=3, fill=color)
        x, y = rect[:2]
        d.text((x+w/2, y+h/2), tag, font=face_font, anchor="mm", fill=INK)
    return result


def identity(group):
    p = group[0]
    path = Path(p["clip"])
    return f"{path.parent.stem} / {path.stem}   ·   frame {p['frame_index']}"


def sheet(entries, page, out):
    margin, gap, head, bar = 22, 16, 64, 46
    w, h = TILE
    panel_h = h+bar
    canvas = Image.new("RGB", (2*w+margin*2+gap, 2*panel_h+gap+head+margin), BG)
    d = ImageDraw.Draw(canvas)
    d.text((margin, 30), "BoLD   /   Multi-person frames", font=font(23), anchor="lm", fill=TEXT)
    for x, label, color in [(790, "Person", PERSON), (936, "Face (enabled)", FACE)]:
        d.rectangle([x, 24, x+15, 38], outline=color, width=3)
        d.text((x+25, 31), label, font=font(17), anchor="lm", fill=TEXT)
    d.text((canvas.width-margin, 31), f"{page:02d}", font=font(18), anchor="rm", fill=MUTED)
    for j, (num, group, img) in enumerate(entries):
        x, y = margin+(j%2)*(w+gap), head+(j//2)*(panel_h+gap)
        d.rectangle((x, y, x+w-1, y+panel_h-1), fill=PANEL)
        canvas.paste(img, (x+(w-img.width)//2, y+(h-img.height)//2))
        line = y+h+bar//2
        tag = group[0]["split"].upper()
        d.text((x+13, line), f"{num:02d}   {tag}", font=font(16), anchor="lm", fill=TEXT)
        d.text((x+125, line), identity(group), font=font(15, False), anchor="lm", fill=MUTED)
        n = sum(r["face_reliable"] for r in group)
        d.text((x+w-14, line), f"{n}/{len(group)} faces", font=font(16),
               anchor="rm", fill=FACE if n else MUTED)
    canvas.save(out / f"sheet_{page:02d}.jpg", quality=96, subsampling=0)


def reason(p):
    if p["face_reliable"]:
        return f'已启用，检测分数 {p["face_detection_score"]:.2f}'
    if p["ambiguous_match"]:
        return "匹配有歧义"
    if not p["valid_face"]:
        return "无合适匹配"
    if p["face_short_side"] < 24:
        return f'脸太小，短边 {p["face_short_side"]:.1f} px'
    return f'分数偏低，检测分数 {p["face_detection_score"]:.2f}'


def make_card(num, group, stem):
    states = "".join(f'<li>P{p["person_id"]}　{reason(p)}</li>' for p in group)
    title = html.escape(identity(group))
    return f"""<article><h2>{num:02d}　{group[0]['split'].upper()}　{title}</h2>
    <a href="{stem}_boxes.png"><img alt="{title}" src="{stem}_boxes.png"></a>
    <ul>{states}</ul><a href="{stem}_raw.jpg">查看原图</a>　<a href="{stem}_boxes.png">查看框图</a>
    </article>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", default="1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    chosen = select(groups_from(args.root), args.seed)
    entries, cards = [], []
    for num, group in enumerate(chosen, 1):
        src = args.root / group[0]["image_path"]
        stem = f"sample_{num:02d}"
        shutil.copyfile(src, args.out / f"{stem}_raw.jpg")
        with Image.open(src) as image:
            annotated = overlay(image.convert("RGB"), group)
        annotated.save(args.out / f"{stem}_boxes.png")
        entries.append((num, group, annotated))
        cards.append(make_card(num, group, stem))
    for j in range(0, len(entries), 4):
        sheet(entries[j:j+4], j//4+1, args.out)
    (args.out / "samples.json").write_text(json.dumps(chosen, indent=2) + "\n")
    (args.out / "index.html").write_text("""<!doctype html><html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BoLD 多人单帧复核</title><style>
body{font:16px/1.65 system-ui;background:#10171f;color:#edfafc;max-width:1370px;margin:3vw auto;padding:0 18px}
h1{font-size:26px} h2{font-size:16px;margin:0 0 12px} main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(490px,100%),1fr));gap:18px}
article{padding:18px;background:#18222c;border-radius:10px} img{width:100%;height:clamp(210px,29vw,376px);object-fit:contain}
a,b{color:#28f2da} strong{color:#ffb839} p,li{color:#ccdae4} ul{list-style:none;padding:0} button{cursor:pointer;background:#d9f6f3;color:#10171f;font:inherit;padding:6px 15px;border:0;border-radius:6px;margin-bottom:16px}
</style><h1>BoLD　/　多人单帧复核</h1>
<p><b>P 为标注人物的骨架推算框</b>，<strong>F 为启用的人脸检测框</strong>。同图编号相同表示同一人。未画 F 的人物保留 Full 和 Person。编号只在片段内有效。帧号从 0 开始。</p>
<p>按人数和人脸可用性分层抽样，各组比例不代表总体。可切换全部原图与框图，或点开任意一张单独查看。</p>
<button onclick="toggleImages(this)">切换到原图</button><main>""" + "".join(cards) + r"""
</main><script>
let original=false;
function toggleImages(btn){
 original=!original;
 document.querySelectorAll('img').forEach(img=>{
   img.src=img.src.replace(/(_raw\.jpg|_boxes\.png)$/,original?'_raw.jpg':'_boxes.png');
   img.parentElement.href=img.src;
 });
 btn.textContent=original?'切换到框图':'切换到原图';
}
</script></html>""", encoding="utf-8")
    print(f"Wrote {len(entries)} examples to {args.out}")


if __name__ == "__main__":
    main()
