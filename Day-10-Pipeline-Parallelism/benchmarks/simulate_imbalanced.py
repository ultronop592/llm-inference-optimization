"""Reproduce Day 10 balanced vs. imbalanced 1D pipeline parallelism schedules."""
import csv
import os
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)


def run_schedule(stage_times, num_microbatches=4):
    num_stages = len(stage_times)
    schedule = {}
    stage_available = [0] * num_stages
    batch_ready = [0] * num_microbatches

    for batch in range(num_microbatches):
        for stage in range(num_stages):
            start = max(stage_available[stage], batch_ready[batch])
            end = start + stage_times[stage]
            schedule[(stage, batch)] = (start, end)
            stage_available[stage] = end
            batch_ready[batch] = end

    total_time = max(end for _, end in schedule.values())
    metrics = []
    for stage in range(num_stages):
        busy = sum(end - start for (s, _), (start, end) in schedule.items() if s == stage)
        idle = total_time - busy
        util = round((busy / total_time) * 100, 2)
        metrics.append({
            "stage": f"GPU {stage}",
            "stage_time_ms": stage_times[stage],
            "busy_time_ms": busy,
            "idle_time_ms": idle,
            "total_time_ms": total_time,
            "utilization_pct": util,
        })
    return schedule, total_time, metrics


def get_font(size, bold=False):
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_centered(draw, x, y, text, font, fill=(30, 41, 59)):
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text((x - (bb[2] - bb[0]) / 2, y - (bb[3] - bb[1]) / 2), text, font=font, fill=fill)


def draw_gantt(schedule, stage_times, total_time, title, out_path):
    f_title = get_font(26, bold=True)
    f_sub = get_font(16)
    f_lbl = get_font(15, bold=True)
    f_tick = get_font(13)

    img = Image.new("RGB", (1300, 500), (255, 255, 255))
    d = ImageDraw.Draw(img)
    draw_centered(d, 650, 32, title, f_title)
    draw_centered(
        d, 650, 62,
        f"Stage Times: {stage_times} ms | Total Pipeline Time: {total_time} ms | 4 Micro-batches",
        f_sub, (100, 116, 139)
    )

    px0, py0, px1, py1 = 120, 105, 1240, 410
    n_stages = len(stage_times)
    row_h = (py1 - py0) / n_stages
    colors = [(37, 99, 235), (13, 148, 136), (234, 88, 12), (100, 116, 139)]

    # X grid
    step = 10 if total_time <= 80 else 20
    for t in range(0, total_time + 1, step):
        gx = px0 + (t / total_time) * (px1 - px0)
        d.line([(gx, py0), (gx, py1)], fill=(226, 232, 240), width=1)
        draw_centered(d, gx, py1 + 20, f"{t}", f_tick, (100, 116, 139))
    draw_centered(d, (px0 + px1) / 2, py1 + 48, "Execution Time (ms)", f_lbl, (30, 41, 59))

    for s in range(n_stages):
        cy = py0 + row_h * (s + 0.5)
        d.text((30, cy - 10), f"GPU {s}", font=f_lbl, fill=(30, 41, 59))
        for b in range(4):
            start, end = schedule[(s, b)]
            bx0 = px0 + (start / total_time) * (px1 - px0)
            bx1 = px0 + (end / total_time) * (px1 - px0)
            bh = row_h * 0.58
            d.rounded_rectangle([bx0 + 1, cy - bh / 2, bx1 - 1, cy + bh / 2], radius=5, fill=colors[b])
            draw_centered(d, (bx0 + bx1) / 2, cy, f"MB{b+1}", f_lbl, (255, 255, 255))

    d.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)
    d.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)
    img.save(out_path)


def draw_util_comparison(bal_metrics, imb_metrics, out_path):
    f_title = get_font(26, bold=True)
    f_sub = get_font(16)
    f_lbl = get_font(15)
    f_val = get_font(14, bold=True)

    img = Image.new("RGB", (1300, 560), (255, 255, 255))
    d = ImageDraw.Draw(img)
    draw_centered(d, 650, 32, "Day 10: GPU Utilization — Balanced vs. Imbalanced Pipeline", f_title)
    draw_centered(d, 650, 62, "Bottleneck at GPU 2 (25 ms) increases total time from 70 ms to 130 ms (+85.7%) and widens pipeline bubbles", f_sub, (100, 116, 139))

    px0, py0, px1, py1 = 100, 120, 1240, 455
    for i in range(6):
        val = i * 20
        gy = py1 - (val / 100) * (py1 - py0)
        d.line([(px0, gy), (px1, gy)], fill=(226, 232, 240), width=1)
        bb = d.textbbox((0, 0), f"{val}%", font=f_lbl)
        d.text((px0 - 12 - (bb[2] - bb[0]), gy - 9), f"{val}%", font=f_lbl, fill=(100, 116, 139))
    d.line([(px0, py0), (px0, py1)], fill=(148, 163, 184), width=2)
    d.line([(px0, py1), (px1, py1)], fill=(148, 163, 184), width=2)

    gw = (px1 - px0) / 4
    bw = gw * 0.28
    gap = 12
    for i in range(4):
        gx = px0 + gw * (i + 0.5)
        draw_centered(d, gx, py1 + 22, f"GPU {i}", f_lbl)
        for si, (val, col) in enumerate([
            (bal_metrics[i]["utilization_pct"], (13, 148, 136)),
            (imb_metrics[i]["utilization_pct"], (234, 88, 12)),
        ]):
            bx0 = gx - (bw * 2 + gap) / 2 + si * (bw + gap)
            bx1 = bx0 + bw
            by0 = py1 - (val / 100) * (py1 - py0)
            d.rounded_rectangle([bx0, by0, bx1, py1], radius=5, fill=col)
            draw_centered(d, (bx0 + bx1) / 2, by0 - 16, f"{val:.2f}%", f_val)

    ly = 520
    items = [("Balanced [10, 10, 10, 10] — Total: 70 ms", (13, 148, 136)), ("Imbalanced [10, 10, 25, 10] — Total: 130 ms", (234, 88, 12))]
    tw = sum(24 + d.textbbox((0, 0), t, font=f_lbl)[2] + 36 for t, _ in items) - 36
    lx = 650 - tw / 2
    for t, c in items:
        d.rectangle([lx, ly - 7, lx + 14, ly + 7], fill=c)
        d.text((lx + 20, ly - 10), t, font=f_lbl, fill=(30, 41, 59))
        lx += 24 + d.textbbox((0, 0), t, font=f_lbl)[2] + 36

    img.save(out_path)


if __name__ == "__main__":
    bal_sched, bal_total, bal_metrics = run_schedule([10, 10, 10, 10])
    imb_sched, imb_total, imb_metrics = run_schedule([10, 10, 25, 10])

    csv_path = os.path.join(OUT_DIR, "pipeline_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scenario", "stage", "stage_time_ms", "busy_time_ms", "idle_time_ms", "total_time_ms", "utilization_pct"],
        )
        writer.writeheader()
        for row in bal_metrics:
            writer.writerow({"scenario": "balanced", **row})
        for row in imb_metrics:
            writer.writerow({"scenario": "imbalanced", **row})

    draw_gantt(
        imb_sched, [10, 10, 25, 10], imb_total,
        "Day 10: Imbalanced Pipeline Parallelism Schedule (Stage 2 Bottleneck)",
        os.path.join(IMG_DIR, "pipeline_gantt_imbalanced.png"),
    )
    draw_util_comparison(
        bal_metrics, imb_metrics,
        os.path.join(IMG_DIR, "pipeline_utilization_comparison.png"),
    )

    print(f"Balanced total: {bal_total} ms")
    for m in bal_metrics:
        print("  ", m)
    print(f"Imbalanced total: {imb_total} ms")
    for m in imb_metrics:
        print("  ", m)
