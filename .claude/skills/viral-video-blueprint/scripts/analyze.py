#!/usr/bin/env python3
"""
viral-video-blueprint / analyze.py

영상 1개를 0.1초(10fps) 격자로 쪼개서 편집 요소를 수치로 뽑는다.
필요: ffmpeg, ffprobe, numpy, Pillow  (GPU/딥러닝 불필요)

사용법:
    python3 analyze.py <video.mp4> <out_dir> [--subs subs.vtt|srt]

출력 (out_dir):
    timeline.csv      0.1초 단위 타임라인 (컷/줌/흔들림/플래시/모션/음량/효과음 후보/자막변화)
    events.json       감지된 이벤트 목록 (cut, zoom_in, zoom_out, shake, flash, sfx, silence ...)
    metrics.json      요약 지표 (컷 간격, 훅 구간 밀도, 효과음-컷 싱크율 등)
    report.md         사람이 읽는 요약 + 0.1초 이벤트 테이블
    sheet_XX.jpg      컷 지점 키프레임 컨택트시트 (Claude가 Read로 직접 보고 질적 분석)
    hook_0-3s.jpg     첫 3초를 0.1초 간격 30프레임으로 펼친 시트
"""
import argparse, json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

STEP = 0.1          # 분석 격자 (초)
FPS = int(round(1 / STEP))
W, H = 72, 128      # 분석용 축소 해상도 (세로 9:16 기준, 가로 영상이면 자동 교체)


# ---------------------------------------------------------------- utils
def run(cmd, binary=False):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{r.stderr.decode(errors='ignore')[-800:]}")
    return r.stdout if binary else r.stdout.decode()


def probe(path):
    j = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json",
                        "-show_streams", "-show_format", path]))
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    return {
        "duration": float(j["format"]["duration"]),
        "width": int(v["width"]), "height": int(v["height"]),
        "fps": float(num) / float(den) if float(den) else 0,
        "has_audio": a is not None,
    }


def ts(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


# ---------------------------------------------------------------- video
def load_frames(path, w, h):
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-vf",
               f"fps={FPS},scale={w}:{h}:flags=area,format=gray",
               "-f", "rawvideo", "-"], binary=True)
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], np.uint8).reshape(n, h, w).astype(np.float32)


def scale_about_center(img, s):
    """img를 중심 기준 s배 확대(s>1)/축소(s<1)한 결과 (bilinear)."""
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = (h - 1) / 2, (w - 1) / 2
    sy = cy + (yy - cy) / s
    sx = cx + (xx - cx) / s
    sy = np.clip(sy, 0, h - 1.001); sx = np.clip(sx, 0, w - 1.001)
    y0 = sy.astype(int); x0 = sx.astype(int); fy = sy - y0; fx = sx - x0
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


SCALES = [0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03, 1.05, 1.07, 1.10]


def best_scale(a, b):
    """a를 몇 배 키우면 b와 가장 비슷한가 → >1 이면 줌인."""
    h, w = a.shape
    m = (slice(int(h * .15), int(h * .85)), slice(int(w * .15), int(w * .85)))
    errs = [np.mean(np.abs(scale_about_center(a, s)[m] - b[m])) for s in SCALES]
    i = int(np.argmin(errs))
    base = errs[SCALES.index(1.0)]
    gain = (base - errs[i]) / (base + 1e-6)
    return SCALES[i], gain


def phase_shift(a, b):
    """두 프레임 사이 평행이동(px) - 흔들림/팬 감지."""
    A = np.fft.fft2(a - a.mean()); B = np.fft.fft2(b - b.mean())
    R = A * np.conj(B); R /= np.abs(R) + 1e-6
    r = np.abs(np.fft.ifft2(R))
    y, x = np.unravel_index(np.argmax(r), r.shape)
    h, w = a.shape
    if y > h // 2: y -= h
    if x > w // 2: x -= w
    return float(x), float(y)


def hist_diff(a, b):
    ha, _ = np.histogram(a, 32, (0, 255)); hb, _ = np.histogram(b, 32, (0, 255))
    ha = ha / ha.sum(); hb = hb / hb.sum()
    return float(0.5 * np.abs(ha - hb).sum())


def edge_density(img):
    gx = np.abs(np.diff(img, axis=1)).mean(); gy = np.abs(np.diff(img, axis=0)).mean()
    return gx + gy


# ---------------------------------------------------------------- audio
def load_audio(path, sr=16000):
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr),
               "-f", "s16le", "-"], binary=True)
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0, sr


def audio_features(y, sr, n_steps):
    hop = int(sr * STEP)
    win = 1024
    rms_db, flux, centroid, low_ratio = [], [], [], []
    prev = None
    freqs = np.fft.rfftfreq(win, 1 / sr)
    for i in range(n_steps):
        seg = y[i * hop:(i + 1) * hop]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        rms = np.sqrt(np.mean(seg ** 2) + 1e-12)
        rms_db.append(20 * math.log10(rms + 1e-9))
        # 0.1초 안의 여러 짧은 창 → 최대 스펙트럴 플럭스 (타격음/효과음 시작)
        f_max, cen, lr = 0.0, 0.0, 0.0
        for j in range(0, len(seg) - win + 1, win // 2):
            sp = np.abs(np.fft.rfft(seg[j:j + win] * np.hanning(win)))
            if prev is not None:
                f_max = max(f_max, float(np.sum(np.maximum(sp - prev, 0))))
            prev = sp
            tot = sp.sum() + 1e-9
            cen = max(cen, float((sp * freqs).sum() / tot))
            lr = max(lr, float(sp[freqs < 200].sum() / tot))
        flux.append(f_max); centroid.append(cen); low_ratio.append(lr)
    return np.array(rms_db), np.array(flux), np.array(centroid), np.array(low_ratio)


def sfx_label(cen, low):
    if low > 0.45: return "boom/bass-hit (저음 타격)"
    if cen > 4500: return "ding/pop/click (고음 포인트)"
    if cen > 2500: return "whoosh/swish (전환음)"
    return "voice-accent/punch (중음 강조)"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--subs", help="자막 파일(vtt/srt) - 있으면 말 속도/자막 타이밍 분석")
    ap.add_argument("--cut-thresh", type=float, default=0.30)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    info = probe(args.video)
    vertical = info["height"] >= info["width"]
    w, h = (W, H) if vertical else (H, W)
    print(f"[info] {info}")

    fr = load_frames(args.video, w, h)
    n = len(fr)
    t = np.arange(n) * STEP

    # ---- 프레임 간 지표
    diff = np.zeros(n); hd = np.zeros(n); zoom = np.ones(n); zgain = np.zeros(n)
    shift = np.zeros(n); luma = fr.mean(axis=(1, 2)); edges = np.zeros(n)
    cap_band = np.zeros(n)  # 화면 중앙~하단 텍스트 영역 변화
    for i in range(n):
        edges[i] = edge_density(fr[i])
        if i == 0: continue
        a, b = fr[i - 1], fr[i]
        diff[i] = np.mean(np.abs(a - b)) / 255
        hd[i] = hist_diff(a, b)
        band = slice(int(h * .55), int(h * .85))
        cap_band[i] = np.mean(np.abs(edge_density(a[band]) - edge_density(b[band])))
        if hd[i] < args.cut_thresh:
            zoom[i], zgain[i] = best_scale(a, b)
            dx, dy = phase_shift(a, b)
            shift[i] = math.hypot(dx, dy)

    cut = (hd >= args.cut_thresh) | ((diff > 0.18) & (hd > 0.15))
    flash = np.r_[False, (luma[1:] - luma[:-1]) > 40]

    # ---- 오디오
    if info["has_audio"]:
        y, sr = load_audio(args.video)
        rms_db, flux, cen, low = audio_features(y, sr, n)
        fz = (flux - np.median(flux)) / (np.std(flux) + 1e-9)
        sfx = (fz > 2.5) & np.r_[True, fz[1:] > fz[:-1]]
        silence = rms_db < (np.median(rms_db) - 20)
    else:
        rms_db = flux = cen = low = fz = np.zeros(n); sfx = silence = np.zeros(n, bool)

    # ---- 이벤트
    events = []
    def add(i, kind, **kw):
        events.append({"t": round(float(t[i]), 1), "ts": ts(t[i]), "type": kind, **kw})

    for i in range(n):
        if cut[i]: add(i, "cut", strength=round(float(hd[i]), 2))
        if flash[i]: add(i, "flash", luma_jump=round(float(luma[i] - luma[i - 1]), 1))
        if not cut[i] and zgain[i] > 0.08 and zoom[i] != 1.0:
            add(i, "zoom_in" if zoom[i] > 1 else "zoom_out",
                scale_per_0_1s=zoom[i], punch=bool(abs(zoom[i] - 1) >= 0.05))
        if not cut[i] and shift[i] >= 3:
            add(i, "shake/pan", px=round(float(shift[i]), 1))
        if sfx[i]: add(i, "sfx_candidate", z=round(float(fz[i]), 1),
                       guess=sfx_label(cen[i], low[i]))
        if cap_band[i] > 1.5 and not cut[i]: add(i, "caption_change")
    # 묵음 구간(0.3초 이상)
    i = 0
    while i < n:
        if silence[i]:
            j = i
            while j < n and silence[j]: j += 1
            if (j - i) * STEP >= 0.3:
                add(i, "silence", dur=round((j - i) * STEP, 1))
            i = j
        else: i += 1
    events.sort(key=lambda e: e["t"])

    # ---- 요약 지표
    dur = info["duration"]
    cut_t = t[cut]
    shots = np.diff(np.r_[0, cut_t, dur]) if len(cut_t) else np.array([dur])
    def cnt(kind, a=0, b=1e9):
        return sum(1 for e in events if e["type"].startswith(kind) and a <= e["t"] < b)
    sfx_t = [e["t"] for e in events if e["type"] == "sfx_candidate"]
    vis_t = [e["t"] for e in events if e["type"] in ("cut", "zoom_in", "zoom_out", "flash")]
    synced = sum(1 for s in sfx_t if any(abs(s - v) <= 0.15 for v in vis_t))
    first_event = next((e for e in events if e["type"] in ("cut", "zoom_in", "flash", "sfx_candidate")), None)
    # 3초 이상 아무 시각 변화 없는 '죽은 구간'
    vis_all = sorted(set([0.0] + vis_t + [e["t"] for e in events if e["type"] == "caption_change"] + [dur]))
    dead = [(round(a, 1), round(b, 1)) for a, b in zip(vis_all, vis_all[1:]) if b - a >= 3.0]

    # 연속 줌 프레임을 하나의 '줌 구간'으로 묶기
    zsegs, cur = [], None
    for e in events:
        if e["type"] in ("zoom_in", "zoom_out"):
            if cur and cur["type"] == e["type"] and e["t"] - cur["end"] <= 0.21:
                cur["end"] = e["t"]; cur["total_scale"] *= e["scale_per_0_1s"]
            else:
                cur = {"type": e["type"], "start": e["t"], "end": e["t"], "total_scale": e["scale_per_0_1s"]}
                zsegs.append(cur)
    for z in zsegs:
        z["dur"] = round(z["end"] - z["start"] + STEP, 1); z["total_scale"] = round(z["total_scale"], 2)
        z["style"] = "punch(스냅 줌)" if z["dur"] <= 0.3 else "slow push(천천히 밀기)"

    metrics = {
        "video": info,
        "orientation": "vertical(9:16)" if vertical else "horizontal",
        "cuts_total": int(cut.sum()),
        "cuts_per_10s": round(cut.sum() / dur * 10, 2),
        "avg_shot_len_s": round(float(shots.mean()), 2),
        "median_shot_len_s": round(float(np.median(shots)), 2),
        "longest_shot_s": round(float(shots.max()), 2),
        "hook_0_3s": {k: cnt(k, 0, 3) for k in ("cut", "zoom", "sfx", "flash", "caption", "shake")},
        "body_events_per_10s": round(len([e for e in events if 3 <= e["t"] and e["type"] != "silence"]) / max(dur - 3, 1) * 10, 2),
        "zoom_segments": zsegs,
        "punch_zooms(>=5%/0.1s)": sum(1 for e in events if e.get("punch")),
        "sfx_candidates": len(sfx_t),
        "sfx_sync_rate(±0.15s with visual)": round(synced / len(sfx_t), 2) if sfx_t else None,
        "silences>=0.3s": cnt("silence"),
        "first_stimulus_at_s": first_event["t"] if first_event else None,
        "dead_zones>=3s": dead,
        "loudness_mean_db": round(float(np.mean(rms_db)), 1),
        "loudness_last10pct_vs_mean_db": round(float(np.mean(rms_db[int(n * .9):]) - np.mean(rms_db)), 1),
        "brightness_mean": round(float(luma.mean()), 1),
        "visual_complexity_mean": round(float(edges.mean()), 2),
    }

    # ---- 자막(선택)
    if args.subs and os.path.exists(args.subs):
        metrics["speech"] = analyze_subs(args.subs, dur)

    # ---- 저장
    with open(os.path.join(args.out, "timeline.csv"), "w") as f:
        f.write("t,cut,hist_diff,frame_diff,zoom_scale,zoom_gain,shift_px,luma,flash,caption_delta,rms_db,flux_z,sfx\n")
        for i in range(n):
            f.write(f"{t[i]:.1f},{int(cut[i])},{hd[i]:.3f},{diff[i]:.3f},{zoom[i]:.2f},{zgain[i]:.2f},"
                    f"{shift[i]:.1f},{luma[i]:.1f},{int(flash[i])},{cap_band[i]:.2f},{rms_db[i]:.1f},"
                    f"{fz[i]:.2f},{int(sfx[i])}\n")
    json.dump(events, open(os.path.join(args.out, "events.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), ensure_ascii=False, indent=1)

    make_sheets(args.video, args.out, [0.0] + list(cut_t), info, dur)
    write_report(args.out, metrics, events)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    print(f"[done] {args.out}")


def analyze_subs(path, dur):
    import re
    txt = open(path, encoding="utf-8", errors="ignore").read()
    cues = re.findall(r"(\d+:\d+[:.,]\d+[.,]?\d*)\s*-->\s*(\d+:\d+[:.,]\d+[.,]?\d*)[^\n]*\n(.+?)(?:\n\n|\Z)", txt, re.S)
    def sec(s):
        p = re.split(r"[:.,]", s); p = [float(x) for x in p]
        if len(p) == 4: return p[0] * 3600 + p[1] * 60 + p[2] + p[3] / 1000
        return p[0] * 60 + p[1] + p[2] / 1000
    words, first = 0, None
    lines = []
    for a, b, body in cues:
        body = re.sub(r"<[^>]+>", "", body).strip()
        if not body: continue
        first = first if first is not None else sec(a)
        words += len(body.split())
        lines.append({"start": round(sec(a), 1), "end": round(sec(b), 1), "text": body})
    syl = sum(len(re.sub(r"\s", "", l["text"])) for l in lines)
    return {"first_word_at_s": first, "words_per_sec": round(words / dur, 2),
            "korean_syllables_per_sec": round(syl / dur, 2), "cues": lines[:400]}


def make_sheets(video, out, cut_times, info, dur):
    tw = 180 if info["height"] >= info["width"] else 320
    th = int(tw * info["height"] / info["width"])
    def grab(tsec):
        raw = run(["ffmpeg", "-v", "error", "-ss", f"{max(tsec, 0):.2f}", "-i", video, "-frames:v", "1",
                   "-vf", f"scale={tw}:{th}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], binary=True)
        if len(raw) < tw * th * 3: return Image.new("RGB", (tw, th))
        return Image.frombytes("RGB", (tw, th), raw[: tw * th * 3])
    def sheet(times, name, cols=6):
        rows = math.ceil(len(times) / cols)
        img = Image.new("RGB", (cols * tw, rows * (th + 18)), "white")
        d = ImageDraw.Draw(img)
        for k, tt in enumerate(times):
            x, y = (k % cols) * tw, (k // cols) * (th + 18)
            img.paste(grab(tt), (x, y + 18)); d.text((x + 4, y + 3), ts(tt), fill="black")
        img.save(os.path.join(out, name), quality=80)
    # 첫 3초: 0.1초 단위 30장
    sheet([round(x * 0.1, 1) for x in range(min(30, int(dur * 10)))], "hook_0-3s.jpg", cols=10)
    # 컷 지점 키프레임 (+0.15초 뒤 = 컷 직후 화면)
    pts = sorted(set(round(c + 0.15, 2) for c in cut_times if c + 0.15 < dur))
    for p in range(0, len(pts), 36):
        sheet(pts[p:p + 36], f"sheet_{p // 36:02d}.jpg")


def write_report(out, m, events):
    L = ["# 0.1초 편집 분석 리포트 (자동 추출)", "",
         "> 수치는 신호처리 기반 추정치. 효과음 '종류'와 줌 여부는 컨택트시트·청취로 반드시 검수할 것.", "",
         "## 요약 지표", "```json", json.dumps({k: v for k, v in m.items() if k != "speech"},
                                                ensure_ascii=False, indent=1), "```", "",
         "## 이벤트 타임라인 (0.1초)", "", "| 시각 | 이벤트 | 세부 |", "|---|---|---|"]
    for e in events:
        det = ", ".join(f"{k}={v}" for k, v in e.items() if k not in ("t", "ts", "type"))
        L.append(f"| {e['ts']} | {e['type']} | {det} |")
    open(os.path.join(out, "report.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    main()
