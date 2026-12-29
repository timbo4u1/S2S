#!/usr/bin/env python3
"""Milestone 8.2.7.8 section B4: episode-708-cohort figures (SVG)."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DELIV = HERE.parent
import os
ALOHA = Path(os.environ.get(
    "ALOHA_DATA_ROOT",
    Path("data/aloha")))
PARQ = ALOHA / "data" / "chunk-000" / "file-000.parquet"
OUTJ = DELIV / "results" / "episode_708_comparison.json"
FIG = DELIV / "figures"
FIG.mkdir(exist_ok=True)
RG = ("action", 13, "state", 13)
LG = ("action", 6, "state", 6)
EPS = 708


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;")


def frame(w, h, title, sub=""):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" '
            f'height="{h}" font-family="sans-serif">',
            f'<rect width="{w}" height="{h}" fill="white"/>',
            f'<text x="{w/2}" y="24" text-anchor="middle" font-size="15" '
            f'font-weight="bold">{esc(title)}</text>'] + \
           ([f'<text x="{w/2}" y="42" text-anchor="middle" font-size="11" '
             f'fill="#555">{esc(sub)}</text>'] if sub else [])


def main():
    comp = json.loads(OUTJ.read_text())
    cohort = [EPS] + comp["cohort_selection"]["cohort_ids"]

    t = pq.read_table(PARQ, columns=["observation.state", "action",
                                     "episode_index", "frame_index"])
    d = t.to_pydict()
    st = np.asarray(d["observation.state"], np.float64)
    ac = np.asarray(d["action"], np.float64)
    ep = np.asarray(d["episode_index"])
    fi = np.asarray(d["frame_index"])
    # contiguous spans
    spans = {}
    start = 0
    for i in range(1, len(ep) + 1):
        if i == len(ep) or ep[i] != ep[start]:
            spans[int(ep[start])] = (start, i)
            start = i

    def get(eid, arr, ci):
        s0, e1 = spans[eid]
        o = np.argsort(fi[s0:e1])
        return arr[s0:e1][o][:, ci]

    # ---- Fig 1+2: episode 708 right & left gripper ----
    for tag, (an, ai, sn, si) in (("right", RG), ("left", LG)):
        a, s = get(EPS, ac, ai), get(EPS, st, si)
        n = len(a)
        W, H, L, R, B, T = 760, 330, 60, 20, 46, 56
        pw, ph = W - L - R, H - T - B
        s_ = frame(W, H,
                   f"ALOHA episode 708 — {tag} gripper (50 fps)",
                   "red = commanded action, blue = observed state; "
                   "original units, no smoothing")
        allv = list(a) + list(s)
        lo, hi = min(allv), max(allv)
        pad = (hi - lo) * 0.08 or 0.05
        lo -= pad; hi += pad

        def X(i):
            return L + pw * i / max(n - 1, 1)

        def Y(v):
            return T + ph * (1 - (v - lo) / (hi - lo))

        for i in range(5):
            gy = T + ph * i / 4
            s_.append(f'<line x1="{L}" y1="{gy:.1f}" x2="{L+pw}" '
                      f'y2="{gy:.1f}" stroke="#eee"/>')
            s_.append(f'<text x="{L-6}" y="{gy+4:.1f}" text-anchor="end" '
                      f'font-size="10">{hi-(hi-lo)*i/4:.4f}</text>')
        for i in range(6):
            gx = L + pw * i / 5
            s_.append(f'<line x1="{gx:.1f}" y1="{T}" x2="{gx:.1f}" '
                      f'y2="{T+ph}" stroke="#f4f4f4"/>')
            s_.append(f'<text x="{gx:.1f}" y="{T+ph+15}" text-anchor="middle" '
                      f'font-size="10">{i*n/5/50:.1f}s</text>')
        s_.append(f'<line x1="{L}" y1="{T+ph}" x2="{L+pw}" y2="{T+ph}" '
                  f'stroke="#333"/>')
        s_.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T+ph}" '
                  f'stroke="#333"/>')
        for arr, col in ((a, "#cc0000"), (s, "#0066cc")):
            pts = " ".join(f"{X(i):.1f},{Y(v):.1f}"
                           for i, v in enumerate(arr))
            s_.append(f'<polyline points="{pts}" fill="none" '
                      f'stroke="{col}" stroke-width="1.4"/>')
        s_.append(f'<text x="{L+8}" y="{T+16}" font-size="11" '
                  f'fill="#cc0000">— action (command)</text>')
        s_.append(f'<text x="{L+8}" y="{T+32}" font-size="11" '
                  f'fill="#0066cc">— state (observation)</text>')
        s_.append("</svg>")
        (FIG / f"aloha_ep708_{tag}_gripper.svg").write_text(
            "\n".join(s_))

    # ---- Fig 3: cohort small multiples ----
    cols, rows = 3, 4
    cw, ch = 300, 170
    W = cols * cw + 40
    H = rows * (ch + 34) + 60
    s_ = frame(W, H, "Right-gripper action vs state — episode 708 and "
               "10 nearest episodes by ACTION statistics only",
               "each panel: red=action, blue=state, original units; "
               "708 marked")
    for pi, eid in enumerate(cohort):
        r, c = divmod(pi, cols)
        ox, oy = 20 + c * cw, 50 + r * (ch + 34)
        a, s2 = get(eid, ac, RG[1]), get(eid, st, RG[3])
        n = len(a)
        allv = list(a) + list(s2)
        lo, hi = min(allv), max(allv)
        pad = (hi - lo) * 0.08 or 0.05
        lo -= pad; hi += pad
        aw, ah = cw - 30, ch - 24

        def X(i, ox=ox, aw=aw, n=n):
            return ox + 24 + aw * i / max(n - 1, 1)

        def Y(v, oy=oy, ah=ah, lo=lo, hi=hi):
            return oy + 14 + ah * (1 - (v - lo) / (hi - lo))

        s_.append(f'<rect x="{ox+24}" y="{oy+14}" width="{aw}" '
                  f'height="{ah}" fill="none" stroke="#ccc"/>')
        for arr, col in ((a, "#cc0000"), (s2, "#0066cc")):
            pts = " ".join(f"{X(i):.1f},{Y(v):.1f}"
                           for i, v in enumerate(arr))
            s_.append(f'<polyline points="{pts}" fill="none" '
                      f'stroke="{col}" stroke-width="1.1"/>')
        tag = "ep708 (target)" if eid == EPS else f"ep{eid}"
        s_.append(f'<text x="{ox+24}" y="{oy+10}" font-size="11" '
                  f'font-weight="bold" '
                  f'fill="{"#d9534f" if eid==EPS else "#333"}">'
                  f'{esc(tag)}</text>')
        s_.append(f'<text x="{ox+cw-24}" y="{oy+ch+26}" font-size="9" '
                  f'text-anchor="end" fill="#888">n={n}</text>')
    s_.append("</svg>")
    (FIG / "aloha_ep708_cohort.svg").write_text("\n".join(s_))

    # ---- Fig 4: dataset-wide right-gripper distributions ----
    # state n_unique per episode + mean|state-action| offset
    un, off = [], []
    for eid, (s0, e1) in spans.items():
        s2 = st[s0:e1, RG[3]]
        a2 = ac[s0:e1, RG[1]]
        un.append(len(np.unique(s2)))
        off.append(float(np.mean(np.abs(s2 - a2))))
    un = np.array(un); off = np.array(off)
    W, H, L, R, B, T = 860, 420, 70, 20, 60, 60
    pw, ph = W - L - R, H - T - B
    s_ = frame(W, H, "ALOHA dataset-wide right-gripper statistics "
               "(825 episodes)",
               "left: unique state values per episode; "
               "right: mean |state - action| offset per episode")
    # left panel: histogram of unique counts (log-ish bins)
    maxu = int(un.max())
    bins = [0, 2, 5, 10, 20, 50, 100, 200, 400, maxu + 1]
    counts = [int(((un >= bins[i]) & (un < bins[i + 1])).sum())
              for i in range(len(bins) - 1)]
    cmax = max(counts)
    lw = pw / 2 - 30
    for i, c in enumerate(counts):
        bh = c / cmax * (ph - 30)
        x = L + i * (lw / len(counts))
        s_.append(f'<rect x="{x:.1f}" y="{T+ph-30-bh:.1f}" '
                  f'width="{lw/len(counts)-4:.1f}" height="{bh:.1f}" '
                  f'fill="#4a90d9"/>')
        s_.append(f'<text x="{x+lw/len(counts)/2-2:.1f}" '
                  f'y="{T+ph-16}" font-size="9" text-anchor="middle">'
                  f'{bins[i]}-{bins[i+1]-1}</text>')
        s_.append(f'<text x="{x+lw/len(counts)/2-2:.1f}" '
                  f'y="{T+ph-30-bh-4:.1f}" font-size="9" '
                  f'text-anchor="middle">{c}</text>')
    s_.append(f'<text x="{L+lw/2:.0f}" y="{H-B+14}" font-size="11" '
              f'text-anchor="middle">unique right-gripper state values '
              f'per episode (ep708 = 1, only episode with 1)</text>')
    s_.append(f'<text x="{L+lw/2:.0f}" y="{T-8}" font-size="11" '
              f'text-anchor="middle">count</text>')
    # right panel: sorted offsets
    ox = L + pw / 2 + 30
    ow = pw / 2 - 30
    omax = float(off.max()) * 1.05
    n = len(off)
    srt = np.sort(off)
    for i, v in enumerate(srt):
        x = ox + ow * i / n
        y = T + ph - (ph - 30) * v / omax
        s_.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.6" '
                  f'fill="#4a90d9" opacity="0.55"/>')
    # highlight ep708 dot
    s0, e1 = spans[EPS]
    o708 = float(np.mean(np.abs(st[s0:e1, RG[3]] - ac[s0:e1, RG[1]])))
    r708 = int(np.sum(off < o708))
    x = ox + ow * r708 / n
    y = T + ph - (ph - 30) * o708 / omax
    s_.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="none" '
              f'stroke="#d9534f" stroke-width="2"/>')
    s_.append(f'<text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" '
              f'font-size="11" fill="#d9534f">ep708 '
              f'(p{100*r708/n:.1f})</text>')
    s_.append(f'<line x1="{ox}" y1="{T+ph}" x2="{ox+ow}" y2="{T+ph}" '
              f'stroke="#333"/>')
    s_.append(f'<line x1="{ox}" y1="{T}" x2="{ox}" y2="{T+ph}" '
              f'stroke="#333"/>')
    s_.append(f'<text x="{ox+ow/2:.0f}" y="{H-B+14}" font-size="11" '
              f'text-anchor="middle">episodes sorted by offset</text>')
    s_.append(f'<text x="{ox-24}" y="{T+ph/2}" font-size="11" '
              f'text-anchor="middle" transform="rotate(-90 {ox-24} '
              f'{T+ph/2})">mean |state-action|</text>')
    s_.append("</svg>")
    (FIG / "aloha_right_gripper_dataset.svg").write_text("\n".join(s_))
    print("wrote 4 figures")


if __name__ == "__main__":
    main()
