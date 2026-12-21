"""Blinkenlights for the JUDGE prefill rerun (scripts/gpu_chain_judge_prefill.sh).

Every ~10 s: reads tmp/judge_prefill_todo.tsv, each model's log progress
line, the checkpointed _pf.npz (median digit mass, skip rate, EV histogram;
re-read only when its mtime changes) and the done/failed markers; writes
tmp/status_judge/index.html (meta-refresh 10 s). Serve with:
  python -m http.server 8766 -d tmp/status_judge
Never crashes on partial/missing files.

Usage: .venv/bin/python scripts/judge_prefill_status.py
"""
import datetime, html, os, re, time
import numpy as np

TODO = "tmp/judge_prefill_todo.tsv"
OUT = "tmp/status_judge/index.html"
D = "results/adjectives/introspect_full/"
LOGS = "tmp/logs/"
N_PAIRS = 525 * 524
LEDS = 50
PROG = re.compile(r"(\d+)/(\d+) \(([\d.]+)%\) (\d+) pair/s\s+eta (\d+) min")
SIZE = [(r"1B", 1.2), (r"2-2b|2b", 2.6), (r"Phi-3(\.5)?-mini", 3.8), (r"medium|phi-4|14B", 14),
        (r"13[bB]", 13), (r"9b", 9), (r"8B|8b", 8), (r"7[bB]|zephyr|vicuna", 7)]

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="10"><title>judge prefill blinkenlights</title><style>
body {{ background:#07090c; color:#7dd3fc; font-family:ui-monospace,Menlo,monospace; font-size:13px; margin:24px; }}
h1 {{ color:#e0f2fe; font-size:15px; margin:0 0 4px; }} h2 {{ color:#bae6fd; font-size:13px; margin:20px 0 6px; }}
.sub {{ color:#38618c; }} table {{ border-collapse:collapse; }}
td {{ padding:2px 12px 2px 0; white-space:nowrap; vertical-align:middle; }}
.led {{ display:inline-block; width:8px; height:8px; margin-right:2px; border-radius:2px; background:#14202c; }}
.on {{ background:#22c55e; box-shadow:0 0 4px #22c55e; }} .cur {{ background:#facc15; box-shadow:0 0 6px #facc15;
  animation:blink 1s steps(2,start) infinite; }} .bad {{ background:#ef4444; box-shadow:0 0 4px #ef4444; }}
@keyframes blink {{ to {{ visibility:hidden; }} }}
.done {{ color:#4ade80; }} .run {{ color:#facc15; }} .fail {{ color:#f87171; }} .q {{ color:#38618c; }}
.big {{ font-size:28px; color:#e0f2fe; }} .hist span {{ display:inline-block; width:6px; margin-right:1px; background:#38bdf8; vertical-align:bottom; }}
pre {{ color:#38618c; margin:4px 0; }}
</style></head><body>
<h1>JUDGE prefill rerun &mdash; {now}</h1><div class=sub>{n_all} rescued chatty models &middot; 275,100 prompts each &middot; prefill + skip-whitespace readout &middot; refresh 10 s</div>
<p><span class=big>{n_done}/{n_all}</span> models &nbsp; <span class=big>{pct:.1f}%</span> of prompts &nbsp; <span class=sub>{eta}</span></p>
<div>{mega}</div>
<h2>models</h2><table>{rows}</table>
<p class=sub>mass = median full-vocab digit mass at the read position (pilot PASS needed &ge; .5); skip = mean whitespace tokens skipped;
hist = EV distribution 1&ndash;7 so far. Original runs untouched (&lt;stem&gt;_tom_likely_dir.npz); these write _pf.npz.</p>
<h2>chain log</h2><pre>{logtail}</pre></body></html>"""

_cache = {}


def size_of(m):
    for pat, s in SIZE:
        if re.search(pat, m):
            return s
    return 8


def npz_stats(path):
    try:
        mt = os.path.getmtime(path)
    except OSError:
        return None
    if _cache.get(path, (None,))[0] == mt:
        return _cache[path][1]
    try:
        z = np.load(path, allow_pickle=True)
        M = z["Mass"].astype(float); B = z["B"].astype(float)
        ok = np.isfinite(M); np.fill_diagonal(ok, False)
        if not ok.any():
            return None
        h = np.histogram(B[ok], bins=np.linspace(1, 7, 25))[0]
        st = {"mass": float(np.median(M[ok])), "skip": float(z["Skip"][ok].mean()) if "Skip" in z.files else 0.0,
              "hist": h / max(h.max(), 1), "done": int(z["done"])}
    except Exception:
        return None
    _cache[path] = (mt, st)
    return st


def progress(fs):
    try:
        lines = open(f"{LOGS}judge_pf_{fs}.log", errors="replace").read().splitlines()
    except OSError:
        return None
    for l in reversed(lines):
        m = PROG.search(l)
        if m:
            return {"done": int(m[1]), "total": int(m[2]), "rate": int(m[4]), "eta": int(m[5])}
    return {"done": 0, "total": N_PAIRS, "rate": 0, "eta": None}


def orig_rate(fs):
    """Median pair/s of the model's ORIGINAL full JUDGE run (judge_full_<fs>.log)."""
    try:
        r = [int(m[4]) for m in PROG.finditer(open(f"{LOGS}judge_full_{fs}.log", errors="replace").read())]
        return float(np.median(r)) if r else None
    except OSError:
        return None


def leds(frac, state):
    k = int(round(frac * LEDS))
    cells = ["<span class='led on'></span>"] * k
    if state == "run" and k < LEDS:
        cells.append("<span class='led cur'></span>"); k += 1
    cls = "led bad" if state == "fail" else "led"
    return "".join(cells) + f"<span class='{cls}'></span>" * (LEDS - k)


def tail(path, n=10):
    try:
        keep = [l for l in open(path, errors="replace").readlines()[-200:]
                if "judge-pf" in l or "prefill arm" in l]
        return html.escape("".join(keep[-n:]))
    except OSError:
        return "(no log)"


def render():
    todo = []
    for l in open(TODO):
        if l.strip():
            m, _, pf = l.rstrip("\n").partition("\t"); todo.append((m, pf))
    rows, done_prompts, rates, rem_eta = [], 0, [], 0.0
    n_done = 0; states = []
    for m, pf in todo:
        fs = m.replace("/", "_")
        if os.path.exists(f"{D}{fs}_tom_likely_dir_pf.done"):
            state, frac = "done", 1.0
        elif os.path.exists(f"{D}{fs}.pf_failed"):
            state, frac = "fail", 0.0
        else:
            p = progress(fs)
            state = "run" if p is not None else "q"
            frac = (p["done"] / p["total"]) if p and p["total"] else 0.0
            if p and p["rate"]:
                o = orig_rate(fs)
                rates.append(p["rate"] / o if o else None); rem_eta += (p["eta"] or 0) / 60
        n_done += state == "done"; done_prompts += frac * N_PAIRS; states.append((m, state, frac))
        st = npz_stats(f"{D}{fs}_tom_likely_dir_pf.npz") if state != "q" else None
        mass = f"mass {st['mass']:.2f}" if st else ""
        mcls = "done" if st and st["mass"] >= .5 else ("fail" if st else "q")
        hist = ("<span class=hist>" + "".join(f"<span style='height:{2 + 14 * v:.0f}px'></span>" for v in st["hist"])
                + "</span>") if st else ""
        rows.append(f"<tr class={state}><td>{html.escape(m)}</td><td class=sub>{html.escape(repr(pf))}</td>"
                    f"<td>{leds(frac, state)}</td><td>{100 * frac:5.1f}%</td><td class={mcls}>{mass}</td>"
                    f"<td class=sub>{'skip %.2f' % st['skip'] if st else ''}</td><td>{hist}</td></tr>")
    # ETA: running model's own eta + each queued model at its ORIGINAL run's
    # rate x (running model's prefill-run rate / its original rate): the
    # skip-whitespace re-reads cost a per-model-ish overhead
    k = [r for r in rates if r]
    k = float(np.mean(k)) if k else None
    queued = [m for m, s, f in states if s == "q"]
    if k:
        rem_eta += sum(N_PAIRS / (k * (orig_rate(m.replace("/", "_")) or 25 * 7 / size_of(m))) / 3600
                       for m in queued)
        eta = f"~{rem_eta:.0f} h left (queued models at their original-run speed x {k:.2f})"
    else:
        eta = "eta pending first checkpoint"
    mega = "".join(f"<span class='led {'on' if s == 'done' else 'cur' if s == 'run' else 'bad' if s == 'fail' else ''}' "
                   f"style='width:22px;height:22px;margin-right:4px' title='{html.escape(m)}'></span>" for m, s, f in states)
    return PAGE.format(now=datetime.datetime.now().strftime("%a %H:%M:%S"), n_done=n_done, n_all=len(todo),
                       pct=100 * done_prompts / (N_PAIRS * len(todo)), eta=eta, mega=mega, rows="".join(rows),
                       logtail=tail(f"{LOGS}gpu_chain.log"))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    while True:
        try:
            page = render()
            open(OUT + ".tmp", "w").write(page); os.replace(OUT + ".tmp", OUT)
        except Exception as e:
            open(OUT, "w").write(f"<pre>status error: {html.escape(repr(e))}</pre>")
        time.sleep(10)


if __name__ == "__main__":
    main()
