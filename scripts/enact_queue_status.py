"""Blinkenlights for the ENACT expansion queue (rgb 2026-12-05):
gpu_chain_enactability.sh (gate) then gpu_chain_enact_next.sh (observer
pilot, MT-Bench register, roster expansion). Every ~10 s writes
tmp/status_enact/index.html (meta-refresh). Serve with:
  python -m http.server 8767 -d tmp/status_enact
Never crashes on partial/missing files.

Usage: .venv/bin/python scripts/enact_queue_status.py
"""
import datetime, glob, html, json, os, re, sys, time
import numpy as np

sys.path.insert(0, "scripts")
OUT = "tmp/status_enact/index.html"
LOGS = "tmp/logs/"
GATE = "results/adjectives/enactability_v2/"
OBS = "results/adjectives/observer_pilot/"
PV = "results/persona_vectors/"
COHORT = ["Aya", "Gemma12", "Gemma27", "gemma3", "llama3.2", "Llama8", "phi4", "qwen2.5", "Qwen32", "Qwen7"]
JUDGES = ["Qwen7", "Llama8", "Gemma12"]
OBS_TARGETS = ["Qwen_Qwen2-7B-Instruct", "Qwen_Qwen2.5-14B-Instruct", "Qwen_Qwen3-8B",
               "google_gemma-7b-it", "google_gemma-2-9b-it", "google_gemma-4-31B-it",
               "mistralai_Mistral-7B-Instruct-v0.3", "mistralai_Ministral-8B-Instruct-2410",
               "mistralai_Mistral-Nemo-Instruct-2407"]
N_ADJ = 525
LEDS = 40
OBS_MIN = 15          # expected minutes per observer run (3960 prompts at ~4.3/s)

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="10"><title>enact queue blinkenlights</title><style>
body {{ background:#07090c; color:#a7f3d0; font-family:ui-monospace,Menlo,monospace; font-size:13px; margin:24px; }}
h1 {{ color:#ecfdf5; font-size:15px; margin:0 0 4px; }} h2 {{ color:#bbf7d0; font-size:13px; margin:22px 0 6px; }}
.sub {{ color:#3f7f66; }} table {{ border-collapse:collapse; }}
td {{ padding:2px 12px 2px 0; white-space:nowrap; vertical-align:middle; }}
.led {{ display:inline-block; width:8px; height:8px; margin-right:2px; border-radius:2px; background:#12211b; }}
.on {{ background:#22c55e; box-shadow:0 0 4px #22c55e; }} .cur {{ background:#facc15; box-shadow:0 0 6px #facc15;
  animation:blink 1s steps(2,start) infinite; }} .bad {{ background:#ef4444; box-shadow:0 0 4px #ef4444; }}
@keyframes blink {{ to {{ visibility:hidden; }} }}
.done {{ color:#4ade80; }} .run {{ color:#facc15; }} .fail {{ color:#f87171; }} .q {{ color:#3f7f66; }}
.big {{ font-size:28px; color:#ecfdf5; }} pre {{ color:#3f7f66; margin:4px 0; }}
.stage {{ display:inline-block; padding:4px 10px; margin-right:6px; border:1px solid #1f3b2f; border-radius:4px; }}
.stage.run {{ border-color:#facc15; }} .stage.done {{ border-color:#22c55e; }}
</style></head><body>
<h1>ENACT expansion queue &mdash; {now}</h1>
<div class=sub>gate (enactability, 3 judges) &rarr; observer pilot &rarr; MT-Bench register &rarr; roster expansion (3x4) &middot; refresh 10 s</div>
<p>{stages}</p>
<p><span class=big>{pct:.1f}%</span> <span class=sub>of the planned GPU work &nbsp; {eta}</span></p>
<div>{mega}</div>
{sections}
<h2>chain log</h2><pre>{logtail}</pre></body></html>"""


def leds(frac, state, n=LEDS):
    k = int(round(frac * n))
    cells = ["<span class='led on'></span>"] * k
    if state == "run" and k < n:
        cells.append("<span class='led cur'></span>"); k += 1
    cls = "led bad" if state == "fail" else "led"
    return "".join(cells) + f"<span class='{cls}'></span>" * (n - k)


def wide_models():
    return sorted(os.path.basename(p)[:-len("_pda_texts.json")] for p in glob.glob(f"{PV}pda_wide/*_pda_texts.json"))


def room_gain(sc):
    """Gate statistic: persona - default judged EV on adjectives where the
    default rollout rates <= 4 (room to move); the plain mean is ceiling-bound."""
    pe = np.array([v["persona_ev"] for v in sc.values()]); be = np.array([v["baseline_ev"] for v in sc.values()])
    r = be <= 4
    return f"gain with room {np.mean(pe[r] - be[r]):+.2f} (n {r.sum()}) &middot; plain mean {np.mean(pe - be):+.2f}"


def gate_rows():
    rows, units, done_units, cur = [], 0, 0.0, None
    for J in JUDGES:
        for M in COHORT + wide_models():
            f = f"{GATE}{M}__{J}.json"; part = f + ".part"; st, frac, ena = "q", 0.0, ""
            if os.path.exists(f):
                st, frac = "done", 1.0
                try:
                    sc = json.load(open(f))["scores"]; ena = room_gain(sc)
                except Exception:
                    pass
            elif os.path.exists(part):
                try:
                    sc = json.load(open(part))["scores"]; frac = len(sc) / N_ADJ; st = "run"
                    ena = room_gain(sc)
                    cur = (M, J)
                except Exception:
                    st = "run"
            elif os.path.exists(f"{LOGS}enactability_{M}__{J}.log") and cur is None:
                st = "run"; cur = (M, J)
            units += 1; done_units += frac
            rows.append((f"{M} &larr; {J}", st, frac, ena))
    return rows, units, done_units


def obs_ext_targets():
    pda = [os.path.basename(f)[:-len("_pda_texts.json")] + "_pda" for f in
           sorted(glob.glob(f"{PV}*_pda_texts.json")) + sorted(glob.glob(f"{PV}pda_wide/*_pda_texts.json"))]
    med = [os.path.basename(f)[:-len("_medoids15_texts.json")] for f in sorted(glob.glob(f"{PV}medoids15/*_medoids15_texts.json"))]
    return pda + [t for t in med if t not in OBS_TARGETS]


def obs_rows(targets=OBS_TARGETS):
    rows, done = [], 0.0
    for R in JUDGES:
        for T in targets:
            f = f"{OBS}{T}__{R}.npz"; lg = f"{LOGS}observer_{T}__{R}.log"; st, frac, note = "q", 0.0, ""
            if os.path.exists(f):
                st, frac = "done", 1.0
                try:
                    z = np.load(f); note = f"mass {np.nanmedian(z['Mass']):.2f}"
                except Exception:
                    pass
            elif os.path.exists(lg):
                txt = open(lg, errors="replace").read()
                if "Traceback" in txt:
                    st = "fail"
                else:
                    st = "run"; frac = min(.95, (time.time() - os.path.getmtime(lg)) / 60 / OBS_MIN) if "wrote" not in txt else 1.0
                    note = "elapsed-based estimate"
            done += frac
            rows.append((f"{T} &larr; {R}", st, frac, note))
    return rows, len(rows), done


def ckpt_rows(models, out, tag, n_cond=N_ADJ + 1 + 4):
    rows, done = [], 0.0
    for m in models:
        fs = m.replace("/", "_")
        if os.path.exists(f"{PV}{out}/{fs}_{tag}_report.json"):
            st, frac = "done", 1.0
        elif os.path.exists(f"{PV}{out}/{fs}.failed"):
            st, frac = "fail", 0.0
        else:
            n = len(glob.glob(f"{PV}{out}/{fs}_{tag}_ckpt/*.pt"))
            st = "run" if n else "q"; frac = min(1.0, n / n_cond)
        done += frac
        rows.append((m, st, frac, ""))
    return rows, len(rows), done


def table(rows):
    return "<table>" + "".join(
        f"<tr class={st}><td>{name}</td><td>{leds(frac, st)}</td><td>{100 * frac:5.1f}%</td><td class=sub>{note}</td></tr>"
        for name, st, frac, note in rows) + "</table>"


def tail(path, n=12):
    try:
        keep = [l for l in open(path, errors="replace").readlines()[-300:]
                if any(k in l for k in ("enactability", "observer", "register", "enact-expand", "enact next", "enact expand", "observer ext"))]
        return html.escape("".join(keep[-n:]))
    except OSError:
        return "(no log)"


def render():
    g, gn, gd = gate_rows()
    o, on, od = obs_rows()
    x, xn, xd = obs_rows(obs_ext_targets())
    r, rn, rd = ckpt_rows(["llama3.2", "qwen2.5", "gemma3"], "pda_register", "mtbench")
    todo = [l.strip() for l in open("tmp/enact_expand_todo.txt")] if os.path.exists("tmp/enact_expand_todo.txt") else []
    todo = [t for t in todo if t]
    e, en, ed = ckpt_rows(todo, "pda_expand", "pda")
    # rough hours per unit: gate 17 min, observer 15 min, register ~4 h (3B, 3x12), expand ~2.5 h (7B, 3x4)
    W = [(gn, gd, 17 / 60), (on, od, OBS_MIN / 60), (rn, rd, 4.0), (en, ed, 2.5), (xn, xd, 8 / 60)]
    tot = sum(n * h for n, _, h in W); left = sum((n - d) * h for n, d, h in W)
    pct = 100 * (1 - left / tot) if tot else 0
    names = ["gate", "observer", "register", "expand", "observer-ext"]
    stages = "".join(f"<span class='stage {'done' if n and d >= n - 1e-6 else 'run' if d > 0 else ''}'>{nm} {d:.1f}/{n}</span>"
                     for nm, (n, d, _) in zip(names, W))
    allrows = g + o + r + e + x
    mega = "".join(f"<span class='led {'on' if s == 'done' else 'cur' if s == 'run' else 'bad' if s == 'fail' else ''}' "
                   f"style='width:14px;height:14px;margin-right:3px' title='{html.escape(re.sub('<[^>]+>|&larr;', ' ', nm))}'></span>"
                   for nm, s, f, _ in allrows)
    sections = (f"<h2>1. gate: judged enactability ({gn} runs)</h2>{table(g)}"
                f"<h2>2. observer-report pilot ({on} runs)</h2>{table(o)}"
                f"<h2>3. MT-Bench register (3 framings x 12)</h2>{table(r)}"
                f"<h2>4. roster expansion (3 framings x 4){'' if todo else ' &mdash; todo list not written yet'}</h2>{table(e)}"
                f"<h2>5. observer extension: 3 rater families x every target ({xn} runs)</h2>{table(x)}")
    return PAGE.format(now=datetime.datetime.now().strftime("%a %H:%M:%S"), stages=stages, pct=pct,
                       eta=f"~{left:.0f} h left (rough per-stage rates)", mega=mega, sections=sections,
                       logtail=tail(f"{LOGS}gpu_chain.log"))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    while True:
        try:
            page = render()
            open(OUT + ".tmp", "w").write(page); os.replace(OUT + ".tmp", OUT)
        except Exception as ex:
            open(OUT, "w").write(f"<pre>status error: {html.escape(repr(ex))}</pre>")
        time.sleep(10)


if __name__ == "__main__":
    main()
