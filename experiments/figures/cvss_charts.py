"""CVSS charts in the Cmpnd style: test accuracy per metric, and cost and time of 1,000 calls.

Reads experiments/cvss/results/shared/max15.json and writes cvss_scores.{html,png} and cvss_cost.{html,png}
next to this file. Horizontal bars; the side-question bars are the shared-pool program.
"""

import json
import os

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "../cvss/results/shared/max15.json")))

INK, CHALK, PINE = "#1F1B18", "#F2F4F6", "#025428"
INK700, INK600, INK400, INK300, INK200 = "#4F4742", "#67605B", "#9C9591", "#B7B1AD", "#D1CDCA"
SANS = "'Archivo', Arial, sans-serif"

METRICS = [("attack_vector", "Attack Vector"), ("attack_complexity", "Attack Complexity"),
           ("privileges_required", "Privileges Required"), ("user_interaction", "User Interaction"),
           ("scope", "Scope"), ("confidentiality", "Confidentiality"), ("integrity", "Integrity"),
           ("availability", "Availability")]
SERIES = [("plain", "Jev", INK300), ("reanchor", "Jev + ReAnchor", INK600), ("side", "Jev + Side Questions", PINE)]

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@300;400;500;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ background:{chalk}; color:{ink}; font-family:{sans}; }}
  .page {{ width:1400px; padding:56px 72px 56px; }}
  h2 {{ font-size:40px; font-weight:700; letter-spacing:-0.6px; line-height:1.1; }}
  .sub {{ font-size:22px; font-weight:300; color:{ink}; margin-top:10px; }}
  .legend {{ display:flex; gap:32px; font-size:18px; color:{ink700}; margin-top:36px; }}
  .legend span {{ display:inline-flex; align-items:center; gap:10px; }}
  .legend i {{ width:16px; height:16px; display:inline-block; }}
  svg {{ display:block; margin-top:24px; }}
  svg text {{ font-family:{sans}; }}
</style></head><body><div class="page">{body}</div></body></html>"""


def page(body):
    return PAGE.format(chalk=CHALK, ink=INK, ink700=INK700, sans=SANS, body=body)


def legend():
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{n}</span>' for _, n, c in SERIES) + "</div>"


def hbars(groups, label_w, plot_w, vmax, fmt, bar_h, bar_gap, group_gap, quarters=True):
    """groups: [(name, {series: value})]. Square Pine-family bars from one baseline; values at the bar end."""
    n = len(SERIES)
    group_h = n * bar_h + (n - 1) * bar_gap
    H = len(groups) * group_h + (len(groups) - 1) * group_gap
    W = label_w + plot_w + 90
    x = lambda v: label_w + plot_w * v / vmax
    out = [f'<svg width="{W}" height="{H + 8}" viewBox="0 0 {W} {H + 8}">']
    if quarters:
        for f in (0.25, 0.5, 0.75, 1.0):
            out.append(f'<rect x="{x(vmax * f) - 1}" y="0" width="2" height="{H}" fill="{INK200}"/>')
    for g, (name, vals) in enumerate(groups):
        top = g * (group_h + group_gap)
        out.append(f'<text x="{label_w - 24}" y="{top + group_h / 2 + 8}" text-anchor="end" font-size="22" '
                   f'font-weight="500" fill="{INK}">{name}</text>')
        for j, (s, _, color) in enumerate(SERIES):
            y = top + j * (bar_h + bar_gap)
            w = x(vals[s]) - label_w
            out.append(f'<rect x="{label_w}" y="{y}" width="{w}" height="{bar_h}" fill="{color}"/>')
            weight, ink = (700, INK) if s == "side" else (400, INK600)
            out.append(f'<text x="{label_w + w + 10}" y="{y + bar_h / 2 + 6}" font-size="17" font-weight="{weight}" '
                       f'fill="{ink}">{fmt(vals[s])}</text>')
    out.append(f'<rect x="{label_w - 1}" y="0" width="2" height="{H}" fill="{INK400}"/>')
    out.append("</svg>")
    return "".join(out)


def scores_page():
    groups = []
    for key, name in METRICS:
        m = res["metrics"][key]
        groups.append((name, {"plain": m["separate"]["plain"]["accuracy"], "reanchor": m["separate"]["reanchor"]["accuracy"],
                              "side": m["shared"]["accuracy"]}))
    chart = hbars(groups, label_w=260, plot_w=900, vmax=1.0, fmt=lambda v: f"{v:.2f}",
                  bar_h=22, bar_gap=4, group_gap=30)
    return page('<h2>CVSS Base Metrics: Test Accuracy</h2>'
                '<div class="sub">Each metric judged by Jev from the CVE description, on 210 held-out CVEs.</div>'
                + legend() + chart)


def cost_page():
    c = res["cost"]
    per_k = lambda k, m: c[k][m] * 1000
    cost = {"plain": per_k("plain", "cost_usd"), "reanchor": per_k("plain", "cost_usd"), "side": per_k("shared", "cost_usd")}
    time = {"plain": per_k("plain", "median_seconds"), "reanchor": per_k("plain", "median_seconds"),
            "side": per_k("shared", "median_seconds")}
    # Each group has its own unit, so each scales to its own maximum.
    cost_max, time_max = max(cost.values()) * 1.15, max(time.values()) * 1.15
    groups = [("Cost", {k: v / cost_max for k, v in cost.items()}), ("Time", {k: v / time_max for k, v in time.items()})]
    labels = {"Cost": {k: f"${v:.3f}" for k, v in cost.items()}, "Time": {k: f"{v:.0f} s" for k, v in time.items()}}
    chart = hbars_labeled(groups, labels)
    q = c["shared"]["questions"]
    return page('<h2>Cost and Time of 1,000 Jev Calls</h2>'
                f'<div class="sub">Each call rates all eight CVSS metrics for one CVE. With side questions, the call asks {q} '
                'questions instead of 8.</div>' + legend() + chart)


def hbars_labeled(groups, labels, label_w=120, plot_w=1000, bar_h=34, bar_gap=6, group_gap=48):
    """Two groups with different units: bars scaled within each group, value labels given as text."""
    n = len(SERIES)
    group_h = n * bar_h + (n - 1) * bar_gap
    H = len(groups) * group_h + (len(groups) - 1) * group_gap
    W = label_w + plot_w + 120
    out = [f'<svg width="{W}" height="{H + 8}" viewBox="0 0 {W} {H + 8}">']
    for g, (name, vals) in enumerate(groups):
        top = g * (group_h + group_gap)
        out.append(f'<text x="{label_w - 24}" y="{top + group_h / 2 + 8}" text-anchor="end" font-size="22" '
                   f'font-weight="500" fill="{INK}">{name}</text>')
        for j, (s, _, color) in enumerate(SERIES):
            y = top + j * (bar_h + bar_gap)
            w = plot_w * vals[s]
            out.append(f'<rect x="{label_w}" y="{y}" width="{w}" height="{bar_h}" fill="{color}"/>')
            weight, ink = (700, INK) if s == "side" else (400, INK600)
            out.append(f'<text x="{label_w + w + 12}" y="{y + bar_h / 2 + 7}" font-size="20" font-weight="{weight}" '
                       f'fill="{ink}">{labels[name][s]}</text>')
        out.append(f'<rect x="{label_w - 1}" y="{top}" width="2" height="{group_h}" fill="{INK400}"/>')
    out.append("</svg>")
    return "".join(out)


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    pg = browser.new_page(device_scale_factor=2)
    for name, html in (("cvss_scores", scores_page()), ("cvss_cost", cost_page())):
        path = os.path.join(HERE, f"{name}.html")
        open(path, "w").write(html)
        pg.goto(f"file://{path}", wait_until="networkidle")
        pg.evaluate("document.fonts.ready")
        loaded = pg.evaluate("document.fonts.check('700 40px Archivo') && document.fonts.check('300 22px Archivo')")
        if not loaded:
            raise SystemExit("Archivo did not load; the PNG would use a fallback face.")
        pg.locator(".page").screenshot(path=os.path.join(HERE, f"{name}.png"))
    browser.close()
print("wrote cvss_scores.png and cvss_cost.png")
