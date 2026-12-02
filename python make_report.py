"""
Build a single-page HTML report from the output of rfm_segmentation.py and open it in the browser.

Usage (from the project folder, after running rfm_segmentation.py):
  python make_report.py                 # reads ./results
  python make_report.py results_demo    # reads ./results_demo
"""
import base64
import html
import os
import sys
import webbrowser

import pandas as pd

outdir = sys.argv[1] if len(sys.argv) > 1 else "results"
if not os.path.isfile(f"{outdir}/segment_profiles.csv"):
    print(f"Could not find {outdir}/segment_profiles.csv. Run rfm_segmentation.py first.")
    raise SystemExit(1)

prof = pd.read_csv(f"{outdir}/segment_profiles.csv")
top = pd.read_csv(f"{outdir}/top_customers.csv") if os.path.isfile(f"{outdir}/top_customers.csv") else None
is_demo = "demo" in os.path.basename(os.path.abspath(outdir)).lower()

total_customers = int(prof["Customers"].sum())
total_revenue = float(prof["Total Revenue"].sum())
best = prof.iloc[0]

charts = [
    ("04_share_vs_revenue.png", "Customer share vs revenue share"),
    ("03_pca_segments.png", "Segments in PCA space"),
    ("05_rfm_by_segment.png", "Recency, Frequency and Monetary by segment"),
    ("02_elbow_silhouette.png", "Choosing K: Elbow and Silhouette"),
    ("01_monetary_skew.png", "Monetary skew (why we log-transform)"),
]


def img(name):
    p = f"{outdir}/{name}"
    if not os.path.isfile(p):
        return ""
    b = base64.b64encode(open(p, "rb").read()).decode()
    return f'<img alt="{html.escape(name)}" src="data:image/png;base64,{b}">'


def table(df, fmt):
    return df.to_html(index=False, border=0, classes="t", formatters=fmt, escape=True)


fmt = {c: "{:,.0f}".format for c in ["Customers", "Avg Spend", "Total Revenue"] if c in prof.columns}
banner = ('<div class="demo">DEMO DATA: synthetic, not real results.</div>' if is_demo else "")
cards = f"""
<div class="cards">
  <div class="card"><b>{total_customers:,}</b><span>customers</span></div>
  <div class="card"><b>{total_revenue:,.0f}</b><span>total revenue</span></div>
  <div class="card"><b>{best['Segment']}</b><span>top segment: {best['Share %']}% of customers,
      {best['Revenue %']}% of revenue</span></div>
</div>"""
chart_html = "".join(f"<section><h2>{t}</h2>{img(n)}</section>" for n, t in charts if img(n))
top_html = ""
if top is not None:
    top_html = "<section><h2>Top 20 customers by spend</h2><div class='scroll'>" + \
               table(top, {"Monetary": "{:,.0f}".format}) + "</div></section>"

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Segmentation Report</title>
<style>
:root {{ --bg:#fff; --fg:#1b2a41; --card:#f0f4f8; --line:#d0d9e3; --accent:#0f766e; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#14181f; --fg:#e6ebf2; --card:#1f2630; --line:#34404f; --accent:#4fd1c5; }} }}
body {{ margin:0; font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif; background:var(--bg); color:var(--fg); }}
main {{ max-width:1000px; margin:0 auto; padding:24px 16px 60px; }}
h1 {{ margin:0 0 4px; }} h2 {{ margin:28px 0 10px; color:var(--accent); font-size:1.15rem; }}
.sub {{ opacity:.7; margin-bottom:16px; }}
.demo {{ background:#b45309; color:#fff; padding:10px 14px; border-radius:8px; margin:12px 0; font-weight:600; }}
.cards {{ display:flex; gap:12px; flex-wrap:wrap; }}
.card {{ flex:1 1 220px; background:var(--card); border-left:4px solid var(--accent); border-radius:8px; padding:14px; }}
.card b {{ display:block; font-size:1.5rem; }} .card span {{ opacity:.75; font-size:.9rem; }}
.scroll {{ overflow-x:auto; }}
table.t {{ border-collapse:collapse; width:100%; background:var(--card); border-radius:8px; }}
table.t th, table.t td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }}
table.t th:first-child, table.t td:first-child {{ text-align:left; }}
img {{ max-width:100%; height:auto; border-radius:8px; background:#fff; }}
</style></head><body><main>
<h1>Customer Segmentation Report</h1>
<div class="sub">RFM analysis and K-Means clustering</div>
{banner}{cards}
<section><h2>Segment profiles</h2><div class="scroll">{table(prof, fmt)}</div></section>
{chart_html}{top_html}
</main></body></html>"""

out = f"{outdir}/report.html"
open(out, "w", encoding="utf-8").write(page)
print(f"Report saved to {out}")
webbrowser.open("file://" + os.path.abspath(out))
