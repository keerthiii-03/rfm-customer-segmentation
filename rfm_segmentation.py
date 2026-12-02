"""
Customer Segmentation Using RFM Analysis and K-Means Clustering

Workflow (same as the project presentation)
  1. Understand  - load transactions (your file, or synthetic DEMO data if none is given)
  2. Clean       - duplicates, guest orders (no CustomerID), returns; Amount = Quantity x UnitPrice
  3. Engineer    - Recency, Frequency, Monetary per customer
  4. Transform   - log1p + StandardScaler
  5. Select K    - Elbow + Silhouette for K = 2..8, then fit K-Means
  6. Cluster     - name and profile segments, PCA plot, share-vs-revenue chart
  7. Report      - Power BI-ready CSVs

Usage
  python rfm_segmentation.py                                   # DEMO (synthetic) data
  python rfm_segmentation.py --input "data/Online Retail.xlsx"
  python rfm_segmentation.py --input data/data.csv --k 4 --outdir results

Required columns: InvoiceNo, InvoiceDate, CustomerID, Quantity, UnitPrice
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
REQUIRED = ["InvoiceNo", "InvoiceDate", "CustomerID", "Quantity", "UnitPrice"]
SEGMENT_NAMES = ["Champions", "Loyal Customers", "At-Risk / Occasional", "Lost / Low-Engagement"]
sns.set_theme(style="whitegrid")


# --------------------------------------------------------------------------- #
# 1. Data
# --------------------------------------------------------------------------- #
def make_synthetic_data(seed=SEED):
    """Synthetic e-commerce transactions with four latent customer types, plus
    duplicates, guest orders and returns so the cleaning step has work to do.
    DEMO ONLY - these are NOT real customers and the results are NOT findings."""
    rng = np.random.default_rng(seed)
    # (share, mean orders, recency mean, recency sd, mean invoice value)
    types = [
        (0.205, 19.0, 33, 20, 1900),
        (0.275, 8.8, 107, 45, 1000),
        (0.265, 3.2, 198, 50, 530),
        (0.255, 1.2, 281, 45, 340),
    ]
    n_customers = 1496
    end = pd.Timestamp("2026-05-31")
    start = end - pd.Timedelta(days=364)
    rows, inv_no = [], 100000
    for cid in range(10001, 10001 + n_customers):
        t = types[rng.choice(4, p=[x[0] for x in types])]
        n_orders = max(1, rng.poisson(t[1]))
        rec = int(np.clip(rng.normal(t[2], t[3]), 1, 340))
        last = end - pd.Timedelta(days=rec)
        span = max((last - start).days, 1)
        offsets = np.sort(rng.integers(0, span + 1, n_orders))
        offsets[-1] = span
        for off in offsets:
            inv_no += 1
            date = start + pd.Timedelta(days=int(off))
            for _ in range(rng.integers(1, 4)):
                qty = int(rng.choice([1, 2, 3, 4, 6, 12]))
                price = round(float(rng.lognormal(np.log(t[4] / 4.5 / 2), 0.6)), 2)
                rows.append((str(inv_no), date, cid, qty, max(price, 5.0)))
    df = pd.DataFrame(rows, columns=REQUIRED)
    guest = df.sample(454, random_state=1).copy()          # guest orders
    guest["CustomerID"] = np.nan
    guest["InvoiceNo"] = [f"G{i}" for i in range(len(guest))]
    ret = df.sample(225, random_state=2).copy()            # returns
    ret["InvoiceNo"] = "C" + ret["InvoiceNo"]
    ret["Quantity"] = -ret["Quantity"]
    dup = df.sample(242, random_state=3).copy()            # exact duplicates
    out = pd.concat([df, guest, ret, dup], ignore_index=True)
    return out.sample(frac=1, random_state=SEED).reset_index(drop=True)


def load_data(path):
    if path is None:
        print("=" * 66)
        print(" DEMO MODE: synthetic data. Do NOT report these numbers as real.")
        print("=" * 66)
        return make_synthetic_data()

    if not os.path.isfile(path):
        here = [f for f in os.listdir(".") if f.lower().endswith((".csv", ".xlsx", ".xls"))]
        data = [os.path.join("data", f) for f in os.listdir("data")
                if f.lower().endswith((".csv", ".xlsx", ".xls"))] if os.path.isdir("data") else []
        print(f"\nERROR: file not found: '{path}'")
        if here or data:
            print("Data files found:")
            for f in here + data:
                print(f"  - {f}")
        else:
            print("No .csv/.xlsx files found here or in ./data. Download a dataset first,")
            print("or run without --input for demo data.")
        raise SystemExit(1)

    df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) \
        else pd.read_csv(path, encoding="latin-1")

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        print(f"\nERROR: your file is missing columns: {missing}")
        print(f"Columns found: {list(df.columns)}")
        raise SystemExit(1)
    return df


# --------------------------------------------------------------------------- #
# 2. Cleaning
# --------------------------------------------------------------------------- #
def parse_dates(s, order="auto"):
    """Parse InvoiceDate. order: auto | dmy | mdy. Auto looks for a day number > 12."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s), "datetime"
    txt = s.astype(str).str.strip()
    if order == "auto":
        m = txt.str.extract(r"^(\d{1,4})[-/.](\d{1,2})[-/.]\d{1,4}")
        if m[0].str.len().eq(4).mean() > 0.5:
            order = "iso"
        else:
            a = pd.to_numeric(m[0], errors="coerce")
            b = pd.to_numeric(m[1], errors="coerce")
            if (a > 12).any() and (b > 12).any():
                print("ERROR: dates mix day-first and month-first. Clean the file or use --date-order.")
                raise SystemExit(1)
            if (a > 12).any():
                order = "dmy"
            elif (b > 12).any():
                order = "mdy"
            else:
                order = "mdy"
                print("WARNING: date order is ambiguous; assuming month/day/year. "
                      "Use --date-order dmy if your dates are day-first.")
    if order == "iso":
        out = pd.to_datetime(txt, errors="coerce")
    else:
        out = pd.to_datetime(txt, dayfirst=(order == "dmy"), errors="coerce")
        if out.isna().any():
            try:
                out = pd.to_datetime(txt, dayfirst=(order == "dmy"), format="mixed", errors="coerce")
            except (TypeError, ValueError):
                pass
    return out, order


def clean(df, date_order="auto"):
    log = {"raw": len(df)}
    df = df.copy()
    df["InvoiceDate"], used = parse_dates(df["InvoiceDate"], date_order)
    log["date_order"] = used
    n = len(df); df = df.dropna(subset=["InvoiceDate"])
    log["bad_dates"] = n - len(df)

    n = len(df); df = df.drop_duplicates()
    log["duplicates"] = n - len(df)

    n = len(df); df = df.dropna(subset=["CustomerID"])
    log["guest_orders"] = n - len(df)

    n = len(df)
    is_return = df["InvoiceNo"].astype(str).str.startswith("C") | (df["Quantity"] <= 0)
    df = df[~is_return]
    log["returns"] = n - len(df)

    n = len(df); df = df[df["UnitPrice"] > 0].copy()
    log["bad_price"] = n - len(df)

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Amount"] = df["Quantity"] * df["UnitPrice"]
    log["clean"] = len(df)
    return df, log


# --------------------------------------------------------------------------- #
# 3. RFM
# --------------------------------------------------------------------------- #
def build_rfm(df):
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    g = df.groupby("CustomerID").agg(
        Last=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Amount", "sum"),
    )
    g["Recency"] = (snapshot - g["Last"]).dt.days
    return g[["Recency", "Frequency", "Monetary"]]


# --------------------------------------------------------------------------- #
# 4-5. Transform + choose K
# --------------------------------------------------------------------------- #
def preprocess(rfm):
    logged = np.log1p(rfm[["Recency", "Frequency", "Monetary"]])
    return StandardScaler().fit_transform(logged)


def evaluate_k(X, k_range=range(2, 9)):
    inertia, sil = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
    return list(k_range), inertia, sil


# --------------------------------------------------------------------------- #
# 6. Naming + profiling
# --------------------------------------------------------------------------- #
def name_segments(centers, k):
    """Rank clusters by an RFM score of their centres (low Recency, high Frequency,
    high Monetary = best) and map to business names."""
    score = -centers[:, 0] + centers[:, 1] + centers[:, 2]
    order = np.argsort(-score)
    names = SEGMENT_NAMES if k == 4 else [f"Segment {i + 1}" for i in range(k)]
    return {int(c): names[i] for i, c in enumerate(order)}, names


def profile(rfm_seg, names):
    g = rfm_seg.groupby("Segment")
    prof = pd.DataFrame({
        "Customers": g.size(),
        "Avg Recency (days)": g["Recency"].mean().round(1),
        "Avg Orders": g["Frequency"].mean().round(1),
        "Avg Spend": g["Monetary"].mean().round(0),
        "Total Revenue": g["Monetary"].sum().round(0),
    })
    prof["Share %"] = (prof["Customers"] / prof["Customers"].sum() * 100).round(1)
    prof["Revenue %"] = (prof["Total Revenue"] / prof["Total Revenue"].sum() * 100).round(1)
    return prof.reindex([n for n in names if n in prof.index])


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def plot_skew(rfm, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(rfm["Monetary"], bins=50, ax=ax[0], color="#4C72B0")
    ax[0].set_title(f"Monetary (raw)  mean={rfm['Monetary'].mean():,.0f}, median={rfm['Monetary'].median():,.0f}")
    sns.histplot(np.log1p(rfm["Monetary"]), bins=50, ax=ax[1], color="#55A868")
    ax[1].set_title("Monetary (log1p)")
    fig.tight_layout(); fig.savefig(f"{outdir}/01_monetary_skew.png", dpi=150); plt.close(fig)


def plot_k_selection(ks, inertia, sil, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ks, inertia, "o-"); ax[0].set_title("Elbow Method"); ax[0].set_xlabel("K"); ax[0].set_ylabel("Inertia")
    ax[1].plot(ks, sil, "o-", color="#C44E52"); ax[1].set_title("Silhouette Score"); ax[1].set_xlabel("K")
    fig.tight_layout(); fig.savefig(f"{outdir}/02_elbow_silhouette.png", dpi=150); plt.close(fig)


def plot_pca(X, segs, order, outdir):
    p = PCA(n_components=2, random_state=SEED).fit(X)
    pts = p.transform(X)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.scatterplot(x=pts[:, 0], y=pts[:, 1], hue=segs.values, hue_order=order,
                    palette="Set2", s=28, ax=ax)
    ax.set_title(f"Customer segments in PCA space ({p.explained_variance_ratio_.sum() * 100:.0f}% variance)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.tight_layout(); fig.savefig(f"{outdir}/03_pca_segments.png", dpi=150); plt.close(fig)


def plot_share_vs_revenue(prof, outdir):
    ax = prof[["Share %", "Revenue %"]].plot(kind="bar", figsize=(8, 5), color=["#8DA0CB", "#E78AC3"], rot=15)
    ax.set_ylabel("%"); ax.set_title("Customer share vs revenue share")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{outdir}/04_share_vs_revenue.png", dpi=150); plt.close()


def plot_rfm_by_segment(rfm_seg, order, outdir):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, col in zip(ax, ["Recency", "Frequency", "Monetary"]):
        sns.boxplot(data=rfm_seg, x="Segment", y=col, order=order, ax=a,
                    palette="Set2", hue="Segment", legend=False)
        a.set_title(col); a.set_xlabel(""); a.tick_params(axis="x", rotation=20)
        if col != "Recency":
            a.set_yscale("log")
    fig.tight_layout(); fig.savefig(f"{outdir}/05_rfm_by_segment.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="RFM + K-Means customer segmentation")
    ap.add_argument("--input", default=None, help="CSV/XLSX of transactions (omit for DEMO data)")
    ap.add_argument("--k", type=int, default=4, help="number of clusters (default 4)")
    ap.add_argument("--outdir", default=None, help="output folder (default: results, or results_demo in demo mode)")
    ap.add_argument("--date-order", choices=["auto", "dmy", "mdy"], default="auto",
                    help="InvoiceDate order if auto-detection is wrong")
    args = ap.parse_args()
    outdir = args.outdir or ("results_demo" if args.input is None else "results")
    os.makedirs(outdir, exist_ok=True)

    # 1-2. load + clean
    raw = load_data(args.input)
    df, log = clean(raw, args.date_order)
    print(f"Date order used: {log['date_order']}")
    print(f"Raw records: {log['raw']:,}")
    print(f"  bad dates removed:    {log['bad_dates']:,}")
    print(f"  duplicates removed:   {log['duplicates']:,}")
    print(f"  guest orders removed: {log['guest_orders']:,}")
    print(f"  returns removed:      {log['returns']:,}")
    print(f"  bad prices removed:   {log['bad_price']:,}")
    print(f"Clean records: {log['clean']:,}")

    # 3. RFM
    rfm = build_rfm(df)
    print(f"\nCustomers: {len(rfm):,}")
    print(f"Monetary skew -> mean {rfm['Monetary'].mean():,.0f} vs median {rfm['Monetary'].median():,.0f}")
    plot_skew(rfm, outdir)

    # 4-5. transform + choose K
    X = preprocess(rfm)
    ks, inertia, sil = evaluate_k(X)
    print("\nK  silhouette")
    for k, s in zip(ks, sil):
        print(f"{k}  {s:.3f}")
    plot_k_selection(ks, inertia, sil, outdir)

    # 6. cluster, name, profile
    km = KMeans(n_clusters=args.k, n_init=10, random_state=SEED).fit(X)
    print(f"\nFitted K={args.k}, silhouette={silhouette_score(X, km.labels_):.3f}")
    mapping, names = name_segments(km.cluster_centers_, args.k)
    rfm_seg = rfm.assign(Cluster=km.labels_)
    rfm_seg["Segment"] = rfm_seg["Cluster"].map(mapping)

    prof = profile(rfm_seg, names)
    print("\nSegment profiles:\n", prof.to_string())

    plot_pca(X, rfm_seg["Segment"], list(prof.index), outdir)
    plot_share_vs_revenue(prof, outdir)
    plot_rfm_by_segment(rfm_seg, list(prof.index), outdir)

    # 7. reports (Power BI)
    rfm_seg.reset_index().to_csv(f"{outdir}/customer_segments.csv", index=False)
    prof.to_csv(f"{outdir}/segment_profiles.csv")
    (rfm_seg.sort_values("Monetary", ascending=False).head(20)
        .reset_index().to_csv(f"{outdir}/top_customers.csv", index=False))
    print(f"\nSaved charts and CSVs to ./{outdir}/")
    if args.input is None:
        print("REMINDER: this was DEMO data. Run with --input on a real file for real results.")

    print("\nRecommendations")
    print("  Champions        -> loyalty benefits, early access")
    print("  Loyal Customers  -> bundles, cross-selling")
    print("  At-Risk          -> timely, personalised re-engagement offers")
    print("  Lost             -> low-cost win-back only; avoid heavy discounts")


if __name__ == "__main__":
    main()
