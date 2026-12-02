# Customer Segmentation Using RFM Analysis and K-Means

Groups online-retail customers by how they buy (Recency, Frequency, Monetary) so a
business knows whom to reward, retain or win back.

## 1. Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get a dataset
Transactions with these columns: `InvoiceNo, InvoiceDate, CustomerID, Quantity, UnitPrice`.

- UCI Online Retail (`Online Retail.xlsx`): https://archive.ics.uci.edu/dataset/352/online+retail
- Kaggle E-Commerce Data (`data.csv`): https://www.kaggle.com/datasets/carrie1/ecommerce-data

Put the file in `data/`.

> The presentation's figures (22,673 records, 1,496 customers, amounts in rupees) come from a
> different, smaller dataset. Online Retail has about 541,909 rows, roughly 4,300 customers and
> amounts in pounds, so your numbers will differ. Always report the numbers your own run prints.

## 3. Run
```bash
python rfm_segmentation.py                                   # DEMO on synthetic data (not real results)
python rfm_segmentation.py --input "data/Online Retail.xlsx"
python rfm_segmentation.py --input data/data.csv
```
Options: `--k 4` (clusters), `--outdir results`, `--date-order auto|dmy|mdy`.
The date order is auto-detected; override it only if the script warns that it is ambiguous.
The Excel file takes a few minutes to load.

## 4. Pipeline
1. Clean: remove bad dates, duplicates, guest orders (no CustomerID), returns (InvoiceNo starting
   "C" or Quantity <= 0) and non-positive prices. `Amount = Quantity x UnitPrice`.
2. RFM per customer: Recency (days since last purchase), Frequency (distinct invoices),
   Monetary (total Amount).
3. `log1p` (spend is heavily skewed), then `StandardScaler`.
4. Elbow and Silhouette for K = 2..8; K = 4 is fitted by default (`n_init=10`).
5. Clusters are ranked by an RFM score of their centres (low Recency, high Frequency, high
   Monetary) and named Champions, Loyal Customers, At-Risk / Occasional, Lost / Low-Engagement.
6. PCA scatter, share-vs-revenue chart, segment profile table.

## 5. Outputs (`results/`)
- `customer_segments.csv`, `segment_profiles.csv`, `top_customers.csv` (load into Power BI)
- `01_monetary_skew.png`, `02_elbow_silhouette.png`, `03_pca_segments.png`,
  `04_share_vs_revenue.png`, `05_rfm_by_segment.png`

## 6. Power BI dashboard
Get Data > Text/CSV > `customer_segments.csv` (also `top_customers.csv`).

DAX measures:
```
Total Customers = DISTINCTCOUNT(customer_segments[CustomerID])
Total Revenue   = SUM(customer_segments[Monetary])
Avg Spend       = DIVIDE([Total Revenue], [Total Customers])
Avg Recency     = AVERAGE(customer_segments[Recency])
Revenue Share % = DIVIDE([Total Revenue], CALCULATE([Total Revenue], ALL(customer_segments[Segment])))
```
Visuals: KPI cards (customers, revenue), bar chart of Revenue Share % by Segment, scatter of
Frequency vs Monetary coloured by Segment, top customers table, and a Segment slicer.

## 7. Results (fill in after your own run)
| Segment | Customers | Avg Recency | Avg Orders | Avg Spend | Revenue % |
|---|---|---|---|---|---|
| (copy from `segment_profiles.csv`) | | | | | |

Silhouette score at K = 4: ____ (and K = 2: ____)

## 8. Limits and next steps
- Only about one year of data; no demographic, product or channel data.
- Moderate cluster separation is normal for RFM data; report the real silhouette score.
- Try DBSCAN or Gaussian Mixture models; predict churn and lifetime value; refresh the
  Power BI dashboard automatically.
