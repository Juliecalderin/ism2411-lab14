"""
ISM2411 Lab 14 - Clean a Messy Sales CSV
Run from the ism2411-lab14 folder:  python clean.py
Input:  data/messy_sales.csv   (4,800 rows, 7 columns)
Output: data/clean_sales.csv   (cleaned rows, 8 columns incl. revenue)

REFLECTION (Self-Assessment)
----------------------------
1. Which cleaning decision - drop, fill, or flag - feels most ambiguous?
   Filling. Dropping rows with no order_id or order_date is easy to defend:
   without them we can't tell which order a row is or when it happened.
   Filling quantity_sold with the mean is much shakier. It invents a number
   for ~2% of orders, and the plain mean is pulled up to ~11 by three 9,999
   placeholders when a typical order is about 5 units. Before doing this on
   real data I would want to know WHY the quantity is missing (a system
   outage? a cancelled order? a manual entry skipped?) and whether finance
   uses this file for totals. If the missing quantities are cancellations,
   filling them would overstate revenue and dropping would be correct.

2. Would someone who didn't know the dataset understand each decision?
   I revised my comments so each step says why, not only what: e.g. why I
   compute the fill mean without the 9,999 placeholders, why negative
   revenue is kept (returns), why region/customer_id are flagged "Unknown"
   instead of dropped (the sale still happened, we just lack a label).

3. Most important / unexpected thing after describe()?
   How much a few bad values distort the summary. Three rows with
   quantity_sold = 9,999 pushed the mean quantity from ~5 to ~11 and the
   max revenue to ~$60,000 (vs ~$7,300 without them), while the median
   stayed at 3. I also didn't expect returns hidden in unit_price as "-$" values -
   negative revenue looked like an error at first but is real money that
   went back to customers.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# EXERCISE 1 - Inspect
# ---------------------------------------------------------------------------
df = pd.read_csv("data/messy_sales.csv")
print("=== Exercise 1: Inspect ===")
df.info()
print(df.isnull().sum())

# DATA QUALITY ISSUES OBSERVED:
# 1. "Customer ID" has 362 missing values (~7.5% of 4,800 rows) - the
#    largest gap in the file.
# 2. "Unit Price" is dtype object/str but should be float: values are text
#    like "$1,299.00", and returns are written "-$45.00".
# 3. "Order Date" is dtype object/str but should be datetime. It mixes
#    formats (2025-03-14, 03/14/2025, "March 20 2025") and has junk entries
#    like "TBD", "unknown", "00/00/0000". 25 values are missing (~0.5%).
# 4. "Quantity Sold" is float64 but should be int: it has 94 missing values
#    (~2%), and NaN forces pandas to store it as float. Max is 9,999.
# 5. "Order ID" has 31 missing (~0.6%); "Region" has 111 missing (~2.3%).
# 6. Column names contain spaces and capitals ("Order ID"), which makes
#    them awkward to type as df["..."].

# ---------------------------------------------------------------------------
# EXERCISE 2 - Standardize column names
# ---------------------------------------------------------------------------
print("\n=== Exercise 2: Standardize column names ===")
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(list(df.columns))

# ---------------------------------------------------------------------------
# EXERCISE 3 - Handle missing values
# ---------------------------------------------------------------------------
print("\n=== Exercise 3: Handle missing values ===")
print("Shape before:", df.shape)

# DROP rows missing order_id or order_date: these are the identifiers.
# Without an ID we can't tell the order apart from others (or de-duplicate
# it); without a date it can't be placed on any time chart in Lab 15.
# Guessing either value would be making up data, and it's < 2% of rows.
df = df.dropna(subset=["order_id", "order_date"])

# FILL quantity_sold (numeric, only ~2% missing) with the column mean.
# The raw mean is distorted by 9,999 placeholder entries (see Exercise 6),
# so the mean is computed from the real orders only, then rounded, because
# you can't sell 5.05 items and the column must become int in Exercise 4.
real_qty = df.loc[df["quantity_sold"] != 9999, "quantity_sold"]
qty_fill = round(real_qty.mean())
print("Raw quantity mean:", round(df["quantity_sold"].mean(), 2),
      "| mean without 9999 placeholders:", round(real_qty.mean(), 2),
      "-> fill value:", qty_fill)
df["quantity_sold"] = df["quantity_sold"].fillna(qty_fill)

# FLAG region and customer_id as "Unknown" instead of dropping. They are
# text, so a mean makes no sense, but the sale itself is real and its
# revenue should still count. "Unknown" keeps the row and makes the gap
# visible (it will show as its own bar in a region chart).
df["region"] = df["region"].fillna("Unknown")
df["customer_id"] = df["customer_id"].fillna("Unknown")

print("Shape after: ", df.shape)
print(df.isnull().sum())

# ---------------------------------------------------------------------------
# EXERCISE 4 - Fix types
# ---------------------------------------------------------------------------
print("\n=== Exercise 4: Fix types ===")
raw_dates = df["order_date"].copy()
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print("Dates that became NaT:", df["order_date"].isna().sum())

# Most of those NaT are REAL dates typed another way (03/14/2025,
# "March 20 2025"): pandas guessed YYYY-MM-DD from the first row. Throwing
# them away would lose real sales, so re-parse just those rows letting
# pandas read each value's own format.
nat = df["order_date"].isna()
df.loc[nat, "order_date"] = pd.to_datetime(raw_dates[nat], format="mixed",
                                           errors="coerce")
print("Recovered real dates:", nat.sum() - df["order_date"].isna().sum())
print("Still NaT (junk like TBD / unknown / 00/00/0000):",
      df["order_date"].isna().sum())
# What's left has no usable date at all, so it's treated like a missing
# order_date in Exercise 3: dropped.
df = df.dropna(subset=["order_date"])

# unit_price: strip "$" and the thousands "," then convert.
# "$1,299.00" -> 1299.0 and "-$45.00" -> -45.0 (the minus sign is kept).
df["unit_price"] = (df["unit_price"]
                    .str.replace("$", "", regex=False)
                    .str.replace(",", "", regex=False)
                    .astype(float))
df["quantity_sold"] = df["quantity_sold"].astype(int)

# The column Lab 15 charts.
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
print(df.dtypes)

# ---------------------------------------------------------------------------
# EXERCISE 5 - Check duplicates
# ---------------------------------------------------------------------------
print("\n=== Exercise 5: Check duplicates ===")
print("Duplicate rows:", df.duplicated().sum())
# A fully identical row (same order ID, date, product, price, qty,
# customer) is the same order entered twice, so it would double-count
# revenue. Keep the first copy.
df = df.drop_duplicates()
print("Shape after dropping duplicates:", df.shape)

# ---------------------------------------------------------------------------
# EXERCISE 6 - Describe
# ---------------------------------------------------------------------------
print("\n=== Exercise 6: Describe ===")
print(df.describe())

# SUSPICIOUS STATISTICS AND BUSINESS EXPLANATIONS:
# 1. quantity_sold max = 9,999 while the median is 3. No office-supply
#    customer orders 9,999 of one item in a single order; this is a
#    placeholder someone typed when they didn't know the quantity. It also
#    makes revenue's max absurd (~$60,000 for one cheap item) and doubles
#    the mean quantity (~11 vs ~5).
#    -> CLEARLY AN ERROR: dropped below.
# 2. revenue (and unit_price) have negative minimums (about -$1,775).
#    These are returns/refunds: money paid back to customers. That is real
#    business activity, so they are KEPT; dropping them would overstate
#    net revenue.
# 3. revenue mean is far above its median (and unit_price mean ~$170 vs
#    median ~$39). Most orders are cheap paper/supplies, while a few
#    furniture/electronics orders cost over $1,000, so the data is right
#    skewed. That is plausible, not an error - but it means the median is
#    the better "typical order" figure for Lab 15.
# 4. quantity_sold min = 0. A zero-quantity order could be a cancelled
#    order or a quote that was never fulfilled. It adds $0 revenue, so it
#    is harmless for totals; kept, but worth asking the sales team about.
before = len(df)
df = df[df["quantity_sold"] != 9999]
print(f"Dropped {before - len(df)} rows with quantity_sold = 9999 (placeholder).")
print(df[["unit_price", "quantity_sold", "revenue"]].describe())

# ---------------------------------------------------------------------------
# EXERCISE 7 - Save
# ---------------------------------------------------------------------------
print("\n=== Exercise 7: Save ===")
df.to_csv("data/clean_sales.csv", index=False)

check = pd.read_csv("data/clean_sales.csv")
check.info()  # order_date comes back as text: a CSV has no date type

check = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
check.info()  # now datetime64 - use this same line to load it in Lab 15
print("Final shape:", check.shape)
