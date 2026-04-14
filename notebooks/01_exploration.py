# notebooks/01_exploration.py
# ============================================================
# Convert to Jupyter notebook with: jupytext --to notebook 01_exploration.py
# Or paste cells directly into Jupyter
#
# This notebook shows how to explore the data interactively
# before committing to the production pipeline.
# ============================================================

# %% [markdown]
# # Credit Risk — Exploratory Data Analysis
# This notebook explores the UCI Credit Card dataset and validates
# our feature engineering decisions before they go into production.

# %% Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, "..")

from src.utils import load_config
from src.ingestion.data_loader import DataIngestion
from src.validation.data_validator import DataValidator

plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_columns", 50)

# %% Load data
config = load_config()
df = DataIngestion(config).run()
print(f"Shape: {df.shape}")
df.head()

# %% Target distribution
target = "default_payment_next_month"
dist = df[target].value_counts()
print(f"Default rate: {df[target].mean():.1%}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(["No Default", "Default"], dist.values, color=["#4CAF50", "#F44336"])
axes[0].set_title("Target Distribution (Count)")
axes[1].pie(dist.values, labels=["No Default", "Default"],
            colors=["#4CAF50", "#F44336"], autopct="%1.1f%%")
axes[1].set_title("Target Distribution (%)")
plt.suptitle("Class Imbalance: Only 22% Defaults", fontsize=14)
plt.tight_layout()
plt.show()

# %% Payment history analysis
pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

fig, ax = plt.subplots(figsize=(12, 5))
for col in pay_cols:
    default_rates = df.groupby(col)[target].mean()
    ax.plot(default_rates.index, default_rates.values, marker="o", label=col)
ax.set_xlabel("Payment Status (months delayed)")
ax.set_ylabel("Default Rate")
ax.set_title("Default Rate by Payment Delay (each line = 1 month)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% Credit utilization vs default
df["credit_utilization"] = (
    df["BILL_AMT1"] / df["LIMIT_BAL"].replace(0, np.nan)
).fillna(0).clip(0, 3)

bins = pd.cut(df["credit_utilization"], bins=10)
util_default = df.groupby(bins)[target].mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(range(len(util_default)), util_default.values, color="#2196F3")
ax.set_xticks(range(len(util_default)))
ax.set_xticklabels([str(b) for b in util_default.index], rotation=45)
ax.set_xlabel("Credit Utilization Bucket")
ax.set_ylabel("Default Rate")
ax.set_title("Higher Credit Utilization → Higher Default Rate")
plt.tight_layout()
plt.show()

# %% Correlation heatmap
numeric_cols = df.select_dtypes(include=np.number).columns[:15]
corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Key Observations
# 1. **Class imbalance**: 78/22 split — need scale_pos_weight or SMOTE
# 2. **Payment delays are the strongest predictor** — even 1 month late doubles default risk
# 3. **Credit utilization > 100%** is a strong risk signal
# 4. **Bill amounts are highly correlated** — consider aggregating
# 5. **Demographics have weak direct signal** — mainly useful in interactions
