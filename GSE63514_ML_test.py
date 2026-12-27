# this is a test script for me to understand the GSE63514 dataset and how to carry out basic analysis on it.

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

gene_expression = pd.read_csv("GSE63514_labeled.csv", index_col=0)
LABEL_COLUMN = "label"
NORMAL = ["Normal"]
CANCER = ["Cancer"]

X = gene_expression.drop(columns=LABEL_COLUMN).select_dtypes("number").dropna(axis=1)

labels = gene_expression[LABEL_COLUMN].astype(str)

keep = labels.isin(NORMAL + CANCER)
Xb = X[keep]
y = labels[keep].isin(CANCER).astype(int)
print("normal:", (y == 0).sum(), "cancer:", (y == 1).sum())
assert y.nunique() == 2, "Fix NORMAL and CANCER to match the value_counts output"

# Step 4: difference per gene, Welch t-test and FDR correction
cancer, normal = Xb[y == 1], Xb[y == 0]
res = pd.DataFrame({"log2FC": cancer.mean() - normal.mean(), "p": stats.ttest_ind(cancer, normal, equal_var=False).pvalue}, index=X.columns).dropna()
res["FDR"] = stats.false_discovery_control(res["p"])
sig = res[(res.FDR < 0.05) & (res.log2FC.abs() >= 1)]
up = sig[sig.log2FC > 0].sort_values("log2FC", ascending=False)
down = sig[sig.log2FC < 0].sort_values("log2FC")
print(f"up: {len(up)}  down: {len(down)}")
print("\nTop 20 up\n", up.head(20))
print("\nTop 20 down\n", down.head(20))
res.sort_values("FDR").to_csv("differential_genes.csv")

# Step 4: difference per gene, Welch t-test and FDR correction
cancer, normal = Xb[y == 1], Xb[y == 0]
res = pd.DataFrame({"log2FC": cancer.mean() - normal.mean(), "p": stats.ttest_ind(cancer, normal, equal_var=False).pvalue}, index=X.columns).dropna()
res["FDR"] = stats.false_discovery_control(res["p"])
sig = res[(res.FDR < 0.05) & (res.log2FC.abs() >= 1)]
up = sig[sig.log2FC > 0].sort_values("log2FC", ascending=False)
down = sig[sig.log2FC < 0].sort_values("log2FC")
print(f"up: {len(up)}  down: {len(down)}")
print("\nTop 20 up\n", up.head(20))
print("\nTop 20 down\n", down.head(20))
res.sort_values("FDR").to_csv("differential_genes.csv")

colour = np.where(res.index.isin(up.index), "red", np.where(res.index.isin(down.index), "blue", "grey"))
plt.figure(figsize=(8, 6))
plt.scatter(res.log2FC, -np.log10(res.FDR), c=colour, s=6)
for gene, row in pd.concat([up.head(5), down.head(5)]).iterrows():
    plt.annotate(gene, (row.log2FC, -np.log10(row.FDR)), fontsize=8)
plt.xlabel("log2 fold change (cancer vs normal)")
plt.ylabel("-log10 FDR")
plt.savefig("volcano.png", dpi=200)


# Step 6: violin plots of the top 3 up and top 3 down genes, then PCA of the samples
top = list(up.head(3).index) + list(down.head(3).index)
if top:
    fig, axes = plt.subplots(1, len(top), figsize=(3 * len(top), 4), squeeze=False)
    for ax, gene in zip(axes[0], top):
        ax.violinplot([normal[gene], cancer[gene]], showmedians=True)
        ax.set_xticks([1, 2], ["Normal", "Cancer"])
        ax.set_title(gene)
    plt.tight_layout()
    plt.savefig("violin.png", dpi=200)
    plt.show()
