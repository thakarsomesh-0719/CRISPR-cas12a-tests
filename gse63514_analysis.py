import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# EDIT THESE: your file (rows = samples, columns = genes plus one label column) and the exact label values
FILE = "GSE63514_labeled.csv"
LABEL_COL = "label"
NORMAL = ["Normal"]
CANCER = ["Cancer"]

# Step 1: load and check
df = pd.read_csv(FILE, index_col=0)
print(df.shape)
print(df[LABEL_COL].value_counts())
labels = df[LABEL_COL].astype(str)
X = df.drop(columns=LABEL_COL).select_dtypes("number").dropna(axis=1)

# Step 2: log2 transform only if the values are still on the raw scale
if X.max().max() > 50:
    X = np.log2(X.clip(lower=0) + 1)

# Step 3: keep normal and cancer only, CIN samples are held out for Step 8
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

# Step 5: volcano plot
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

pcs = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
plt.figure(figsize=(7, 6))
for name in labels.unique():
    m = (labels == name).to_numpy()
    plt.scatter(pcs[m, 0], pcs[m, 1], label=name)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.savefig("pca.png", dpi=200)

# Step 7: classifier, gene selection sits inside the pipeline so the test folds never influence it
model = make_pipeline(SelectKBest(f_classif, k=50), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scores = cross_validate(model, Xb, y, cv=cv, scoring=["balanced_accuracy", "roc_auc"])
print("balanced accuracy:", scores["test_balanced_accuracy"].mean().round(3))
print("ROC AUC:", scores["test_roc_auc"].mean().round(3))

# Step 8: score the held-out samples (CIN1 to CIN3) with the normal vs cancer model
model.fit(Xb, y)
if (~keep).any():
    held = pd.DataFrame({"stage": labels[~keep], "cancer_score": model.predict_proba(X[~keep])[:, 1]})
    print(held.groupby("stage").cancer_score.describe())

plt.show()
