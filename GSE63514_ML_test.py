import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline


gene_expression = pd.read_csv("GSE63514_labeled.csv", index_col=0)

LABEL_COLUMN = "label"
NORMAL = ["Normal"]
CANCER = ["Cancer"]

# print(gene_expression.shape) 
# To check general shape of the data
# print(gene_expression[LABEL_COLUMN].value_counts()) #To check the different samples on the dataset and print them along with their counts
labels = gene_expression[LABEL_COLUMN].astype(str)
dataset_unlabelled = gene_expression.drop(columns=LABEL_COLUMN).select_dtypes("number").dropna(axis=1) #as the label_column holds the labels remove them to prevent cheating and drop na to drop not numeric columns

# The data is already log2 transformed, check source paper (log transformation is done to normalize the difference between the datapoints)

filter_out_CIN = labels.isin(NORMAL + CANCER) # Only keep the normal and cancer samples for a basic machine learning model, CIN samples are held out for Step 8
dataset_non_CIN = dataset_unlabelled[filter_out_CIN]
label_check = labels[filter_out_CIN].isin(CANCER).astype(int) # label to be checked is cancer is TRUE for cancer samples and is given the number 1 and vice versa for normal samples
print(f"normal: {(label_check == 0).sum()}\ncancer: {(label_check == 1).sum()} \n")
assert label_check.nunique() == 2, "Fix NORMAL and CANCER to match the value_counts output"

# Step 4: difference per gene, Welch t-test and FDR correction to find the differentially expressed genes between normal and cancer samples
# difference per gene is as it suggests 
# Welch t-test is test done to see if the differences between the means of two groups are statistically significant or not
# FDR correction is done to correct for multiple testing, as we are testing thousands of genes at once, we need to correct for the fact that some of them will be significant by chance alone

cancer, normal = dataset_non_CIN[label_check == 1], dataset_non_CIN[label_check == 0] # To save labels 
results = pd.DataFrame({"log2FC": cancer.mean() - normal.mean(), "p": stats.ttest_ind(cancer, normal, equal_var=False).pvalue}, index=dataset_non_CIN.columns).dropna()
results["FDR"] = stats.false_discovery_control(results["p"])
significance = results[(results.FDR < 0.05) & (results.log2FC.abs() >= 1)] # Only keep the genes that are significantly differentially expressed between normal and cancer samples, with a log2 fold change of at least 1 and an FDR of less than 0.05
up_expression = significance[significance.log2FC > 0].sort_values("log2FC", ascending=False) # genes significantly higher in cancer than in normal.
down_expression = significance[significance.log2FC < 0].sort_values("log2FC") #genes significantly lower in cancer than in normal.
results.sort_values("FDR").to_csv("differential_genes.csv")

print(f"up regulated genes (higher in cancer samples) \n {up_expression.head(5)}\n")
print(f"down regulated genes (lower in cancer samples) \n {down_expression.head(5)}\n")

print(f"results: \n{results.head(5)}") # To check

#log2FC (log2 fold change) is cancer average minus normal average. Positive means higher in cancer, negative means lower
# p: the t-test result for that gene alone.
# FDR (false discovery rate): the corrected value, and the one to filter on. all are based on statistical tests

colour = np.where(results.index.isin(up_expression.index), "red", np.where(results.index.isin(down_expression.index), "blue", "grey"))
# to save the colour of the points in the volcano plot, red for upregulated genes, blue for downregulated genes and grey for non-significant genes
plt.figure(figsize=(8, 6))
plt.scatter(results.log2FC, -np.log10(results.FDR), c=colour, s=6)
for gene, row in pd.concat([up_expression.head(5), down_expression.head(5)]).iterrows():
    plt.annotate(gene, (row.log2FC, -np.log10(row.FDR)), fontsize=8)
plt.xlabel("log2 fold change (cancer vs normal)")
plt.ylabel("-log10 FDR")
plt.savefig("volcano.png", dpi=200)
# plt.show()

top = list(up_expression.head(5).index) + list(down_expression.head(5).index) # Draw violin plots of the top 5 up and top 5 down genes
if top:
    fig, axes = plt.subplots(1, len(top), figsize=(3 * len(top), 4), squeeze=False)
    for ax, gene in zip(axes[0], top):
        ax.violinplot([normal[gene], cancer[gene]], showmedians=True)
        ax.set_xticks([1, 2], ["Normal", "Cancer"])
        ax.set_title(gene)
    plt.savefig("violin.png", dpi=200)
    # plt.show()

pcs_result = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(dataset_unlabelled))
print(f"pcs results \n{pcs_result[0:5]}") 
plt.figure(figsize=(7, 6))
for name in labels.unique():
    m = (labels == name).to_numpy()
    plt.scatter(pcs_result[m, 0], pcs_result[m, 1], label=name)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.savefig("pca.png", dpi=200)
# plt.show()

training_values = dataset_unlabelled[filter_out_CIN]
print(f"Training values shape: {training_values.shape}, Label check shape: {label_check.shape}")

# Step 7: classifier, gene selection sits inside the pipeline so the test folds never influence it
model = make_pipeline(SelectKBest(f_classif, k=50), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scores = cross_validate(model, training_values, label_check, cv=cv, scoring=["balanced_accuracy", "roc_auc"])
print("balanced accuracy:", scores["test_balanced_accuracy"].mean().round(3))
print("ROC AUC:", scores["test_roc_auc"].mean().round(3))

# Step 8: score the held-out samples (CIN1 to CIN3) with the normal vs cancer model
model.fit(training_values, label_check)
if (~filter_out_CIN).any():
    held = pd.DataFrame({"stage": labels[~filter_out_CIN], "cancer_score": model.predict_proba(dataset_unlabelled[~filter_out_CIN])[:, 1]})
    print(held.groupby("stage").cancer_score.describe())