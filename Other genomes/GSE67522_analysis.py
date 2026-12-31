import pandas as pd
from scipy.stats import stats 
# from GSE63514_workflow_clean import stastical_analyses,  plot_volcano, plot_violin


LABEL_COLUMN = 'characteristics_ch1.0.hpv status'

complete_dataset = pd.read_csv("Other genomes\\GSE67522_gene_expression.csv", index_col=0)
labels_dataset = pd.read_csv("Other genomes\\GSE67522_labels.csv", index_col=0)

merged_dataset = pd.merge(complete_dataset,labels_dataset, left_index=True, right_index=True, how="inner", validate="one_to_one" )

labels = merged_dataset[LABEL_COLUMN].astype(str)
print(f'labels are {labels}')


label_check = labels[merged_dataset].isin('HPV16 Positive').astype(str) # label to be checked is cancer is TRUE for cancer samples and is given the number 1 and vice versa for normal samples

cancer, normal = complete_dataset[label_check == 1], complete_dataset[label_check == 0] # To save labels 

results = pd.DataFrame({"log2FC": cancer.mean() - normal.mean(), "p": stats.ttest_ind(cancer, normal, equal_var=False).pvalue}, index=complete_dataset.columns).dropna()
results["FDR"] = stats.false_discovery_control(results["p"])
significance = results[(results.FDR < 0.05) & (results.log2FC.abs() >= 1)] # Only keep the genes that are significantly differentially expressed between normal and cancer samples, with a log2 fold change of at least 1 and an FDR of less than 0.05
up_expression = significance[significance.log2FC > 0].sort_values("log2FC", ascending=False) # genes significantly higher in cancer than in normal.
down_expression = significance[significance.log2FC < 0].sort_values("log2FC") #genes significantly lower in cancer than in normal.
results.sort_values("FDR").to_csv("differential_genes.csv")

print(f"up regulated genes (higher in cancer samples) \n {up_expression.head(5)}\n")
print(f"down regulated genes (lower in cancer samples) \n {down_expression.head(5)}\n")
print(f"results: \n{results.head(5)}")