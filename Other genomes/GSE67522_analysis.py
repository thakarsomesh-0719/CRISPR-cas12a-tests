import pandas as pd 

gene_expression = pd.read_csv("GSE67522_gene_expression.csv", index_col=0)

LABEL_COLUMN = "characteristics_ch1.0.hpv status"

print(gene_expression[LABEL_COLUMN].value_counts()) #To check the different samples on the dataset and print them along with their counts
labels = gene_expression[LABEL_COLUMN].astype(str)
dataset_unlabelled = gene_expression.drop(columns=LABEL_COLUMN).select_dtypes("number").dropna(axis=1) #as the label_column holds the labels remove them to prevent cheating and drop na to drop not numeric columns
