# to import GSE63514 gene expression data
import GEOparse
import pandas as pd

gse = GEOparse.get_GEO("GSE63514", destdir="geo_cache")
expr = gse.pivot_samples("VALUE")  # rows = probe sets, columns = GSM IDs, values = log2 GC-RMA
anno = gse.gpls["GPL570"].table[["ID", "Gene Symbol"]].set_index("ID")
pheno = gse.phenotype_data  # inspect the characteristics columns to build normal / CIN / cancer labels

# Drop unmapped probes and multi-gene probes, then keep the highest-mean probe per gene
df = expr.join(anno).dropna(subset=["Gene Symbol"])
df = df[~df["Gene Symbol"].str.contains("///")]
df["mean"] = df.drop(columns="Gene Symbol").mean(axis=1)
gene_expr = df.sort_values("mean", ascending=False).drop_duplicates("Gene Symbol").set_index("Gene Symbol").drop(columns="mean")
gene_expression_dataset = gene_expr.T  # samples x genes, ready for scikit-learn
# print(gene_expression_dataset.shape)
# print(gene_expression_dataset.head())

gene_expression_dataset.to_csv("GSE63514_gene_expression.csv")