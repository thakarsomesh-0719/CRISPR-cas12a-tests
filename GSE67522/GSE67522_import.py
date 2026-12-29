import GEOparse
import numpy as np
from GEOparse.GEOTypes import GSE

gse = GEOparse.get_GEO(geo="GSE67522", destdir="geo_cache")
assert isinstance(gse, GSE)  # tells VS Code this is a series, which clears the attribute warnings

expr = gse.pivot_samples("VALUE")  # rows = probes, columns = GSM IDs
print("value range:", expr.min().min(), expr.max().max())
if expr.max().max() > 50:
    expr = np.log2(expr.clip(lower=0) + 1)

symbols = gse.gpls["GPL10558"].table.set_index("ID")["Symbol"]  # this platform calls the column "Symbol"
probes = expr.join(symbols).dropna(subset=["Symbol"])

# keep the probe with the highest mean for each gene
best = probes.drop(columns="Symbol").mean(axis=1).sort_values(ascending=False).index
gene_expression_dataset = probes.loc[best].drop_duplicates("Symbol").set_index("Symbol").T  # samples x genes
print(gene_expression_dataset.shape)
gene_expression_dataset.to_csv("GSE67522_gene_expression.csv")

pheno = gse.phenotype_data
label_cols = ["title"] + [c for c in pheno.columns if c.startswith("characteristics")]
print(pheno[label_cols].to_string())
pheno[label_cols].to_csv("GSE67522_labels.csv")
print("GSE67522 phenotype data saved to GSE67522_labels.csv")