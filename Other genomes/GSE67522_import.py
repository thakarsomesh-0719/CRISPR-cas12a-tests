import GEOparse

gse = GEOparse.get_GEO(geo="GSE67522")

# 1. Create the expression matrix (probes as rows, samples as columns)
expression_df = gse.pivot_samples('VALUE')
print(expression_df.head())

# 2. Extract sample metadata (clinical info, treatments, phenotypes)
phenotype_df = gse.phenotype_data
print(phenotype_df[['title', 'source_name_ch1']].head())

# 3. Inspect series-level metadata
print("Title:", gse.metadata['title'][0])
print("Summary:", gse.metadata['summary'][0])

# Check which platform ID(s) are in the series
print(gse.gpls.keys())  # e.g., dict_keys(['GPL8300'])

# Get the annotation table for that platform
gpl_id = list(gse.gpls.keys())[0]
annot_df = gse.gpls[gpl_id].table

# View available annotation columns (commonly 'ID' and 'Gene Symbol')
print(annot_df.columns)

# Merge gene symbols with your expression data
merged_df = expression_df.merge(
    annot_df[['ID','Symbol']], 
    left_index=True, 
    right_on='ID'
)
print(merged_df.head(10))
merged_df.to_csv("GSE67522_gene_expression_1")