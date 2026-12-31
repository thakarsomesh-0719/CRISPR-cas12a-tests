import GEOparse
import pandas
from GEOparse.GEOTypes import GSE

SERIES_ID = "GSE67522"
EXPRESSION_FILE = f"{SERIES_ID}_gene_expression.csv"
LABELED_FILE = f"{SERIES_ID}_labeled.csv"
LABEL_SOURCE_COLUMN = "title"
TITLE_SEPARATOR = "-"


def load_sample_information(series_id):
    series = GEOparse.get_GEO(geo=series_id, destdir="geo_cache")
    assert isinstance(series, GSE)
    return series.phenotype_data


def show_possible_label_columns(sample_information):
    for column_name in sample_information.columns:
        if column_name.startswith(("title", "source_name", "characteristics")):
            print(column_name, sample_information[column_name].unique()[:10])


def add_labels(expression_table, sample_information):
    unmatched_samples = expression_table.index.difference(sample_information.index)
    assert unmatched_samples.empty, f"Samples without information: {list(unmatched_samples[:5])}"
    matched_titles = sample_information.loc[expression_table.index, LABEL_SOURCE_COLUMN]
    return expression_table.assign(label=matched_titles.str.split(TITLE_SEPARATOR).str[0])


def main():
    sample_information = load_sample_information(SERIES_ID)
    show_possible_label_columns(sample_information)
    expression_table = pandas.read_csv(EXPRESSION_FILE, index_col=0)
    labeled_table = add_labels(expression_table, sample_information)
    print(labeled_table["label"].value_counts())
    labeled_table.to_csv(LABELED_FILE)


if __name__ == "__main__":
    main()