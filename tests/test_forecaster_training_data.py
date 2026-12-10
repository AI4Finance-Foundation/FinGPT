import pytest

from fingpt.FinGPT_Forecaster.training_data import validate_training_rows


class Dataset:
    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0])

    def select_columns(self, columns):
        return [{field: row[field] for field in columns} for row in self.rows]


def test_valid_training_rows():
    validate_training_rows(Dataset([{"prompt": " News ", "answer": "Up"}]), "train")


@pytest.mark.parametrize(("split", "field", "value"), [
    ("train", "answer", None),
    ("test", "prompt", " \t"),
    ("test", "answer", 123),
])
def test_invalid_field_reports_split_and_original_row(split, field, value):
    valid = {"prompt": "News", "answer": "Up"}
    dataset = Dataset([valid, {**valid, field: value}])

    with pytest.raises(ValueError, match=rf"{split} split row 1: '{field}'"):
        validate_training_rows(dataset, split)


def test_missing_column():
    with pytest.raises(ValueError, match="train split is missing required column 'answer'"):
        validate_training_rows(Dataset([{"prompt": "News"}]), "train")
