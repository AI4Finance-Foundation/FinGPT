"""Validate the text fields required by Forecaster fine-tuning."""


def validate_training_rows(dataset, split):
    for field in ("prompt", "answer"):
        if field not in dataset.column_names:
            raise ValueError(f"{split} split is missing required column {field!r}.")

    for index, row in enumerate(dataset.select_columns(["prompt", "answer"])):
        for field, value in row.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{split} split row {index}: {field!r} must be a non-blank string. "
                    "Check the output of the data preparation step."
                )
