from pathlib import Path

import pandas as pd

from css_das.evaluation import leader_misclassification
from scripts.prepare_reproduction import load_release


ARCHIVE = Path("data/raw/replication_data_code.zip")


def test_released_ms_rows_are_normalized():
    # The paper filter is applied after the raw-row smoke limit; the first
    # few raw rows can therefore all be excluded. Use a larger smoke sample
    # and assert that the normalized filtered result is non-empty.
    frame = load_release(ARCHIVE, "ms", nrows=100)
    assert list(frame.columns) == [
        "document_id",
        "text",
        "country",
        "year",
        "observed_class",
        "observed_edi",
        "speaker",
    ]
    assert 0 < len(frame) <= 100
    assert set(frame["observed_class"]) <= {"democratic", "authoritarian"}


def test_leader_errors_are_grouped_by_direction():
    frame = pd.DataFrame(
        {
            "speaker": ["A", "A", "B"],
            "observed_class": ["democratic", "authoritarian", "authoritarian"],
            "predicted_class": ["authoritarian", "democratic", "authoritarian"],
        }
    )
    result = leader_misclassification(frame)
    assert result["total_errors"] == 2
    assert {row["speaker"] for row in result["by_leader"]} == {"A"}
