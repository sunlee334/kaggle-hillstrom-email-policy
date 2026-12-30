"""Compare the live policy capacity with the Lean integer model."""
import csv
from pathlib import Path

import pytest

from study import contact_count


def test_contact_count_against_lean():
    with Path(__file__).with_name("budget_vectors.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 24 + 256
    for row in rows:
        n, percent, expected = (int(row[name]) for name in ("n", "percent", "expected"))
        if expected < 0:
            with pytest.raises(ValueError):
                contact_count(n, percent)
        else:
            assert contact_count(n, percent) == expected, row
