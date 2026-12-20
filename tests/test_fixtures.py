"""Check the inputs to the manual ReWord experiment."""

import csv
import io
import re
import unittest
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures")
FIELD_COUNT = 7


class ImportFixtures(unittest.TestCase):
    @staticmethod
    def read_cards(filename: str, expected_count: int) -> dict[str, list[str]]:
        text = (FIXTURES / filename).read_text(encoding="utf-8")
        rows = list(csv.reader(io.StringIO(text), delimiter=";", strict=True))
        assert len(rows) == expected_count
        serialized = io.StringIO()
        csv.writer(
            serialized, delimiter=";", quoting=csv.QUOTE_ALL, lineterminator="\n"
        ).writerows(rows)
        assert text.rstrip("\n") == serialized.getvalue().rstrip("\n")
        for row in rows:
            assert len(row) == FIELD_COUNT
            assert all(field.strip() for field in row)
            assert re.fullmatch(r"\[.+\]", row[1])
        cards = {row[0]: row for row in rows}
        assert len(cards) == expected_count
        return cards

    def test_pilot(self) -> None:
        pilot = self.read_cards("ReWord-Pilot.csv", 3)
        assert set(pilot) == {
            "to follow up on",
            "to walk someone through something",
            "to double-check",
        }
        assert "pickup time" in pilot["to double-check"][5]

    def test_merge_inputs(self) -> None:
        pilot = self.read_cards("ReWord-Pilot.csv", 3)
        merge = self.read_cards("ReWord-Merge-Test.csv", 4)
        assert set(merge) == set(pilot) | {"to push back a meeting"}
        changed_columns = {
            key: [i + 1 for i, field in enumerate(row) if field != merge[key][i]]
            for key, row in pilot.items()
        }
        expected: dict[str, list[int]] = {
            "to follow up on": [],
            "to walk someone through something": [3],
            "to double-check": [6, 7],
        }
        assert changed_columns == expected
