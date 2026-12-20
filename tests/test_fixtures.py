"""Check the inputs to the manual ReWord experiment."""
import csv
import io
import unittest
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures")


class ImportFixtures(unittest.TestCase):
    def read_cards(self, filename, expected_count):
        text = (FIXTURES / filename).read_text(encoding="utf-8")
        rows = list(csv.reader(io.StringIO(text), delimiter=";", strict=True))
        self.assertEqual(len(rows), expected_count)
        serialized = io.StringIO()
        csv.writer(serialized, delimiter=";", quoting=csv.QUOTE_ALL,
                   lineterminator="\n").writerows(rows)
        self.assertEqual(text.rstrip("\n"), serialized.getvalue().rstrip("\n"))
        for row in rows:
            self.assertEqual(len(row), 7)
            self.assertTrue(all(field.strip() for field in row))
            self.assertRegex(row[1], r"^\[.+\]$")
        cards = {row[0]: row for row in rows}
        self.assertEqual(len(cards), expected_count)
        return cards

    def test_pilot(self):
        pilot = self.read_cards("ReWord-Pilot.csv", 3)
        self.assertEqual(set(pilot), {
            "to follow up on", "to walk someone through something", "to double-check"
        })
        self.assertIn("pickup time", pilot["to double-check"][5])

    def test_merge_inputs(self):
        pilot = self.read_cards("ReWord-Pilot.csv", 3)
        merge = self.read_cards("ReWord-Merge-Test.csv", 4)
        self.assertEqual(set(merge), set(pilot) | {"to push back a meeting"})
        changed_columns = {
            key: [n for n, (a, b) in enumerate(zip(row, merge[key]), 1) if a != b]
            for key, row in pilot.items()
        }
        self.assertEqual(changed_columns, {
            "to follow up on": [],
            "to walk someone through something": [3],
            "to double-check": [6, 7],
        })
