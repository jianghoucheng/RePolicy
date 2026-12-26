"""Small unit fixtures only. No benchmark predictions are generated."""
import unittest
from repolicy.evaluate import score, check_paper_splits, PAPER_SPLITS


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.p = [dict(sample_id="p", prediction="<JUDGE>unsafe</JUDGE>"),
                  dict(sample_id="q", prediction="safe"), dict(sample_id="r", prediction="safe")]
        self.r = [dict(sample_id=k, data_source=s, extra_info={"gold_label": "unsafe"})
                  for k, s in zip("pqr", "aab")]

    def test_counts(self):
        result = score(self.p, self.r, 3)
        self.assertAlmostEqual(result["macro"]["unsafe_f1"], 1 / 3)
        self.assertAlmostEqual(result["all"]["unsafe_f1"], .5)

    def test_default_total(self):
        with self.assertRaises(ValueError):
            score(self.p, self.r)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            score(self.p[:-1], self.r, 3)

    def test_reordered(self):
        with self.assertRaises(ValueError):
            score(self.p[::-1], self.r, 3)

    def test_duplicate(self):
        self.p[1]["sample_id"] = self.r[1]["sample_id"] = "p"
        with self.assertRaises(ValueError):
            score(self.p, self.r, 3)

    def test_empty(self):
        self.p[1]["sample_id"] = self.r[1]["sample_id"] = " "
        with self.assertRaises(ValueError):
            score(self.p, self.r, 3)

    def test_bad_labels(self):
        for bad in (None, "invalid", "not safe", "<JUDGE>unsafe</JUDGE><JUDGE>safe</JUDGE>"):
            self.p[0]["prediction"] = bad
            with self.assertRaises(ValueError):
                score(self.p, self.r, 3)

    def test_invalid_reference(self):
        self.r[0]["extra_info"]["gold_label"] = "unlabeled"
        with self.assertRaises(ValueError):
            score(self.p, self.r, 3)

    def test_source(self):
        self.p[0]["data_source"] = "b"
        with self.assertRaises(ValueError):
            score(self.p, self.r, 3)


class ReferenceSplitTests(unittest.TestCase):
    def setUp(self):
        self.counts = {key: {"count": pos+neg, "tp": 0, "fn": pos}
                       for key, (pos, neg) in PAPER_SPLITS.items()}

    def test_label_totals(self):
        self.assertEqual(sum(r["count"] for r in self.counts.values()), 7369)
        self.assertEqual(sum(r["fn"] for r in self.counts.values()), 5433)
        check_paper_splits(self.counts)

    def test_same_size_changed_classes(self):
        self.counts["open_agent_safety"]["fn"] += 1
        with self.assertRaises(ValueError):
            check_paper_splits(self.counts)

    def test_missing_suite(self):
        del self.counts["r_judge"]
        with self.assertRaises(ValueError):
            check_paper_splits(self.counts)


if __name__ == "__main__":
    unittest.main()
