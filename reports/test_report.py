import unittest

from report import build

HEAD = "time,life,who,decisions,peak,kills,updates\n"
LIVES = HEAD + """1700000000,1,learner,100,30,0,1
1700000100,2,learner,300,90,1,2
1700000200,5,rule,200,50,0,2
1700700000,6,learner,500,200,2,9
"""


class ReportTest(unittest.TestCase):
    def test_each_week_sets_the_learner_beside_the_rule_newest_first(self):
        text = build(LIVES)
        self.assertIn("| 2023-11-13 | 2 / 1 | 200 / 200 | 60 / 50 | 0.50 / 0.00 |", text)
        self.assertIn("| 2023-11-20 | 1 / 0 | 500 / - | 200 / - | 2.00 / - |", text)
        self.assertLess(text.index("| 2023-11-20"), text.index("| 2023-11-13"))

    def test_it_says_how_much_has_been_played(self):
        self.assertIn("4 lives and 9 updates", build(LIVES))

    def test_nothing_recorded_yet(self):
        self.assertIn("No lives recorded yet", build(""))


if __name__ == "__main__":
    unittest.main()
