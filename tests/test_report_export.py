import unittest

from report_export import build_executive_pdf


class ExecutivePDFTests(unittest.TestCase):
    def test_builds_arabic_report_with_embedded_font_and_table(self):
        report = (
            "## \u0627\u0644\u0645\u0644\u062e\u0635 \u0627\u0644\u062a\u0646\u0641\u064a\u0630\u064a\n\n"
            "- \u062a\u062d\u0633\u0651\u0646 **\u0631\u0636\u0627 \u0627\u0644\u0645\u0633\u062a\u062e\u062f\u0645\u064a\u0646**.\n\n"
            "| \u0627\u0644\u0628\u0646\u062f | \u0627\u0644\u0646\u062a\u064a\u062c\u0629 |\n"
            "|---|---|\n"
            "| \u0627\u0644\u062a\u0642\u064a\u064a\u0645 | 4.2 / 5 |"
        )

        pdf = build_executive_pdf(
            report,
            "\u0631\u0635\u062f",
            "\u0641\u0644\u0633\u0637\u064a\u0646",
            27,
        )

        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertIn(b"/FontFile2", pdf)
        self.assertGreater(len(pdf), 5_000)


if __name__ == "__main__":
    unittest.main()
