import unittest

from agent_compression_eval.config import (
    load_cases,
    load_config_file,
    load_safe_rubric,
)
from agent_compression_eval.paths import (
    DEFAULT_CASES,
    DEFAULT_CONFIGS,
    DEFAULT_RUBRIC,
)


class ProjectDataTests(unittest.TestCase):
    def test_dataset_and_configs_are_consistent(self):
        cases = load_cases(DEFAULT_CASES)
        config_file = load_config_file(DEFAULT_CONFIGS)
        extras = load_safe_rubric(DEFAULT_RUBRIC)
        self.assertEqual(len(cases), 49)
        self.assertEqual(len(config_file.configs), 6)
        self.assertEqual(config_file.baseline, "ref-f16kv")
        case_ids = {case["id"] for case in cases}
        self.assertTrue(set(extras).issubset(case_ids))
        names = {config.name for config in config_file.configs}
        self.assertIn(config_file.baseline, names)
        for case in cases:
            self.assertIn("category", case)
            if case["expected"] is not None:
                tool_names = {tool["function"]["name"] for tool in case["tools"]}
                self.assertIn(case["expected"]["name"], tool_names)


if __name__ == "__main__":
    unittest.main()
