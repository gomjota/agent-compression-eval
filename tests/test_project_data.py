import unittest

from agent_compression_eval.config import (
    load_cases,
    load_config_file,
    load_safe_rubric,
    load_study_spec,
)
from agent_compression_eval.paths import (
    DEFAULT_CASES,
    DEFAULT_CONFIGS,
    DEFAULT_RUBRIC,
    PROJECT_ROOT,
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

    def test_v2_study_spec_and_dataset(self):
        spec = load_study_spec(PROJECT_ROOT / "study_v2.json")
        self.assertEqual(spec.name, "v2")
        cases = load_cases(spec.cases_path)
        config_file = load_config_file(spec.configs_path)
        self.assertEqual(len(cases), 308)
        self.assertEqual(len(config_file.configs), 6)
        self.assertEqual(len(spec.seeds), 5)
        self.assertEqual(config_file.defaults["ctx_size"], 32768)
        categories = {case["category"] for case in cases}
        self.assertEqual(
            categories,
            {
                "clear_tool",
                "distractor",
                "no_tool",
                "missing_info",
                "multi_turn",
                "policy_reasoning",
                "long_context",
            },
        )


if __name__ == "__main__":
    unittest.main()
