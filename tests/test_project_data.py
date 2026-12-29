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
)


class ProjectDataTests(unittest.TestCase):
    def test_dataset_and_configs_are_consistent(self):
        cases = load_cases(DEFAULT_CASES)
        config_file = load_config_file(DEFAULT_CONFIGS)
        extras = load_safe_rubric(DEFAULT_RUBRIC)
        self.assertEqual(len(cases), 308)
        self.assertEqual(len(config_file.configs), 6)
        self.assertEqual(config_file.baseline, "ref-f16kv")
        self.assertEqual(config_file.defaults["ctx_size"], 32768)
        case_ids = {case["id"] for case in cases}
        self.assertTrue(set(extras).issubset(case_ids))
        names = {config.name for config in config_file.configs}
        self.assertIn(config_file.baseline, names)
        for case in cases:
            self.assertIn("category", case)
            self.assertRegex(case["id"], r"^[a-z0-9-]+$")
            if case["expected"] is not None:
                tool_names = {tool["function"]["name"] for tool in case["tools"]}
                self.assertIn(case["expected"]["name"], tool_names)

    def test_default_study_spec(self):
        spec = load_study_spec()
        self.assertEqual(spec.name, "study")
        self.assertEqual(len(spec.seeds), 5)
        self.assertEqual(spec.stage_a_run, "greedy")
        self.assertEqual(spec.stage_b_run_prefix, "sampling-")
        self.assertEqual(spec.stage_c_repeat_run, "greedy-repeat")
        cases = load_cases(spec.cases_path)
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
