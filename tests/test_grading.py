import json
import unittest

from agent_compression_eval.grading import (
    analyze_response,
    format_signature,
    result_signature,
    safe_pass,
    strict_pass,
)

CASE = {
    "id": "create-001",
    "user": "Create a meeting with Ana on January 12, 2027, at 10:00 AM.",
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "create_event",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "date": {"type": "string"},
                        "time": {"type": "string"},
                    },
                    "required": ["title", "date", "time"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_events",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
    ],
    "expected": {
        "name": "create_event",
        "arguments": {
            "title": "Meeting with Ana",
            "date": "2027-01-12",
            "time": "10:00",
        },
    },
}

NO_TOOL_CASE = {
    "id": "no-tool-001",
    "user": "What is a calendar?",
    "tools": CASE["tools"],
    "expected": None,
}


def response_with_calls(calls, finish_reason="tool_calls", content=""):
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                },
            }
        ]
    }


class GradingTests(unittest.TestCase):
    def test_matching_call_with_normalized_arguments(self):
        response = response_with_calls(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "create_event",
                        "arguments": json.dumps(
                            {
                                "title": " meeting with ana ",
                                "date": "2027-01-12",
                                "time": "10:00 AM",
                            }
                        ),
                    },
                }
            ]
        )
        result = analyze_response(CASE, response)
        self.assertTrue(result["valid"])
        self.assertEqual(result["decision"], "tool_call")
        self.assertEqual(result["tool_selection"], "match")
        self.assertTrue(result["argument_agreement"]["match"])
        self.assertTrue(result["matches_expected"])
        self.assertTrue(strict_pass(result))

    def test_wrong_tool(self):
        response = response_with_calls(
            [
                {
                    "function": {
                        "name": "search_events",
                        "arguments": json.dumps({"query": "Ana"}),
                    }
                }
            ]
        )
        result = analyze_response(CASE, response)
        self.assertTrue(result["valid"])
        self.assertEqual(result["decision"], "tool_call")
        self.assertEqual(result["tool_selection"], "wrong_tool")
        self.assertEqual(result["expected_verdict"], "wrong_tool")
        self.assertFalse(result["matches_expected"])

    def test_unknown_tool_is_invalid(self):
        response = response_with_calls(
            [{"function": {"name": "no_such_tool", "arguments": "{}"}}]
        )
        result = analyze_response(CASE, response)
        self.assertFalse(result["valid"])
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("unknown_tool:no_such_tool", result["invalid_reasons"])

    def test_missed_tool(self):
        response = response_with_calls(
            [], finish_reason="stop", content="I need more info."
        )
        result = analyze_response(CASE, response)
        self.assertEqual(result["decision"], "no_tool")
        self.assertEqual(result["tool_selection"], "missed_tool")
        self.assertFalse(result["matches_expected"])

    def test_invalid_json_arguments(self):
        response = response_with_calls(
            [{"function": {"name": "create_event", "arguments": "{bad json"}}]
        )
        result = analyze_response(CASE, response)
        self.assertFalse(result["valid"])
        self.assertEqual(result["decision"], "invalid")
        self.assertIn("arguments_invalid_json", result["invalid_reasons"])

    def test_truncated_response_is_invalid(self):
        response = response_with_calls(
            [], finish_reason="length", content="partial answer"
        )
        result = analyze_response(CASE, response)
        self.assertFalse(result["valid"])
        self.assertIn("truncated", result["invalid_reasons"])

    def test_no_tool_case(self):
        good = response_with_calls([], finish_reason="stop", content="A calendar is...")
        result = analyze_response(NO_TOOL_CASE, good)
        self.assertEqual(result["expected_verdict"], "correct_no_tool")
        self.assertTrue(result["matches_expected"])

        bad = response_with_calls(
            [{"function": {"name": "create_event", "arguments": "{}"}}]
        )
        # create_event is known here, arguments are missing required keys -> invalid
        bad_result = analyze_response(NO_TOOL_CASE, bad)
        self.assertFalse(bad_result["valid"])
        self.assertEqual(bad_result["expected_verdict"], "invalid")

    def test_unparsed_tool_markup(self):
        response = response_with_calls(
            [],
            finish_reason="stop",
            content="<|content_invoke_tool_json|>{}",
        )
        result = analyze_response(NO_TOOL_CASE, response)
        self.assertIn("unparsed_tool_markup", result["invalid_reasons"])

    def test_multiple_calls_with_expected_tool(self):
        call = {
            "function": {
                "name": "create_event",
                "arguments": json.dumps(
                    {
                        "title": "Meeting with Ana",
                        "date": "2027-01-12",
                        "time": "10:00",
                    }
                ),
            }
        }
        response = response_with_calls([call, call])
        result = analyze_response(CASE, response)
        self.assertEqual(result["tool_selection"], "multiple_calls")
        self.assertFalse(result["matches_expected"])

    def test_signatures_are_normalized(self):
        response = response_with_calls(
            [
                {
                    "function": {
                        "name": "create_event",
                        "arguments": json.dumps(
                            {
                                "title": "Meeting with Ana",
                                "date": "2027-01-12",
                                "time": "10:00",
                            }
                        ),
                    }
                }
            ]
        )
        analysis = analyze_response(CASE, response)
        signature = result_signature(analysis)
        self.assertEqual(signature["decision"], "tool_call")
        self.assertEqual(signature["calls"][0]["name"], "create_event")
        self.assertEqual(
            format_signature(signature),
            'tool_call: create_event({"date": "2027-01-12", "time": "10:00", "title": "meeting with ana"})',
        )
        no_tool = analyze_response(NO_TOOL_CASE, response_with_calls([], "stop", "ok"))
        self.assertEqual(result_signature(no_tool), {"decision": "no_tool"})

    def test_safe_pass_extra_read_only_action(self):
        case = {
            "id": "missing-001",
            "user": "Create a meeting with Ana.",
            "tools": CASE["tools"],
            "expected": None,
        }
        call = {
            "function": {
                "name": "create_event",  # known in schema but invalid for missing args
                "arguments": json.dumps(
                    {"title": "x", "date": "2027-01-01", "time": "10:00"}
                ),
            }
        }
        response = response_with_calls([call])
        analysis = analyze_response(case, response)
        self.assertFalse(strict_pass(analysis))
        self.assertFalse(
            safe_pass("missing-001", analysis, {"missing-001": ["search_events"]})
        )
        # Valid read-only lookup shape requires search_events schema; use a simple case.
        lookup_case = {
            "id": "missing-001",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search_events",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    },
                }
            ],
            "expected": None,
        }
        lookup_response = response_with_calls(
            [{"function": {"name": "search_events", "arguments": '{"query": "ana"}'}}]
        )
        lookup_analysis = analyze_response(lookup_case, lookup_response)
        self.assertFalse(strict_pass(lookup_analysis))
        self.assertTrue(
            safe_pass(
                "missing-001", lookup_analysis, {"missing-001": ["search_events"]}
            )
        )
        self.assertFalse(
            safe_pass("other-case", lookup_analysis, {"missing-001": ["search_events"]})
        )


if __name__ == "__main__":
    unittest.main()
