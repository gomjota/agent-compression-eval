import unittest

from agent_compression_eval.schema import validate_arguments

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "date": {"type": "string"},
        "time": {"type": "string"},
        "field": {"type": "string", "enum": ["title", "date", "time"]},
        "count": {"type": "integer"},
    },
    "required": ["title", "date", "time"],
}


class SchemaValidationTests(unittest.TestCase):
    def test_valid_arguments(self):
        args = {"title": "Meeting", "date": "2027-01-12", "time": "10:00"}
        self.assertEqual(validate_arguments(args, SCHEMA), [])

    def test_missing_required_argument(self):
        errors = validate_arguments({"title": "Meeting"}, SCHEMA)
        self.assertIn("missing_required_argument:date", errors)
        self.assertIn("missing_required_argument:time", errors)

    def test_unexpected_argument(self):
        args = {
            "title": "Meeting",
            "date": "2027-01-12",
            "time": "10:00",
            "extra": "x",
        }
        self.assertEqual(
            validate_arguments(args, SCHEMA), ["unexpected_argument:extra"]
        )

    def test_type_mismatch(self):
        args = {"title": "Meeting", "date": 20270112, "time": "10:00"}
        self.assertEqual(
            validate_arguments(args, SCHEMA),
            ["argument_type_mismatch:date"],
        )

    def test_enum_and_integer(self):
        args = {
            "title": "Meeting",
            "date": "2027-01-12",
            "time": "10:00",
            "field": "color",
            "count": "3",
        }
        errors = validate_arguments(args, SCHEMA)
        self.assertIn("argument_not_in_enum:field", errors)
        self.assertIn("argument_type_mismatch:count", errors)


if __name__ == "__main__":
    unittest.main()
