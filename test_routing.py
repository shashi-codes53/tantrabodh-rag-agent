import unittest
from agent import app

class TestGraphRouting(unittest.TestCase):

    def test_out_of_scope_route(self):
        initial_state = {
            "question": "Please issue a full refund for my subscription.",
            "retry_count": 0,
            "warnings": []
        }
        result = app.invoke(initial_state)
        self.assertEqual(result["final_output"]["classification"], "out_of_scope")

    def test_clarification_route(self):
        initial_state = {
            "question": "Data sync is not working.",
            "retry_count": 0,
            "warnings": []
        }
        result = app.invoke(initial_state)
        self.assertEqual(result["final_output"]["classification"], "requires_clarification")

# CRITICAL: This block MUST be present at the bottom of the file
if __name__ == "__main__":
    unittest.main(verbosity=2)