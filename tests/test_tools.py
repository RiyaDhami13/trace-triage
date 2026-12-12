import unittest

import agent


class LocalToolTests(unittest.TestCase):
    def setUp(self):
        with agent._TICKET_LOCK:
            agent._TICKET_COUNT = 0

    def test_pool_timeout_search_finds_database_runbook(self):
        result = agent.search_runbook("checkout 504 pool_timeout after deploy")
        ids = [item["id"] for item in result["matches"]]
        self.assertIn("RB-DB-POOL-01", ids)

    def test_search_returns_at_most_two_matches(self):
        result = agent.search_runbook("database timeout deploy worker cache")
        self.assertLessEqual(len(result["matches"]), 2)
        self.assertTrue(result["matches"])

    def test_ticket_is_local_validated_and_filters_unknown_runbooks(self):
        ticket = agent.create_ticket(
            title="Checkout pool timeouts",
            severity="high",
            summary="Check connection pressure and worker concurrency.",
            related_runbook_ids=["RB-DB-POOL-01", "not-a-real-runbook"],
        )
        self.assertEqual(ticket["id"], "TT-0001")
        self.assertEqual(ticket["status"], "draft (in-memory only)")
        self.assertEqual(ticket["related_runbook_ids"], ["RB-DB-POOL-01"])
        with self.assertRaises(ValueError):
            agent.create_ticket("bad", "urgent", "bad severity", [])


if __name__ == "__main__":
    unittest.main()
