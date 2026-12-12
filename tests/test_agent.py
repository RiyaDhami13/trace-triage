import unittest
from unittest.mock import patch

import agent


class TicketClaimTests(unittest.TestCase):
    def setUp(self):
        with agent._TICKET_LOCK:
            agent._TICKET_COUNT = 0

    def test_ticket_request_detection_respects_explicit_denial(self):
        self.assertTrue(agent._ticket_requested("Please draft a ticket for the outage."))
        self.assertFalse(agent._ticket_requested("Do not create a ticket."))
        self.assertFalse(agent._ticket_requested("Please analyze the outage."))

    def test_unverified_ticket_claim_is_removed_but_safe_step_remains(self):
        answer = (
            "Likely cause: database pool pressure.\n\n"
            "**Draft Ticket ID:**\nTICKET-001\n\n"
            "**Safe Next Step:** Check connection pressure before changing limits.\n\n"
            "Please provide further details if you would like to create a real ticket."
        )
        cleaned = agent._remove_unverified_ticket_claim(answer)
        self.assertNotIn("TICKET-001", cleaned)
        self.assertNotIn("Draft Ticket ID", cleaned)
        self.assertNotIn("create a real ticket", cleaned)
        self.assertIn("Safe Next Step", cleaned)

    def test_requested_ticket_is_created_by_harness_if_model_only_claims_one(self):
        model_responses = [
            {
                "prompt_eval_count": 500,
                "eval_count": 20,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_runbook",
                                "arguments": {"query": "checkout 504 pool_timeout"},
                            }
                        }
                    ],
                },
            },
            {
                "prompt_eval_count": 500,
                "eval_count": 180,
                "message": {
                    "role": "assistant",
                    "content": (
                        "Likely cause: pool pressure, based on RB-DB-POOL-01.\n\n"
                        "**Draft Ticket ID:**\nTICKET-001\n\n"
                        "**Safe Next Step:** Verify connection pressure before changing limits."
                    ),
                },
            },
        ]
        with patch.object(agent, "_call_model", side_effect=model_responses):
            result = agent.run_agent(
                "After release 2.8, /checkout returns 504 with pool_timeout. Please draft a ticket.",
                "ticket-fallback-test",
            )

        self.assertEqual([tool["name"] for tool in result["tools"]], ["search_runbook", "create_ticket"])
        self.assertEqual(result["ticket"]["status"], "draft (in-memory only)")
        self.assertTrue(result["ticket_fallback_used"])
        self.assertNotIn("TICKET-001", result["answer"])
        self.assertIn(result["ticket"]["id"], result["answer"])
        self.assertIn("Safe Next Step", result["answer"])
        self.assertIn("not sent to a tracker", result["answer"])

    def test_ticket_tool_is_hidden_and_blocked_without_a_request(self):
        seen_tool_names = []

        def fake_model(model, messages, tools):
            seen_tool_names.append([tool["function"]["name"] for tool in tools])
            if len(seen_tool_names) == 1:
                return {
                    "prompt_eval_count": 100,
                    "eval_count": 10,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "create_ticket",
                                    "arguments": {
                                        "title": "Unexpected ticket",
                                        "severity": "high",
                                        "summary": "Should not be created.",
                                        "related_runbook_ids": [],
                                    },
                                }
                            }
                        ],
                    },
                }
            return {
                "prompt_eval_count": 120,
                "eval_count": 30,
                "message": {
                    "role": "assistant",
                    "content": "TICKET-001 was created. The report needs a runbook check.",
                },
            }

        with patch.object(agent, "_call_model", side_effect=fake_model):
            result = agent.run_agent("Please analyze the synthetic checkout outage.", "no-ticket-test")

        self.assertTrue(all("create_ticket" not in names for names in seen_tool_names))
        self.assertIsNone(result["ticket"])
        self.assertEqual(result["tools"], [])
        self.assertNotIn("TICKET-001", result["answer"])

    def test_model_ticket_call_is_linked_to_search_and_false_claims_are_removed(self):
        model_responses = [
            {
                "prompt_eval_count": 300,
                "eval_count": 20,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_runbook",
                                "arguments": {"query": "invoice worker 504 pool_timeout"},
                            }
                        }
                    ],
                },
            },
            {
                "prompt_eval_count": 350,
                "eval_count": 35,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "create_ticket",
                                "arguments": {
                                    "title": "Invoice worker 504",
                                    "severity": "high",
                                    "summary": "Check the synthetic incident.",
                                    "related_runbook_ids": [],
                                },
                            }
                        }
                    ],
                },
            },
            {
                "prompt_eval_count": 400,
                "eval_count": 50,
                "message": {
                    "role": "assistant",
                    "content": "No tool calls are needed at this time. A ticket has been created for further investigation.",
                },
            },
        ]
        with patch.object(agent, "_call_model", side_effect=model_responses):
            result = agent.run_agent(
                "Synthetic invoice worker queue is growing and checkout returns 504. Please draft a ticket.",
                "ticket-tool-test",
            )

        self.assertEqual([tool["name"] for tool in result["tools"]], ["search_runbook", "create_ticket"])
        self.assertEqual(
            set(result["ticket"]["related_runbook_ids"]),
            {"RB-WORKER-BURST-02", "RB-DB-POOL-01"},
        )
        self.assertFalse(result["ticket_fallback_used"])
        self.assertNotIn("No tool calls", result["answer"])
        self.assertNotIn("has been created", result["answer"])
        self.assertIn("Verified local ticket draft", result["answer"])


if __name__ == "__main__":
    unittest.main()
