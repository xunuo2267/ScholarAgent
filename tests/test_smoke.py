"""Offline dependency smoke checks, not Agent/business acceptance tests."""
import socket
import unittest
from unittest.mock import patch
from typing import TypedDict

class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.block = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        self.block.start()
        self.addCleanup(self.block.stop)

    def test_package(self):
        import scholaragent
        self.assertEqual(scholaragent.__version__, "0.0.0")

    def test_pydantic(self):
        from pydantic import BaseModel, ConfigDict, ValidationError
        class Value(BaseModel):
            model_config = ConfigDict(extra="forbid", strict=True)
            value: int
        self.assertEqual(Value(value=1).value, 1)
        with self.assertRaises(ValidationError):
            Value(value="1")

    def test_openai_import(self):
        from openai import OpenAI
        self.assertTrue(callable(OpenAI))  # no client or credentials are constructed

    def test_langgraph(self):
        from langgraph.graph import StateGraph, START, END
        class State(TypedDict):
            value: int
        graph = StateGraph(State)
        graph.add_node("increment", lambda state: {"value": state["value"] + 1})
        graph.add_edge(START, "increment")
        graph.add_edge("increment", END)
        self.assertEqual(graph.compile().invoke({"value": 1}), {"value": 2})

if __name__ == "__main__":
    unittest.main()
