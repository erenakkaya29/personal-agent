import unittest
from agent.memory import MemoryManager

class TestMemoryManager(unittest.TestCase):

    def setUp(self):
        self.memory = MemoryManager()

    def test_add_message(self):
        self.memory.add_message("user1", "session1", "user", "Hello")

        history = self.memory.get_history("user1", "session1")

        self.assertEqual(history, [{"role": "user", "content": "Hello"}])

    def test_user_isolation(self):
    # Implementasyonu sen yaz
        self.memory.add_message("user1", "session1", "user", "benim adim eren")
        self.memory.add_message("user2", "session1", "user", "benim adim ahmet")

        history1 = self.memory.get_history("user1", "session1")
        history2 = self.memory.get_history("user2", "session1")

        self.assertEqual(history1, [{"role": "user", "content": "benim adim eren"}])
        self.assertEqual(history2, [{"role": "user", "content": "benim adim ahmet"}])


    def test_sliding_window(self):
        for i in range(1,31):
            self.memory.add_message("user1", "session1", "user", f"Message {i}")

        history = self.memory.get_history("user1", "session1",limit=5
        )

        self.assertEqual(len(history), 5)
        self.assertEqual(history[0], {"role": "user", "content": "Message 26"})
        self.assertEqual(history[-1], {"role": "user", "content": "Message 30"})

    def test_session_isolation(self):
        self.memory.add_message("u1", "s1", "user", "A")
        self.memory.add_message("u1", "s2", "user", "B")

        self.assertEqual(
            self.memory.get_history("u1", "s1"),
            [{"role": "user", "content": "A"}]
        )
        self.assertEqual(
            self.memory.get_history("u1", "s2"),
            [{"role": "user", "content": "B"}]
        )

    def test_empty_history(self):
        self.assertEqual(
            self.memory.get_history("u1", "s1"), []
        )

    def test_history_copy(self):
        self.memory.add_message("u1", "s1", "user", "A")

        history = self.memory.get_history("u1", "s1")
        history[0]["content"] = "B"

        self.assertEqual(
            self.memory.get_history("u1", "s1")[0]["content"],
            "A"
        )

    def test_invalid_limit(self):
        self.memory.add_message("u1", "s1", "user", "A")

        for limit in [0, -1]:
            self.assertEqual(
                self.memory.get_history("u1", "s1", limit),
                []
            )