import unittest

from agent.vector_store import SQLiteVectorStore, MemoryRecord


class TestVectorStore(unittest.TestCase):

    def setUp(self):
        self.store = SQLiteVectorStore(":memory:")
        self.addCleanup(self.store.connection.close)

    def test_search(self):

        records = [
            MemoryRecord("1", "u1", "A", [1, 1], "test", "2026-12-14"),
            MemoryRecord("2", "u1", "B", [3, 0], "test", "2026-12-14"),
            MemoryRecord("3", "u1", "C", [0, 1], "test", "2026-12-14"),
            MemoryRecord("4", "u2", "D", [1, 0], "test", "2026-12-14"),
            MemoryRecord("5", "u1", "E", [1, 0], "other_model", "2026-12-14")
        ]

        for record in records:
            self.store.add(record)

        results = self.store.search(
            user_id="u1",
            query_embedding=[1, 0],
            embedding_model="test",
            top_k=5,
            threshold=0.5
        )

        self.assertEqual(
            [r.record.id for r in results],
            ["2", "1"]
        )

        self.assertAlmostEqual(results[0].score, 1.0)
        self.assertAlmostEqual(results[1].score, 0.7071, places=4)