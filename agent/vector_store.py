import sqlite3
import numpy as np
from dataclasses import dataclass
from typing import Protocol

def normalize(embedding: list[float]) -> np.ndarray:
    vector = np.array(embedding, dtype=np.float32)

    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Invalid vector dimensions")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Invalid vector values")

    norm = np.linalg.norm(vector)

    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Invalid vector norm")

    return vector / norm


@dataclass
class MemoryRecord:
    id: str
    user_id: str
    content: str
    embedding: list[float]
    embedding_model: str
    timestamp: str


@dataclass
class SearchResult:
    record: MemoryRecord
    score: float


class VectorStore(Protocol):

    def add(self, record: MemoryRecord) -> None:
        ...

    def search(
        self,
        user_id: str,
        query_embedding: list[float],
        embedding_model: str,
        top_k: int = 5,
        threshold: float = 0.3
    ) -> list[SearchResult]:
        ...



class SQLiteVectorStore:

    def __init__(self, db_path: str = "agent.db"):
        self.connection = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_model TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        """)

        self.connection.commit()


    def add(self, record: MemoryRecord) -> None:

        binary = normalize(record.embedding).astype(np.float32).tobytes()

        self.connection.execute("""
            INSERT INTO memories (
                id, user_id, content,
                embedding, embedding_model, timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            record.id,
            record.user_id,
            record.content,
            binary,
            record.embedding_model,
            record.timestamp
        ))

        self.connection.commit()


    def search(
    self,
    user_id: str,
    query_embedding: list[float],
    embedding_model: str,
    top_k: int = 5,
    threshold: float = 0.3
) -> list[SearchResult]:

        if top_k <= 0:
            return []

        query = normalize(query_embedding)

        cursor = self.connection.execute("""
            SELECT id, user_id, content,
                embedding, embedding_model, timestamp
            FROM memories
            WHERE user_id = ? AND embedding_model = ?
        """, (user_id, embedding_model))

        rows = cursor.fetchall()
        results = []

        for row in rows:
            vector = np.frombuffer(row[3], dtype=np.float32)

            if vector.shape != query.shape:
                raise ValueError("Embedding dimension mismatch")

            score = float(np.clip(np.dot(query, vector), -1, 1))

            if score >= threshold:
                record = MemoryRecord(
                    id=row[0],
                    user_id=row[1],
                    content=row[2],
                    embedding=vector.tolist(),
                    embedding_model=row[4],
                    timestamp=row[5]
                )

                results.append(SearchResult(record, score))

        results.sort(key=lambda result: result.score, reverse=True)

        return results[:top_k]
