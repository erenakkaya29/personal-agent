import sqlite3
from typing import Protocol
from copy import deepcopy


class Storage(Protocol):

    def add_message(
        self, user_id: str, session_id: str,
        role: str, content: str
    ) -> None: ...

    def get_history(
        self, user_id: str, session_id: str,
        limit: int
    ) -> list[dict]: ...


class SQLiteStorage:

    def __init__(self, db_path: str = "agent.db"):
        self.connection = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        self.connection.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

        self.connection.commit()

    def add_message(
        self, user_id: str, session_id: str,
        role: str, content: str
    ) -> None:

        self.connection.execute("""
            INSERT INTO messages (user_id, session_id, role, content)
            VALUES (?, ?, ?, ?)
        """, (user_id, session_id, role, content))

        self.connection.commit()


    def get_history(
        self, user_id: str, session_id: str,
        limit: int
    ) -> list[dict]:

        if limit <= 0:
            return[]

        cursor = self.connection.execute("""
            SELECT role, content
            FROM messages
            WHERE user_id = ? AND session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,(user_id,session_id,limit))

        rows = cursor.fetchall()

        return [
            {"role": role,"content": content}
            for role, content in reversed(rows)
        ]
        

class InMemoryStorage:
    def __init__(self):
        self._sessions = {}

    def add_message(self, user_id: str, session_id: str,
                    role: str, content: str):

        # Implementasyonu sen yaz
        if user_id not in self._sessions:
            self._sessions[user_id] = {}
        if session_id not in self._sessions[user_id]:
            self._sessions[user_id][session_id] = []
        self._sessions[user_id][session_id].append({"role": role, "content": content})

    def get_history(self, user_id: str, session_id: str, limit: int = 20):
        if limit <= 0:
            return []

        return deepcopy(
            self._sessions.get(user_id, {}).get(session_id, [])[-limit:]
            )