from .storage import Storage, InMemoryStorage


class MemoryManager:

    def __init__(self, storage: Storage | None = None):
        self.storage = (
            storage if storage is not None
            else InMemoryStorage()
        )

    def add_message(self, user_id: str, session_id: str,
                    role: str, content: str):

        self.storage.add_message(
            user_id, session_id, role, content
        )

    def get_history(self, user_id: str, session_id: str,
                    limit: int = 20):

        if limit <= 0:
            return []

        return self.storage.get_history(
            user_id, session_id, limit
        )