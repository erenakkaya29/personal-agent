def register_text(registry):

    @registry.tool
    def count_words(text: str) -> int:
        """Count the number of words in a text."""

        return len(text.split())
