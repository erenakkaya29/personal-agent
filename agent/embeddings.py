from typing import Protocol


class EmbeddingProvider(Protocol):

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...



class OpenAIEmbeddingProvider:

    def __init__(self, client, model="text-embedding-3-small"):
        self.client = client
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Implementasyonu sen yaz
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        vectors = []
        for i in range(len(response.data)):
            vectors.append(response.data[i].embedding)

        return vectors