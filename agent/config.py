from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    model: str = "gpt-6-luna"
    reasoning_effort: str = "low"
    max_output_tokens: int = 1000
    max_iterations: int = 5
    instructions: str = (
        "Sen bir personal AI assistant'sın. Her zaman Türkçe cevap ver. "
        "Cevaplarını kısa ve anlaşılır tut. Bilmediğin bilgileri uydurma."
    )

    def __post_init__(self):
        if self.max_iterations < 1 or self.max_output_tokens < 1:
            raise ValueError("Iteration and output limits must be positive.")
