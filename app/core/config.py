from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    postgres_db: str
    postgres_user: str
    postgres_password: str
    postgres_host: str
    postgres_port: int = 5432
    # The legacy HTTP extractor remains available, but the application can run
    # entirely locally with a Hugging Face token-classification model.
    ner_api_url: str | None = None
    ner_provider: str = "bertimbau-lenerbr"
    ner_model_name: str = "pierreguillou/ner-bert-base-cased-pt-lenerbr"
    ner_device: str = "cuda"
    # OCR runs in a dedicated GPU service.  Keeping it out of this process
    # avoids loading Paddle CUDA libraries alongside PyTorch CUDA libraries.
    ocr_provider: str = "remote-api"
    ocr_api_url: str = "https://ocrbertcar.chatbotintegracar.online"
    ocr_timeout_seconds: float = 180.0

    @property
    def database_url(self):
        return f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"

    class Config:
        env_file = ".env"

settings = Settings()
