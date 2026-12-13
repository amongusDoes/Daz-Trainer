import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def _parse_int_set(raw: str) -> set[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part.lstrip("-").isdigit():
            ids.add(int(part))
    return ids


def _parse_optional_int(raw: str) -> int | None:
    val = raw.strip()
    if val and val.lstrip("-").isdigit():
        return int(val)
    return None


@dataclass(frozen=True)
class Config:
    bot_name: str = "DaZ (Trainer)"
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    trainer_bot_token: str = field(
        default_factory=lambda: (
            os.getenv("TRAINER_BOT_TOKEN", "").strip()
            or os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        )
    )
    training_chat_id: int | None = field(
        default_factory=lambda: _parse_optional_int(os.getenv("TRAINING_CHAT_ID", ""))
    )
    train_auto_start: bool = field(
        default_factory=lambda: os.getenv("TRAIN_AUTO_START", "true").lower()
        in {"1", "true", "yes", "on"}
    )
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "").strip()
    )
    daz_url: str = field(
        default_factory=lambda: os.getenv("DAZ_URL", "").strip().rstrip("/")
    )
    daz_secret: str = field(
        default_factory=lambda: os.getenv("DAZ_SECRET", "").strip()
    )
    github_token: str = field(
        default_factory=lambda: os.getenv("GITHUB_TOKEN", "").strip()
    )
    daz_repo: str = field(
        default_factory=lambda: os.getenv("DAZ_REPO", "amongusDoes/Daz").strip()
    )
    render_api_key: str = field(
        default_factory=lambda: os.getenv("RENDER_API_KEY", "").strip()
    )
    render_service_id: str = field(
        default_factory=lambda: os.getenv("RENDER_SERVICE_ID", "srv-dcd36140916s73b6rodg").strip()
    )
    owner_ids: set[int] = field(
        default_factory=lambda: _parse_int_set(os.getenv("OWNER_IDS", ""))
    )
    workspace_dir: Path = field(
        default_factory=lambda: Path(os.getenv("WORKSPACE_DIR", "./workspace")).resolve()
    )
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("DB_PATH", "./trainer_data.db")).resolve()
    )

    def validate(self) -> None:
        if not self.trainer_bot_token:
            raise ValueError("TRAINER_BOT_TOKEN (or TELEGRAM_BOT_TOKEN) is required in .env")
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
