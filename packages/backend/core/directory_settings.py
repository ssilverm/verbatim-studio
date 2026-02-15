"""Directory path settings with DB persistence.

Allows users to override MEDIA_DIR and MODELS_DIR via the Settings UI.
Follows the same pattern as transcription_settings.py.
"""

import logging
from pathlib import Path

from sqlalchemy import select

from core.config import settings
from persistence.database import get_session_factory
from persistence.models import Setting

logger = logging.getLogger(__name__)

SETTING_KEY = "directory_paths"

# Capture the defaults computed at startup (before any DB override).
# These are the values from env vars / platform defaults.
_default_media_dir: Path = settings.MEDIA_DIR
_default_models_dir: Path = settings.MODELS_DIR


async def load_directory_overrides() -> dict[str, str]:
    """Read directory overrides from the DB.

    Returns dict with keys 'media_dir' and/or 'models_dir' (only those
    that have been explicitly set by the user).
    """
    try:
        async with get_session_factory()() as session:
            result = await session.execute(
                select(Setting).where(Setting.key == SETTING_KEY)
            )
            setting = result.scalar_one_or_none()
            if setting and setting.value:
                return setting.value
    except Exception:
        logger.warning("Failed to read directory settings from DB", exc_info=True)
    return {}


async def apply_directory_overrides() -> None:
    """Load overrides from DB and mutate the settings singleton.

    Called once at startup (after init_db) and again whenever the user
    saves new directory preferences via the API.
    """
    overrides = await load_directory_overrides()

    if overrides.get("media_dir"):
        settings.MEDIA_DIR = Path(overrides["media_dir"])
    else:
        settings.MEDIA_DIR = _default_media_dir

    if overrides.get("models_dir"):
        settings.MODELS_DIR = Path(overrides["models_dir"])
    else:
        settings.MODELS_DIR = _default_models_dir

    settings.ensure_directories()
    logger.info(
        "Directory settings applied — MEDIA_DIR=%s, MODELS_DIR=%s",
        settings.MEDIA_DIR,
        settings.MODELS_DIR,
    )


def get_directory_info() -> dict:
    """Return current effective paths, defaults, and custom flags."""
    return {
        "data_dir": str(settings.DATA_DIR),
        "media_dir": str(settings.MEDIA_DIR),
        "models_dir": str(settings.MODELS_DIR),
        "media_dir_is_custom": settings.MEDIA_DIR != _default_media_dir,
        "models_dir_is_custom": settings.MODELS_DIR != _default_models_dir,
        "media_dir_default": str(_default_media_dir),
        "models_dir_default": str(_default_models_dir),
    }


async def save_directory_settings(data: dict[str, str | None]) -> dict:
    """Persist directory overrides to DB, then apply them.

    Pass an empty string for a key to reset it to the default.
    Returns the updated directory info dict.
    """
    async with get_session_factory()() as session:
        result = await session.execute(
            select(Setting).where(Setting.key == SETTING_KEY)
        )
        setting = result.scalar_one_or_none()
        current = dict(setting.value) if setting and setting.value else {}

        # Merge updates
        for key in ("media_dir", "models_dir"):
            if key in data:
                value = data[key]
                if value:  # non-empty string → set override
                    current[key] = value
                else:  # empty string → clear override (reset to default)
                    current.pop(key, None)

        if setting:
            setting.value = current
        else:
            setting = Setting(key=SETTING_KEY, value=current)
            session.add(setting)

        await session.commit()

    await apply_directory_overrides()
    return get_directory_info()
