"""Application settings and configuration persistence."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from im_translator.core.paths import format_display_path, normalize_user_path


def detect_project_root() -> Path:
    """Resolve the repository/workspace root directory."""
    env_home = os.environ.get("IM_TRANSLATOR_HOME")
    if env_home:
        return normalize_user_path(env_home)

    cwd = Path.cwd().resolve()
    if (cwd / "packs").exists() and (cwd / "pyproject.toml").exists():
        return cwd

    pkg_root = Path(__file__).resolve().parents[3]
    if (pkg_root / "packs").exists() or (pkg_root / "pyproject.toml").exists():
        return pkg_root

    return cwd


class AppSettings(BaseModel):
    """Persistent runtime configuration for CLI and Web UI."""

    packs_dir: str = Field(default_factory=lambda: format_display_path(detect_project_root() / "packs"))
    models_dir: str = Field(default_factory=lambda: format_display_path(detect_project_root() / "models"))
    datasets_dir: str = Field(default_factory=lambda: format_display_path(detect_project_root() / "datasets"))
    device: Literal["auto", "cuda", "cpu", "dml", "mps"] = "auto"
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: str = "not-needed"
    llm_model: str = "local-model"
    default_target_lang: str = "ru"
    allow_unsafe_postprocess: bool = False
    trusted_pack_ids: list[str] = Field(default_factory=lambda: ["_example_demo", "mt_hl"])

    @property
    def effective_llm_api_key(self) -> str:
        """Return configured API key or fall back to IM_TRANSLATOR_LLM_API_KEY env var."""
        if self.llm_api_key in ("", "not-needed"):
            return os.environ.get("IM_TRANSLATOR_LLM_API_KEY") or self.llm_api_key
        return self.llm_api_key

    def masked_dump(self) -> dict[str, Any]:
        """Serialize settings with any real API key masked for UI/API responses."""
        data = self.model_dump(mode="json")
        if self.llm_api_key not in ("", "not-needed"):
            data["llm_api_key"] = "********"
        return data

    @property
    def packs_path(self) -> Path:
        return normalize_user_path(self.packs_dir, base_dir=detect_project_root())

    @property
    def models_path(self) -> Path:
        return normalize_user_path(self.models_dir, base_dir=detect_project_root())

    @property
    def datasets_path(self) -> Path:
        return normalize_user_path(self.datasets_dir, base_dir=detect_project_root())

    @property
    def templates_path(self) -> Path:
        return detect_project_root() / "docs" / "templates"


def configure_runtime_caches(settings: AppSettings, *, overwrite: bool = False) -> None:
    """Point HF Hub and PyTorch caches inside models_dir (e.g. D:\\ai\\im_Translator\\models)."""
    models_root = settings.models_path
    hf_home = str(models_root / "hf_cache")
    torch_home = str(models_root / "torch_cache")
    if overwrite:
        os.environ["HF_HOME"] = hf_home
        os.environ["TORCH_HOME"] = torch_home
    else:
        os.environ.setdefault("HF_HOME", hf_home)
        os.environ.setdefault("TORCH_HOME", torch_home)


def get_config_path() -> Path:
    env_path = os.environ.get("IM_TRANSLATOR_CONFIG")
    if env_path:
        return normalize_user_path(env_path)
    return detect_project_root() / "config.yaml"


def load_settings(config_path: Path | None = None) -> AppSettings:
    """Load AppSettings from YAML file or return defaults."""
    path = config_path or get_config_path()
    if not path.exists():
        return AppSettings()
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if raw is None:
            return AppSettings()
        return AppSettings.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"Invalid settings file '{path}': {exc}") from exc


def save_settings(settings: AppSettings, config_path: Path | None = None) -> Path:
    """Persist AppSettings to YAML file."""
    path = config_path or get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(settings.model_dump(mode="json"), fh, sort_keys=False, allow_unicode=True)
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path
