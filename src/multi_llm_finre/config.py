from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

from .schemas import RunConfig

_ENV_PATTERN = re.compile(r"^\$\{([A-Z0-9_]+)\}$")


def _resolve_env_style_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    m = _ENV_PATTERN.match(value.strip())
    if not m:
        return value
    env_name = m.group(1)
    env_value = os.getenv(env_name)
    if env_value is None:
        raise ValueError(f"Environment variable '{env_name}' is not set.")
    return env_value


def _resolve_secret(cfg: dict, field_name: str = 'api_key') -> str | None:
    if field_name in cfg and cfg[field_name] not in (None, ''):
        return _resolve_env_style_value(cfg[field_name])

    env_name = cfg.get(f'{field_name}_env')
    if env_name:
        env_value = os.getenv(env_name)
        if env_value is None:
            raise ValueError(f"Environment variable '{env_name}' required for '{field_name}' is not set.")
        return env_value

    return None


def _resolve_mapping_values(data: Any) -> Any:
    if isinstance(data, dict):
        return {k: _resolve_mapping_values(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_resolve_mapping_values(v) for v in data]
    return _resolve_env_style_value(data)


def _resolve_agent_secrets(data: dict) -> dict:
    agents = data.get('agents', {}) or {}
    for agent_name, agent_cfg in agents.items():
        model_cfg = (agent_cfg or {}).get('model', {}) or {}
        resolved_api_key = _resolve_secret(model_cfg, 'api_key')
        if resolved_api_key is not None:
            model_cfg['api_key'] = resolved_api_key
        agents[agent_name]['model'] = model_cfg
    data['agents'] = agents
    return data


def load_run_config(path: str | Path) -> RunConfig:
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}

    data = _resolve_mapping_values(data)
    data = _resolve_agent_secrets(data)
    return RunConfig.model_validate(data)
