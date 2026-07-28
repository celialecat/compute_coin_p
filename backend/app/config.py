from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


def _backend_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_deployment_path() -> str:
    return str(_backend_root().parent / "contracts" / "deployments" / "local.json")


def default_contracts_root() -> str:
    return str(_backend_root().parent / "contracts")


def default_cors_origins() -> list[str]:
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


class Settings(BaseModel):
    rpc_url: str = Field(default="http://localhost:8545")
    oracle_private_key: str = Field(
        default="0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
    )
    deployment_path: str = Field(default_factory=default_deployment_path)
    contracts_root: str = Field(default_factory=default_contracts_root)
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    cors_origins: list[str] = Field(default_factory=default_cors_origins)

    @classmethod
    def from_env(cls) -> Settings:
        cors_origins = os.getenv("CORS_ORIGINS")
        data = {
            "rpc_url": os.getenv("RPC_URL", "http://localhost:8545"),
            "oracle_private_key": os.getenv(
                "ORACLE_PRIVATE_KEY",
                "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",
            ),
            "deployment_path": os.getenv("COMPUTE_COIN_DEPLOYMENT", default_deployment_path()),
            "contracts_root": os.getenv("COMPUTE_COIN_CONTRACTS_ROOT", default_contracts_root()),
            "api_host": os.getenv("COMPUTE_COIN_API_HOST", "127.0.0.1"),
            "api_port": int(os.getenv("COMPUTE_COIN_API_PORT", "8000")),
            "cors_origins": (
                [origin.strip() for origin in cors_origins.split(",") if origin.strip()]
                if cors_origins
                else default_cors_origins()
            ),
        }
        return cls.model_validate(data)
