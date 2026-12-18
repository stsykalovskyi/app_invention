from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

DEFAULT_UDP_HOST = "127.0.0.1"
DEFAULT_UDP_PORT = 9001

# Ordered binary packet layout (20 little-endian float32 = 80 bytes):
# Timestamp(1) + Position(3) + Attitude(4) + Velocity(3) + Gyro(3) + Input(4) + Battery(2)
DEFAULT_STREAM_FORMAT: List[str] = [
    "Timestamp",
    "Position",
    "Attitude",
    "Velocity",
    "Gyro",
    "Input",
    "Battery",
]


@dataclass(frozen=True)
class GameProfile:
    key: str
    title: str
    appdata_dir: Path
    steam_dir: Path
    workshop_appid: str
    udp_port: int = DEFAULT_UDP_PORT

    @property
    def telemetry_config_path(self) -> Path:
        return self.appdata_dir / "TelemetryConfiguration.json"

    @property
    def track_search_dirs(self) -> List[Path]:
        dirs = [
            self.appdata_dir / "Tracks",
            self.appdata_dir / "Races",
            self.steam_dir / "Tracks",
        ]
        # Check Steam workshop folders across common roots
        steam_root = self.steam_dir.parent.parent
        dirs.append(steam_root / "workshop" / "content" / self.workshop_appid)
        dirs.append(
            Path(r"C:\Program Files (x86)\Steam\steamapps\workshop\content")
            / self.workshop_appid
        )
        return dirs

    @property
    def recordings_dir(self) -> Path:
        return self.appdata_dir / "Recordings"


def _local_low() -> Path:
    userprofile = Path(os.environ.get("USERPROFILE", str(Path.home())))
    return userprofile / "AppData" / "LocalLow" / "LuGus Studios"


def _find_steam_game_dir(folder_name: str, env_var: str) -> Path:
    """Locate a Liftoff Steam install directory via env override or common Steam library roots."""
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    candidates = [
        Path(r"C:\Program Files (x86)\Steam\steamapps\common") / folder_name,
        Path(r"C:\Program Files\Steam\steamapps\common") / folder_name,
        Path(r"C:\SteamLibrary\steamapps\common") / folder_name,
        Path(r"D:\SteamLibrary\steamapps\common") / folder_name,
        Path(r"E:\SteamLibrary\steamapps\common") / folder_name,
        Path(r"F:\SteamLibrary\steamapps\common") / folder_name,
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


def get_game_profiles() -> Dict[str, GameProfile]:
    base_local = _local_low()
    return {
        "liftoff": GameProfile(
            key="liftoff",
            title="Liftoff: FPV Drone Racing",
            appdata_dir=base_local / "Liftoff",
            steam_dir=_find_steam_game_dir("Liftoff", "LIFTOFF_STEAM_DIR"),
            workshop_appid="410340",
            udp_port=9001,
        ),
        "micro": GameProfile(
            key="micro",
            title="Liftoff: Micro Drones",
            appdata_dir=base_local / "Liftoff Micro Drones",
            steam_dir=_find_steam_game_dir("Liftoff Micro Drones", "LIFTOFF_MICRO_STEAM_DIR"),
            workshop_appid="1432320",
            udp_port=9002,
        ),
    }


def build_telemetry_config(host: str = DEFAULT_UDP_HOST, port: int = DEFAULT_UDP_PORT) -> dict:
    return {
        "EndPoint": f"{host}:{port}",
        "StreamFormat": list(DEFAULT_STREAM_FORMAT),
    }


def install_telemetry_config(game_key: str = "liftoff") -> Path:
    profiles = get_game_profiles()
    if game_key not in profiles:
        raise ValueError(f"Unknown game '{game_key}'. Choose from: {list(profiles)}")
    profile = profiles[game_key]
    profile.appdata_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_telemetry_config(port=profile.udp_port)
    out_path = profile.telemetry_config_path
    out_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return out_path


TRACKS_OUTPUT_DIR = Path(__file__).resolve().parent / "tracks"
