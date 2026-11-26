"""Request bodies for the API (pydantic validates them and generates the OpenAPI docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Compound = Literal["SOFT", "MEDIUM", "HARD"]


class SessionRef(BaseModel):
    year: int = Field(ge=2018, le=2030)
    round: int = Field(ge=1, le=30)
    session: str = "Q"


class LapRef(SessionRef):
    driver: str | None = None          # None = session's fastest lap
    lap: int | None = None             # None = that driver's fastest lap


class CompareRequest(LapRef):
    ref_driver: str | None = None      # None = session's fastest lap
    ref_lap: int | None = None


class ErsOverrides(BaseModel):
    """'What if' changes to the preset's energy rules. Any subset; unset fields keep the preset."""
    mgu_k_kw: float | None = Field(default=None, ge=50, le=600)
    harvest_limit_mj: float | None = Field(default=None, ge=0.5, le=15)
    soc_window_mj: float | None = Field(default=None, ge=0.5, le=10)
    taper_start_kmh: float | None = Field(default=None, ge=150, le=400)
    taper_end_kmh: float | None = Field(default=None, ge=160, le=420)

    @model_validator(mode="after")
    def _taper_in_order(self):
        if self.taper_start_kmh is not None and self.taper_end_kmh is not None \
                and self.taper_end_kmh <= self.taper_start_kmh:
            raise ValueError("taper_end_kmh must be higher than taper_start_kmh")
        return self


class ErsRequest(LapRef):
    preset: Literal["2022-2025", "2026"] | None = None   # None = choose from the season
    mode: Literal["race", "quali"] = "race"
    overrides: ErsOverrides | None = None


class DegradationRequest(BaseModel):
    circuit: str
    season: int = 2025
    track_temp: float = 35.0
    air_temp: float = 25.0
    max_life: int = Field(default=45, ge=5, le=80)


class CurrentStateIn(BaseModel):
    laps_completed: int = Field(ge=1)
    compound: Compound
    tyre_age: int = Field(ge=0)
    used_compounds: list[Compound] = []
    sc_now: bool = False       # a safety car / VSC is out: a stop this lap is cheap


class StrategyRequest(DegradationRequest):
    total_laps: int = Field(ge=10, le=90)
    pit_loss: float | None = Field(default=None, ge=5, le=60)   # None = measured value for circuit
    max_stops: int = Field(default=3, ge=1, le=3)
    compounds: list[Compound] = ["SOFT", "MEDIUM", "HARD"]
    window_tolerance: float = Field(default=0.5, ge=0, le=5)
    current: CurrentStateIn | None = None
    deg_scale: dict[str, float] | None = None   # per-compound multiplier on degradation (from uploaded stints)
