"""Shared request validation for REST and the canary router."""
from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Delivery(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    distance_km: Annotated[float, Field(ge=0.1, le=500)]
    n_stops: Annotated[int, Field(ge=1, le=60)]
    hour: Annotated[int, Field(ge=0, le=23)]
    weekday: Annotated[int, Field(ge=0, le=6)]
    traffic_index: Annotated[float, Field(ge=0, le=1)]
    rain: Annotated[int, Field(ge=0, le=1)]
    weight_kg: Annotated[float, Field(gt=0, le=1000)]

    @model_validator(mode="after")
    def check_route(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: long distance with too many stops")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: Annotated[list[Delivery], Field(min_length=1, max_length=500)]

