"""Public API contracts, shared with service-level validation."""

from __future__ import annotations

from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


class SearchBody(RequestModel):
    query: StrictStr


class LoginRequest(RequestModel):
    username: Annotated[StrictStr, Field(max_length=256)]
    password: Annotated[StrictStr, Field(max_length=256, repr=False)]


Username = Annotated[StrictStr, Field(pattern=r"^[a-zA-Z0-9_.-]{3,40}$")]
Password = Annotated[StrictStr, Field(min_length=12, max_length=256, repr=False)]


class CreateUser(RequestModel):
    username: Username
    password: Password
    role: Literal[2] | None = 2

    @field_validator("username", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class DeleteUser(RequestModel):
    username: Username

    @field_validator("username", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class ResetPassword(DeleteUser):
    new_password: Password


class ChangePassword(RequestModel):
    current_password: Annotated[StrictStr, Field(max_length=256, repr=False)]
    new_password: Password


class EmptyBody(RequestModel):
    pass


class SourceFields(RequestModel):
    source_id: Annotated[StrictStr, Field(pattern=r"^[a-zA-Z0-9:_-]{1,128}$")]
    source_type: Literal["lta", "youtube", "manual"]
    location_name: Annotated[StrictStr, Field(max_length=200)] | None = None
    postal_code: Annotated[StrictStr, Field(pattern=r"^[0-9]{6}$")] | None = None
    latitude: Annotated[float, Field(ge=-90, le=90)] | None = None
    longitude: Annotated[float, Field(ge=-180, le=180)] | None = None
    youtube_url: Annotated[StrictStr, Field(max_length=2048)] = ""

    @field_validator("postal_code", "latitude", "longitude", mode="before")
    @classmethod
    def empty_to_none(cls, value):
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid locations")
        return None if value == "" else value

    @field_validator("youtube_url", mode="before")
    @classmethod
    def strip_url(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def location_and_url(self):
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Provide both latitude and longitude, or neither")
        if self.source_type == "youtube":
            parts = urlsplit(self.youtube_url)
            if (
                parts.scheme != "https"
                or parts.hostname
                not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
                or parts.username
                or parts.password
                or parts.port
                or not parts.path.strip("/")
            ):
                raise ValueError("Provide a valid HTTPS YouTube video or live URL")
        elif self.youtube_url:
            raise ValueError("YouTube URL is only valid for a YouTube source")
        return self


class SourceCreate(SourceFields):
    mode: Literal["add"]


class SourceUpdate(SourceFields):
    mode: Literal["edit"]


SourceWrite = Annotated[SourceCreate | SourceUpdate, Field(discriminator="mode")]
source_adapter = TypeAdapter(SourceWrite)


class ResponseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ErrorResponse(ResponseModel):
    error: str


class AdminUser(ResponseModel):
    username: str
    role: Literal[1, 2]


class AdminSession(AdminUser):
    csrf_token: str


class UsersResponse(ResponseModel):
    users: list[AdminUser]


class OkResponse(ResponseModel):
    ok: Literal[True]


class Location(ResponseModel):
    location_name: str | None = None
    postal_code: str | None = None
    latitude: float | None = None
    longitude: float | None = None


class SourceResponse(Location):
    source_id: str
    source_type: Literal["lta", "youtube", "manual"]
    youtube_url: str | None = None
    admin_override: Literal[0, 1]
    latest_sample_at: str | None = None
    samples_last_hour: int | None = None


class SourcesResponse(ResponseModel):
    sources: list[SourceResponse]


class TimeScope(ResponseModel):
    start: Annotated[int, Field(ge=0, le=59)]
    end: Annotated[int, Field(ge=0, le=59)]
    selected_ages: list[int]


class ImageResult(ResponseModel):
    sample_id: int
    captured_at: str
    age_minute: Annotated[int, Field(ge=0, le=59)]
    similarity_score: float
    image_available: bool
    image_data_url: str | None


class RankedSource(ResponseModel):
    source_id: str
    source_type: str
    location: Location
    sample_count: int
    mean_score: float
    observed_slots: list[int] = Field(default_factory=list)
    missing_slots: list[int] = Field(default_factory=list)
    slot_coverage: float = 0.0
    images: list[ImageResult]


class SearchResponse(ResponseModel):
    warnings: list[str] = Field(default_factory=list)
    interpretation: dict | None = None
    query: str
    time_scope: TimeScope
    reference_time: str
    sources: list[RankedSource]
