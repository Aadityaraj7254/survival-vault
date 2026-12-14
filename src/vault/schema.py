from typing import Literal

from pydantic import BaseModel, Field

Source = Literal["wikem", "ifixit"]
Domain = Literal["medical", "repair"]


class Chunk(BaseModel):
    id: str
    text: str
    title: str
    breadcrumb: str
    source: Source
    path: str
    domain: Domain
    license: str = "UNKNOWN"
    image_paths: list[str] = Field(default_factory=list)