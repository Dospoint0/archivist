"""Source converters: turn a source file into companion body text (docs/contracts/pdf.md)."""

from pydantic import BaseModel, ConfigDict


class ConvertedText(BaseModel):
    """Result of a converter: the companion body and the value for the YAML `model` field."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    body: str  # companion body: everything after the "# <title>" line
    model: str  # value for the YAML `model` field
    pages_without_text: tuple[int, ...] = ()  # 1-based pages for the image/scan converter


__all__ = ["ConvertedText"]
