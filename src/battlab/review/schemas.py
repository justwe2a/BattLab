from typing import Literal
from pydantic import Field
from ..schemas import Schema

class Claim(Schema):
    evidence_id: str
    value: float

class Risk(Schema):
    level: Literal['high','medium','low']
    description: str
    evidence_ids: list[str] = Field(min_length=1)

class Suggestion(Schema):
    title: str
    rationale: str
    suggested_patch: dict
    custom_request: str | None = None

class ReviewVerdict(Schema):
    summary: str
    risks: list[Risk]
    disagreements: list[str]
    next_experiments: list[Suggestion] = Field(min_length=1,max_length=3)
    claims: list[Claim] = Field(default_factory=list)

class ReviewInput(Schema):
    branch_id: str | None = None

class ReviewOutput(Schema):
    review_id: str
    status: str
    summary: str
    risks: list[dict] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    next_experiments: list[dict] = Field(default_factory=list)
    roles: list[dict] = Field(default_factory=list)
    test_data_excluded: bool = True
    validation: dict = Field(default_factory=dict)
    usage: list[dict] = Field(default_factory=list)
