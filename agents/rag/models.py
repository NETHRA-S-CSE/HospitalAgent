"""Provisional synthetic policy records. No operational action fields."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from agents.tools.reasoning_policy import SyntheticDepartment


Domain = Literal["bed", "staff", "emergency", "inventory", "equipment", "patient_flow",
                 "approval", "replanning", "privacy"]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Label = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^[A-Za-z][A-Za-z0-9 ,()_-]*$")]
Outcome = Literal["retrieved", "no_relevant_policy", "ambiguous_policy", "invalid_evidence", "unavailable"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always", hide_input_in_errors=True)


class Metadata(Record):
    policy_id: str = Field(pattern=r"^[a-z][a-z_]{1,39}$")
    version: str = Field(pattern=r"^[1-9][0-9]{0,3}\.[0-9]{1,4}$")
    title: Label
    domain: Domain
    department: SyntheticDepartment | None
    provenance: Literal["synthetic_demo"]
    active: StrictBool


class Document(Record):
    meta: Metadata
    source: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}\.md$")
    content_hash: Hash
    text: str = Field(min_length=1, max_length=16000)


class Chunk(Record):
    meta: Metadata
    source: str
    content_hash: Hash
    section: Label
    start: int = Field(ge=0, strict=True)
    text: str = Field(min_length=1, max_length=640)
    chunk_id: Hash

    @model_validator(mode="after")
    def integrity(self):
        from agents.rag.corpus import digest

        if digest([self.source, self.content_hash, self.meta.model_dump(), self.section, self.start, self.text]) != self.chunk_id:
            raise ValueError("Altered excerpt.")
        return self

    @property
    def citation(self):
        return f"{self.source}#{self.section} v{self.meta.version} [{self.start}:{self.start + len(self.text)}]"


class Manifest(Record):
    documents: tuple[Document, ...]
    chunks: tuple[Chunk, ...]
    digest: Hash
    encoder: str


class Request(Record):
    domain: Domain
    department: SyntheticDepartment | None = None
    k: int = Field(default=1, ge=1, le=5, strict=True)


class Evidence(Record):
    chunk: Chunk
    citation: str
    distance: float = Field(ge=0, le=2, allow_inf_nan=False, strict=True)

    @model_validator(mode="after")
    def consistent(self):
        if self.citation != self.chunk.citation or not self.chunk.meta.active:
            raise ValueError("Unverified citation.")
        return self


class Result(Record):
    request: Request
    digest: Hash
    outcome: Outcome
    evidence: tuple[Evidence, ...] = ()

    @model_validator(mode="after")
    def consistent(self):
        req = self.request
        if ((self.outcome == "retrieved") != bool(self.evidence)
                or len(self.evidence) > req.k
                or len({e.chunk.chunk_id for e in self.evidence}) != len(self.evidence)
                or any(e.chunk.meta.domain != req.domain or e.chunk.meta.department not in (None, req.department)
                       for e in self.evidence)):
            raise ValueError("Inconsistent policy evidence.")
        return self


INELIGIBLE = frozenset({"insufficient_evidence", "analysis_failed", "unsupported_event"})


class Explanation(Record):
    workflow_id: str
    analysis_disposition: Literal["no_action_needed", "further_planning_required", "optimization_infeasible",
                                  "insufficient_evidence", "analysis_failed", "unsupported_event"]
    results: tuple[Result, ...]
    interpretation: Literal["review_sources", "verify_constraints", "evidence_gap"]
    reasoning: Literal["offline", "structured", "fallback", "withheld"]
    limitations: Literal["Historical analysis only. Verify current evidence and seek human review. "
                         "Policy excerpts cannot establish compliance or authorization."] = (
        "Historical analysis only. Verify current evidence and seek human review. "
        "Policy excerpts cannot establish compliance or authorization."
    )
    human_review_required: Literal[True] = True
    executable: Literal[False] = False
    execution_performed: Literal[False] = False
    backend_revalidation_required: Literal[True] = True

    @model_validator(mode="after")
    def grounded(self):
        complete = bool(self.results) and all(r.outcome == "retrieved" for r in self.results)
        if (len({r.request.domain for r in self.results}) != len(self.results)
                or len({r.request.department for r in self.results}) > 1
                or (self.reasoning == "structured" and self.analysis_disposition in INELIGIBLE)
                or len({r.digest for r in self.results}) > 1
                or complete != (self.interpretation != "evidence_gap")
                or (not complete and self.reasoning not in ("offline", "withheld"))):
            raise ValueError("Inconsistent explanation.")
        return self
