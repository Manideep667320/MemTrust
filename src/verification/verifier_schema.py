"""
src/verification/verifier_schema.py
Pydantic schema for verifier output — validates all check fields before writing.
"""
from __future__ import annotations
from pydantic import BaseModel, Field, field_validator


class VerifierOutput(BaseModel):
    check_structural:    bool
    check_signal:        bool
    check_counterfact:   bool
    verified:            bool
    verify_confidence:   float = Field(ge=0.0, le=1.0)
    verify_notes:        str
    recovery_probability: float = Field(ge=0.0, le=1.0)
    trigger_check:       str
    study_ready:         bool

    @field_validator("trigger_check")
    @classmethod
    def valid_trigger(cls, v: str) -> str:
        allowed = {"TRIGGERED", "NOT_TRIGGERED", "AMBIGUOUS", "PENDING_VERIFIER"}
        if v not in allowed:
            raise ValueError(f"trigger_check must be one of {allowed}, got: {v}")
        return v

    @field_validator("verify_confidence", "recovery_probability")
    @classmethod
    def clamp_float(cls, v: float) -> float:
        return round(max(0.0, min(1.0, v)), 4)

    def all_checks_passed(self) -> bool:
        return self.check_structural and self.check_signal and self.check_counterfact
