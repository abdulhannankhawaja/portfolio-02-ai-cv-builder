"""Deterministic ATS scoring engine and Path B visual diff utilities."""

from app.scoring.ats_scorer import score_cv_against_job
from app.scoring.diff import compute_visual_diff

__all__ = ["score_cv_against_job", "compute_visual_diff"]
