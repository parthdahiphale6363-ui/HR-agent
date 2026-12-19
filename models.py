from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class RubricCriterion(BaseModel):
    name: str = Field(description="Short criterion name, e.g. 'Python & FastAPI'")
    weight: int = Field(default=5, ge=1, le=100, description="Importance weight 1-100")
    category: Literal["must_have", "nice_to_have"] = "must_have"
    description: str = Field(default="", description="What counts as strong evidence")


class Rubric(BaseModel):
    title: str
    seniority: str = "Mid-Senior"
    min_years: float = Field(default=0.0, ge=0.0, description="Minimum years of experience, 0 if unstated")
    criteria: List[RubricCriterion] = Field(min_length=1)


class CandidateProfile(BaseModel):
    name: str = Field(default="Unknown Candidate")
    email: str = ""
    location: str = ""
    notice_period: str = ""
    years_experience: float = Field(default=0.0, ge=0.0)
    skills: List[str] = Field(default_factory=list, description="Lowercase skills found in resume")


class CriterionScore(BaseModel):
    criterion: str = Field(description="Exact name of the rubric criterion")
    score: int = Field(ge=0, le=10, description="0-10 score based strictly on evidence")
    quote: str = Field(default="", description="Exact verbatim quote from the resume supporting this score, or empty if none")
    note: str = Field(default="", description="Brief 1-sentence explanation")


class ScoringOutput(BaseModel):
    criteria_scores: List[CriterionScore]
    matched: List[str] = Field(default_factory=list, description="Must-haves clearly proven")
    missing: List[str] = Field(default_factory=list, description="Must-haves with no evidence")
    red_flags: List[str] = Field(default_factory=list, description="Gaps, vague claims, or inconsistencies; empty if none")
    reasoning: str = Field(description="2-3 sentences citing concrete evidence from the resume")
    interview_questions: List[str] = Field(default_factory=list, description="3 tailored interview questions probing gaps or verifying claimed impact")


class CombinedScoreOutput(ScoringOutput):
    file: str = Field(default="", description="Exact file identifier provided in the resume header")
    name: str = Field(default="Unknown Candidate")
    email: str = ""
    location: str = ""
    notice_period: str = ""
    years_experience: float = Field(default=0.0, ge=0.0)
    skills: List[str] = Field(default_factory=list, description="Lowercase skills found in resume")


class BatchTriageOutput(BaseModel):
    results: List[CombinedScoreOutput]


class Platform(BaseModel):
    name: str
    why: str
    fit: int = Field(ge=0, le=100, description="0-100 expected reach for this role")
    tailored_copy: str = Field(default="", description="Short platform-tailored post (2-4 lines)")


class Posting(BaseModel):
    title: str
    summary: str
    responsibilities: List[str]
    requirements: List[str]
    nice_to_have: List[str]
    benefits: List[str]
    salary_range: str = Field(default="[Compensation range: e.g. ₹20L–₹30L / yr]")
    inclusive_language_notes: List[str] = Field(default_factory=list, description="Notes or fixes for inclusive language")
    clarity_score: int = Field(default=80, ge=0, le=100, description="0-100 clarity and specificity score")
    suggested_fixes: List[str] = Field(default_factory=list, description="Concrete fixes to improve clarity or attract better applicants")
    platforms: List[Platform]
