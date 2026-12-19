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


class ExperienceEntry(BaseModel):
    title: str = ""
    employer: str = ""
    start_date: str = Field(default="", description="e.g. 'Mar 2022' or '2021'")
    end_date: str = Field(default="", description="e.g. 'Present' or 'Feb 2022'")
    is_internship: bool = Field(default=False, description="True if internship, trainee, or student project")
    is_academic: bool = Field(default=False, description="True if coursework or university project")
    highlights: List[str] = Field(default_factory=list)


class CertificationEntry(BaseModel):
    name: str
    self_reported: bool = Field(default=False, description="True if marked candidate-reported or self-reported")


class ExtractedFacts(BaseModel):
    name: str = Field(default="Unknown Candidate")
    email: str = ""
    location: str = ""
    notice_period: str = ""
    role_family: Literal["backend_software", "adjacent_tech", "non_software"] = "adjacent_tech"
    skills: List[str] = Field(default_factory=list, description="Lowercase skills found in resume")
    experiences: List[ExperienceEntry] = Field(default_factory=list)
    certifications: List[CertificationEntry] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    name: str = Field(default="Unknown Candidate")
    email: str = ""
    location: str = ""
    notice_period: str = ""
    years_experience: float = Field(default=0.0, ge=0.0)
    skills: List[str] = Field(default_factory=list, description="Lowercase skills found in resume")


class CriterionScore(BaseModel):
    criterion: str = Field(description="Exact name of the rubric criterion")
    score: Literal[0, 3, 5, 8, 10] = Field(
        description="Anchored score: 0=no evidence, 3=adjacent tech only, 5=used not clearly in prod, 8=clear prod use, 10=prod use + ownership"
    )
    quote: str = Field(default="", description="Short verbatim snippet from resume supporting this score, or empty if score is 0")
    inferred: bool = Field(default=False, description="True if inferred rather than explicitly quoted")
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
