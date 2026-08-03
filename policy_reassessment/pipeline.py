"""Rule-first policy migration reassessment workflow."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable, Iterable

import pandas as pd


class AdjudicationState(str, Enum):
    """Final triage state for one record."""

    AUTO_PASS = "auto_pass"
    AUTO_REVISE = "auto_revise"
    HUMAN_REVIEW = "human_review"


@dataclass(frozen=True)
class ReviewRecord:
    """Structured historical review record."""

    record_id: str
    entity_id: str
    subject: str
    old_policy_version: str
    old_decision: str
    evidence_snippets: list[str]
    applied_clause_ids: list[str]
    attributes: dict[str, Any]


@dataclass(frozen=True)
class PolicyClause:
    """Structured policy clause for deterministic evaluation."""

    clause_id: str
    policy_version: str
    subject: str
    field: str
    operator: str
    expected_value: Any
    exception_value: Any = None
    effective_date: str | None = None
    priority: int = 0
    requires_text_review: bool = False


@dataclass(frozen=True)
class LLMJudgement:
    """Bounded schema for LLM fallback output."""

    new_decision: str
    confidence: float
    reason: str
    cited_clause_ids: list[str]
    cited_evidence: list[str]


@dataclass
class _StageResult:
    stage: str
    new_decision: str
    needs_modification: bool
    reason: str
    confidence: float
    matched_clause_ids: list[str]
    cited_clause_ids: list[str]
    cited_evidence: list[str]
    consistency_passed: bool


def _parse_json_like(value: Any, fallback: Any) -> Any:
    if value is None:
        return fallback
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return fallback
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return fallback
    return fallback


def _to_list(value: Any) -> list[str]:
    parsed = _parse_json_like(value, value)
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    if isinstance(parsed, str):
        return [item.strip() for item in parsed.split(",") if item.strip()]
    return []


def _to_dict(value: Any) -> dict[str, Any]:
    parsed = _parse_json_like(value, {})
    return parsed if isinstance(parsed, dict) else {}


def _to_bool(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    if pd.isna(value):
        return False
    return bool(value)


def _record_from_row(row: pd.Series) -> ReviewRecord:
    return ReviewRecord(
        record_id=str(row["record_id"]),
        entity_id=str(row.get("entity_id", "")),
        subject=str(row.get("subject", "")),
        old_policy_version=str(row.get("old_policy_version", "")),
        old_decision=str(row.get("old_decision", "")),
        evidence_snippets=_to_list(row.get("evidence_snippets", [])),
        applied_clause_ids=_to_list(row.get("applied_clause_ids", [])),
        attributes=_to_dict(row.get("attributes", {})),
    )


def _clause_from_row(row: pd.Series) -> PolicyClause:
    return PolicyClause(
        clause_id=str(row["clause_id"]),
        policy_version=str(row.get("policy_version", "")),
        subject=str(row.get("subject", "")),
        field=str(row.get("field", "")),
        operator=str(row.get("operator", "")),
        expected_value=row.get("expected_value"),
        exception_value=row.get("exception_value"),
        effective_date=str(row.get("effective_date", "")) or None,
        priority=int(row.get("priority", 0)),
        requires_text_review=_to_bool(row.get("requires_text_review", False)),
    )


def _coerce_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Boolean cannot be used as numeric value.")
    return float(value)


def _eval_operator(left: Any, operator: str, right: Any) -> bool:
    if operator in {">", ">=", "<", "<="}:
        left_f = _coerce_float(left)
        right_f = _coerce_float(right)
        if operator == ">":
            return left_f > right_f
        if operator == ">=":
            return left_f >= right_f
        if operator == "<":
            return left_f < right_f
        return left_f <= right_f

    if operator == "==":
        return left == right
    if operator == "!=":
        return left != right
    if operator == "in":
        right_set = set(_to_list(right) if not isinstance(right, list) else right)
        return left in right_set
    if operator == "not_in":
        right_set = set(_to_list(right) if not isinstance(right, list) else right)
        return left not in right_set

    raise ValueError(f"Unsupported operator: {operator}")


def _evaluate_clause(record: ReviewRecord, clause: PolicyClause) -> bool | None:
    if clause.subject not in {"*", "", record.subject}:
        return True

    if clause.field not in record.attributes:
        return None

    value = record.attributes[clause.field]
    if clause.exception_value is not None and value == clause.exception_value:
        return None

    try:
        return _eval_operator(value, clause.operator, clause.expected_value)
    except (ValueError, TypeError):
        return None


def _rule_stage(record: ReviewRecord, clauses: list[PolicyClause]) -> _StageResult:
    if not clauses:
        return _StageResult(
            stage="rule",
            new_decision=record.old_decision,
            needs_modification=False,
            reason="No candidate clause matched; manual confirmation required.",
            confidence=0.0,
            matched_clause_ids=[],
            cited_clause_ids=[],
            cited_evidence=[],
            consistency_passed=False,
        )

    ordered = sorted(clauses, key=lambda x: x.priority, reverse=True)
    matched_clause_ids: list[str] = []
    uncertain_reasons: list[str] = []

    for clause in ordered:
        result = _evaluate_clause(record, clause)
        if result is True:
            matched_clause_ids.append(clause.clause_id)
            continue
        if result is False:
            matched_clause_ids.append(clause.clause_id)
            return _StageResult(
                stage="rule",
                new_decision="modified",
                needs_modification=True,
                reason=f"Clause {clause.clause_id} violated by deterministic rule.",
                confidence=0.99,
                matched_clause_ids=matched_clause_ids,
                cited_clause_ids=[clause.clause_id],
                cited_evidence=record.evidence_snippets[:2],
                consistency_passed=True,
            )
        uncertain_reasons.append(
            f"Clause {clause.clause_id} needs text/manual interpretation."
        )

    if uncertain_reasons or any(item.requires_text_review for item in ordered):
        return _StageResult(
            stage="rule",
            new_decision=record.old_decision,
            needs_modification=False,
            reason=" ".join(uncertain_reasons) or "Text interpretation required.",
            confidence=0.0,
            matched_clause_ids=matched_clause_ids,
            cited_clause_ids=[],
            cited_evidence=[],
            consistency_passed=False,
        )

    return _StageResult(
        stage="rule",
        new_decision=record.old_decision,
        needs_modification=False,
        reason="All deterministic clauses passed.",
        confidence=0.99,
        matched_clause_ids=matched_clause_ids,
        cited_clause_ids=matched_clause_ids,
        cited_evidence=record.evidence_snippets[:2],
        consistency_passed=True,
    )


def _has_required_citations(judgement: LLMJudgement) -> bool:
    return bool(judgement.cited_clause_ids and judgement.cited_evidence)


def _llm_stage(
    record: ReviewRecord,
    clauses: list[PolicyClause],
    llm_judge: Callable[[ReviewRecord, list[PolicyClause]], LLMJudgement],
    consistency_runs: int,
) -> _StageResult:
    runs = max(consistency_runs, 1)
    judgments = [llm_judge(record, clauses) for _ in range(runs)]

    first = judgments[0]
    same_decision = all(item.new_decision == first.new_decision for item in judgments)
    same_clauses = all(
        set(item.cited_clause_ids) == set(first.cited_clause_ids) for item in judgments
    )
    consistency_passed = same_decision and same_clauses

    return _StageResult(
        stage="llm",
        new_decision=first.new_decision,
        needs_modification=(first.new_decision != record.old_decision),
        reason=first.reason,
        confidence=float(first.confidence),
        matched_clause_ids=[c.clause_id for c in clauses],
        cited_clause_ids=first.cited_clause_ids,
        cited_evidence=first.cited_evidence,
        consistency_passed=consistency_passed and _has_required_citations(first),
    )


def _candidate_clauses(
    record: ReviewRecord,
    clauses: Iterable[PolicyClause],
    changed_clause_ids: set[str] | None,
) -> list[PolicyClause]:
    pool = [
        clause
        for clause in clauses
        if clause.subject in {"", "*", record.subject}
        and (changed_clause_ids is None or clause.clause_id in changed_clause_ids)
    ]
    return pool


def _impact_prefilter(
    records: pd.DataFrame,
    changed_clause_ids: set[str] | None,
    changed_subjects: set[str] | None,
) -> pd.DataFrame:
    if changed_clause_ids is None and changed_subjects is None:
        return records.copy()

    mask = pd.Series(False, index=records.index)

    if changed_subjects is not None and "subject" in records.columns:
        mask = mask | records["subject"].astype(str).isin(changed_subjects)

    if changed_clause_ids is not None and "applied_clause_ids" in records.columns:
        clause_mask = records["applied_clause_ids"].apply(
            lambda value: bool(set(_to_list(value)).intersection(changed_clause_ids))
        )
        mask = mask | clause_mask

    return records[mask].copy()


def _build_result_row(
    record: ReviewRecord,
    stage_result: _StageResult,
    state: AdjudicationState,
    new_policy_version: str,
    confidence_threshold: float,
) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "entity_id": record.entity_id,
        "subject": record.subject,
        "old_policy_version": record.old_policy_version,
        "new_policy_version": new_policy_version,
        "old_decision": record.old_decision,
        "new_decision": stage_result.new_decision,
        "needs_modification": stage_result.needs_modification,
        "reason": stage_result.reason,
        "matched_clause_ids": stage_result.matched_clause_ids,
        "cited_clause_ids": stage_result.cited_clause_ids,
        "cited_evidence": stage_result.cited_evidence,
        "confidence": stage_result.confidence,
        "confidence_threshold": confidence_threshold,
        "state": state.value,
        "requires_human_review": state == AdjudicationState.HUMAN_REVIEW,
        "consistency_passed": stage_result.consistency_passed,
        "citations_ok": bool(
            stage_result.cited_clause_ids and stage_result.cited_evidence
        ),
        "decision_path": stage_result.stage,
        "audit_trace": json.dumps(
            {
                "old_decision": record.old_decision,
                "new_decision": stage_result.new_decision,
                "matched_clause_ids": stage_result.matched_clause_ids,
                "cited_clause_ids": stage_result.cited_clause_ids,
                "consistency_passed": stage_result.consistency_passed,
            },
            ensure_ascii=False,
        ),
    }


def run_reassessment(
    records_df: pd.DataFrame,
    clauses_df: pd.DataFrame,
    *,
    new_policy_version: str,
    llm_judge: Callable[[ReviewRecord, list[PolicyClause]], LLMJudgement] | None = None,
    changed_clause_ids: Iterable[str] | None = None,
    changed_subjects: Iterable[str] | None = None,
    confidence_threshold: float = 0.8,
    consistency_runs: int = 2,
    batch_size: int = 500,
    checkpoint_path: str | None = None,
) -> pd.DataFrame:
    """Run large-scale policy migration reassessment with audit-ready outputs."""

    required_record_cols = {"record_id", "old_policy_version", "old_decision"}
    required_clause_cols = {
        "clause_id",
        "policy_version",
        "field",
        "operator",
        "expected_value",
    }

    missing_record_cols = required_record_cols - set(records_df.columns)
    missing_clause_cols = required_clause_cols - set(clauses_df.columns)
    if missing_record_cols:
        raise ValueError(f"records_df missing columns: {sorted(missing_record_cols)}")
    if missing_clause_cols:
        raise ValueError(f"clauses_df missing columns: {sorted(missing_clause_cols)}")

    changed_clause_set = (
        set(changed_clause_ids) if changed_clause_ids is not None else None
    )
    changed_subject_set = (
        set(changed_subjects) if changed_subjects is not None else None
    )

    impacted = _impact_prefilter(records_df, changed_clause_set, changed_subject_set)
    clauses = [_clause_from_row(row) for _, row in clauses_df.iterrows()]

    results: list[dict[str, Any]] = []

    for start in range(0, len(impacted), max(batch_size, 1)):
        chunk = impacted.iloc[start : start + max(batch_size, 1)]
        for _, row in chunk.iterrows():
            record = _record_from_row(row)
            candidate_clauses = _candidate_clauses(record, clauses, changed_clause_set)
            rule_result = _rule_stage(record, candidate_clauses)

            if (
                rule_result.confidence >= confidence_threshold
                and rule_result.consistency_passed
            ):
                state = (
                    AdjudicationState.AUTO_REVISE
                    if rule_result.needs_modification
                    else AdjudicationState.AUTO_PASS
                )
                final_result = rule_result
            elif llm_judge is None:
                state = AdjudicationState.HUMAN_REVIEW
                final_result = rule_result
            else:
                llm_result = _llm_stage(
                    record,
                    candidate_clauses,
                    llm_judge=llm_judge,
                    consistency_runs=consistency_runs,
                )
                if (
                    llm_result.consistency_passed
                    and llm_result.confidence >= confidence_threshold
                ):
                    state = (
                        AdjudicationState.AUTO_REVISE
                        if llm_result.needs_modification
                        else AdjudicationState.AUTO_PASS
                    )
                else:
                    state = AdjudicationState.HUMAN_REVIEW
                final_result = llm_result

            results.append(
                _build_result_row(
                    record,
                    final_result,
                    state=state,
                    new_policy_version=new_policy_version,
                    confidence_threshold=confidence_threshold,
                )
            )

        if checkpoint_path:
            pd.DataFrame(results).to_parquet(checkpoint_path, index=False)

    return pd.DataFrame(results)


def result_to_records(result_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame output to plain records for downstream systems."""

    return [
        asdict(item) if not isinstance(item, dict) else item
        for item in result_df.to_dict("records")
    ]
