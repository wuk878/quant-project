import pandas as pd

from policy_reassessment.pipeline import (
    LLMJudgement,
    ReviewRecord,
    run_reassessment,
)


def _base_records() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "record_id": "r1",
                "entity_id": "e1",
                "subject": "tax",
                "old_policy_version": "2024",
                "old_decision": "approved",
                "evidence_snippets": ["发票完整", "税负率8%"],
                "applied_clause_ids": ["c1"],
                "attributes": {"tax_rate": 0.08, "industry": "制造"},
            },
            {
                "record_id": "r2",
                "entity_id": "e2",
                "subject": "tax",
                "old_policy_version": "2024",
                "old_decision": "approved",
                "evidence_snippets": ["税负率3%"],
                "applied_clause_ids": ["c1"],
                "attributes": {"tax_rate": 0.03, "industry": "制造"},
            },
            {
                "record_id": "r3",
                "entity_id": "e3",
                "subject": "tax",
                "old_policy_version": "2024",
                "old_decision": "approved",
                "evidence_snippets": ["政策描述模糊"],
                "applied_clause_ids": ["c2"],
                "attributes": {"industry": "服务"},
            },
        ]
    )


def _base_clauses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "clause_id": "c1",
                "policy_version": "2025",
                "subject": "tax",
                "field": "tax_rate",
                "operator": ">=",
                "expected_value": 0.05,
                "priority": 10,
            },
            {
                "clause_id": "c2",
                "policy_version": "2025",
                "subject": "tax",
                "field": "qualitative_check",
                "operator": "==",
                "expected_value": "pass",
                "requires_text_review": True,
                "priority": 1,
            },
        ]
    )


def test_rule_stage_auto_pass_and_auto_revise():
    result = run_reassessment(
        _base_records().iloc[:2],
        _base_clauses().iloc[:1],
        new_policy_version="2025",
        changed_clause_ids=["c1"],
    )

    r1 = result[result["record_id"] == "r1"].iloc[0]
    r2 = result[result["record_id"] == "r2"].iloc[0]

    assert r1["state"] == "auto_pass"
    assert bool(r1["needs_modification"]) is False
    assert r2["state"] == "auto_revise"
    assert bool(r2["needs_modification"]) is True


def test_uncertain_without_llm_goes_human_review():
    result = run_reassessment(
        _base_records().iloc[2:],
        _base_clauses(),
        new_policy_version="2025",
        changed_clause_ids=["c2"],
    )

    row = result.iloc[0]
    assert row["state"] == "human_review"
    assert bool(row["requires_human_review"]) is True


def test_llm_requires_citation_and_consistency():
    calls = {"count": 0}

    def flaky_judge(record: ReviewRecord, clauses):
        calls["count"] += 1
        if calls["count"] % 2 == 1:
            return LLMJudgement(
                new_decision="approved",
                confidence=0.95,
                reason="符合新政策",
                cited_clause_ids=["c2"],
                cited_evidence=["政策描述模糊"],
            )
        return LLMJudgement(
            new_decision="rejected",
            confidence=0.95,
            reason="解释冲突",
            cited_clause_ids=["c2"],
            cited_evidence=["政策描述模糊"],
        )

    result = run_reassessment(
        _base_records().iloc[2:],
        _base_clauses(),
        new_policy_version="2025",
        llm_judge=flaky_judge,
        changed_clause_ids=["c2"],
    )

    row = result.iloc[0]
    assert row["state"] == "human_review"
    assert bool(row["consistency_passed"]) is False


def test_llm_low_confidence_goes_human_high_confidence_auto():
    def low_conf_judge(record: ReviewRecord, clauses):
        return LLMJudgement(
            new_decision="approved",
            confidence=0.6,
            reason="证据不足",
            cited_clause_ids=["c2"],
            cited_evidence=["政策描述模糊"],
        )

    low_result = run_reassessment(
        _base_records().iloc[2:],
        _base_clauses(),
        new_policy_version="2025",
        llm_judge=low_conf_judge,
        changed_clause_ids=["c2"],
    )
    assert low_result.iloc[0]["state"] == "human_review"

    def high_conf_judge(record: ReviewRecord, clauses):
        return LLMJudgement(
            new_decision="approved",
            confidence=0.92,
            reason="证据充分",
            cited_clause_ids=["c2"],
            cited_evidence=["政策描述模糊"],
        )

    high_result = run_reassessment(
        _base_records().iloc[2:],
        _base_clauses(),
        new_policy_version="2025",
        llm_judge=high_conf_judge,
        changed_clause_ids=["c2"],
    )
    assert high_result.iloc[0]["state"] == "auto_pass"
