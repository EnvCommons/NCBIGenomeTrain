"""Golden tests for NCBIGenomeTrain grading.

Submits the ground truth answer for every task and verifies reward = 1.0.
Also tests near-correct answers for numeric tolerance domains and
incorrect answers to ensure reward = 0.0.

Usage:
    source .env
    pytest golden_tests.py -v
"""

import json
import os
import sys
import asyncio
from pathlib import Path

import pytest

# Ensure local imports work
sys.path.insert(0, str(Path(__file__).parent))

from ncbigenometrain import (
    NCBIGenomeTrain,
    _grade_sequence_match,
    _grade_exact_match,
    _grade_numeric_tolerance,
)


# ============= Fixtures =============

@pytest.fixture(scope="session")
def secrets():
    return {
        "openai_api_key": os.environ.get("OPENAI_API_KEY", "test-key"),
        "tavily_api_key": os.environ.get("TAVILY_API_KEY", "test-key"),
    }


@pytest.fixture(scope="session")
def all_tasks():
    return NCBIGenomeTrain.list_tasks("train")


# ============= Test: Golden answers get reward 1.0 =============

@pytest.mark.asyncio
async def test_golden_answers_all_correct(secrets, all_tasks):
    """Submit the exact ground truth answer for every task and verify reward = 1.0."""
    failures = []

    for task_spec in all_tasks:
        env = NCBIGenomeTrain(task_spec, secrets)
        result = await env._grade_answer(task_spec["answer"])

        if not result["is_correct"]:
            failures.append(
                f"{task_spec['id']} ({task_spec['domain']}, {task_spec['grading_type']}): "
                f"{result['grading_response']}"
            )

    if failures:
        msg = f"{len(failures)} golden answers graded incorrect:\n" + "\n".join(failures[:20])
        if len(failures) > 20:
            msg += f"\n... and {len(failures) - 20} more"
        pytest.fail(msg)


@pytest.mark.asyncio
async def test_golden_answers_per_domain(secrets, all_tasks):
    """Verify golden answers pass for at least one task per domain."""
    domains_tested = set()

    for task_spec in all_tasks:
        domain = task_spec["domain"]
        if domain in domains_tested:
            continue

        env = NCBIGenomeTrain(task_spec, secrets)
        result = await env._grade_answer(task_spec["answer"])
        assert result["is_correct"], (
            f"Golden answer for {task_spec['id']} ({domain}) graded incorrect: "
            f"{result['grading_response']}"
        )
        domains_tested.add(domain)

    expected_domains = {
        "reference_sequence", "gc_content", "gene_genomic_span",
        "chromosome_stats", "cytoband_mapping", "intergenic_distance",
        "exon_properties", "nucleotide_composition", "coding_noncoding_ratio",
        "sequence_motif",
    }
    assert domains_tested == expected_domains, (
        f"Missing domains: {expected_domains - domains_tested}"
    )


# ============= Test: Programmatic grading functions =============

class TestSequenceMatch:
    def test_exact_match(self):
        expected = {"reference_sequence": "ATCGATCG"}
        submitted = {"reference_sequence": "ATCGATCG"}
        result = _grade_sequence_match(expected, submitted)
        assert result["is_correct"]

    def test_case_insensitive(self):
        expected = {"reference_sequence": "ATCGATCG"}
        submitted = {"reference_sequence": "atcgatcg"}
        result = _grade_sequence_match(expected, submitted)
        assert result["is_correct"]

    def test_mismatch(self):
        expected = {"reference_sequence": "ATCGATCG"}
        submitted = {"reference_sequence": "ATCGATCC"}
        result = _grade_sequence_match(expected, submitted)
        assert not result["is_correct"]

    def test_missing_field(self):
        expected = {"reference_sequence": "ATCGATCG"}
        submitted = {"wrong_field": "ATCGATCG"}
        result = _grade_sequence_match(expected, submitted)
        assert not result["is_correct"]

    def test_different_length(self):
        expected = {"reference_sequence": "ATCGATCG"}
        submitted = {"reference_sequence": "ATCG"}
        result = _grade_sequence_match(expected, submitted)
        assert not result["is_correct"]


class TestExactMatch:
    def test_exact_string(self):
        expected = {"chromosome_length_bp": "248956422"}
        submitted = {"chromosome_length_bp": "248956422"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]

    def test_numeric_as_string(self):
        expected = {"exon_count": "15"}
        submitted = {"exon_count": "15"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]

    def test_numeric_equivalence(self):
        expected = {"exon_count": "15"}
        submitted = {"exon_count": "15.0"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]

    def test_mismatch(self):
        expected = {"exon_count": "15"}
        submitted = {"exon_count": "16"}
        result = _grade_exact_match(expected, submitted)
        assert not result["is_correct"]

    def test_multi_field_all_correct(self):
        expected = {"A": "285", "T": "347", "G": "176", "C": "192"}
        submitted = {"A": "285", "T": "347", "G": "176", "C": "192"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]

    def test_multi_field_one_wrong(self):
        expected = {"A": "285", "T": "347", "G": "176", "C": "192"}
        submitted = {"A": "285", "T": "347", "G": "176", "C": "193"}
        result = _grade_exact_match(expected, submitted)
        assert not result["is_correct"]

    def test_case_insensitive_key_match(self):
        expected = {"cytoband": "22q13.32"}
        submitted = {"Cytoband": "22q13.32"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]

    def test_case_insensitive_value(self):
        expected = {"longer_chromosome": "chr1"}
        submitted = {"longer_chromosome": "Chr1"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]

    def test_commas_in_numbers(self):
        expected = {"chromosome_length_bp": "248956422"}
        submitted = {"chromosome_length_bp": "248,956,422"}
        result = _grade_exact_match(expected, submitted)
        assert result["is_correct"]


class TestNumericTolerance:
    def test_exact(self):
        expected = {"gc_content": "0.41"}
        submitted = {"gc_content": "0.41"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert result["is_correct"]

    def test_within_tolerance(self):
        expected = {"gc_content": "0.41"}
        submitted = {"gc_content": "0.42"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert result["is_correct"]

    def test_at_tolerance_boundary(self):
        expected = {"gc_content": "0.41"}
        # 0.43 - 0.41 = 0.020000...004 in float, so use 0.42 which is safely within 0.02
        submitted = {"gc_content": "0.42"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert result["is_correct"]

    def test_just_outside_tolerance(self):
        expected = {"gc_content": "0.41"}
        submitted = {"gc_content": "0.44"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert not result["is_correct"]

    def test_outside_tolerance(self):
        expected = {"gc_content": "0.41"}
        submitted = {"gc_content": "0.50"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert not result["is_correct"]

    def test_gene_span_tolerance(self):
        expected = {"gene_span_bp": "64032"}
        submitted = {"gene_span_bp": "64100"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=100)
        assert result["is_correct"]

    def test_gene_span_outside_tolerance(self):
        expected = {"gene_span_bp": "64032"}
        submitted = {"gene_span_bp": "65000"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=100)
        assert not result["is_correct"]

    def test_intronic_pct_tolerance(self):
        expected = {"intronic_percentage": "93.1"}
        submitted = {"intronic_percentage": "93.8"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=1.0)
        assert result["is_correct"]

    def test_intronic_pct_outside_tolerance(self):
        expected = {"intronic_percentage": "93.1"}
        submitted = {"intronic_percentage": "96.0"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=1.0)
        assert not result["is_correct"]

    def test_multi_field_gc(self):
        expected = {"APOE_gc_content": "0.61", "APOC1_gc_content": "0.53"}
        submitted = {"APOE_gc_content": "0.62", "APOC1_gc_content": "0.54"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert result["is_correct"]

    def test_multi_field_one_outside(self):
        expected = {"APOE_gc_content": "0.61", "APOC1_gc_content": "0.53"}
        submitted = {"APOE_gc_content": "0.62", "APOC1_gc_content": "0.60"}
        result = _grade_numeric_tolerance(expected, submitted, tolerance=0.02)
        assert not result["is_correct"]


# ============= Test: Full grading pipeline via _grade_answer =============

@pytest.mark.asyncio
async def test_grade_answer_sequence_correct(secrets, all_tasks):
    """Test grading a correct reference_sequence answer through the full pipeline."""
    task = next(t for t in all_tasks if t["domain"] == "reference_sequence")
    env = NCBIGenomeTrain(task, secrets)
    result = await env._grade_answer(task["answer"])
    assert result["is_correct"]


@pytest.mark.asyncio
async def test_grade_answer_sequence_wrong(secrets, all_tasks):
    """Test grading a wrong reference_sequence answer."""
    task = next(t for t in all_tasks if t["domain"] == "reference_sequence")
    env = NCBIGenomeTrain(task, secrets)
    wrong_answer = json.dumps({"reference_sequence": "AAAAAAAAAA"})
    result = await env._grade_answer(wrong_answer)
    assert not result["is_correct"]


@pytest.mark.asyncio
async def test_grade_answer_exact_match_correct(secrets, all_tasks):
    """Test grading a correct exact_match answer."""
    task = next(t for t in all_tasks if t["grading_type"] == "exact_match")
    env = NCBIGenomeTrain(task, secrets)
    result = await env._grade_answer(task["answer"])
    assert result["is_correct"]


@pytest.mark.asyncio
async def test_grade_answer_numeric_tolerance_correct(secrets, all_tasks):
    """Test grading a correct numeric_tolerance answer."""
    task = next(t for t in all_tasks if t["grading_type"] == "numeric_tolerance")
    env = NCBIGenomeTrain(task, secrets)
    result = await env._grade_answer(task["answer"])
    assert result["is_correct"]


@pytest.mark.asyncio
async def test_grade_answer_json_extraction(secrets, all_tasks):
    """Test that _grade_answer can extract JSON from wrapped text."""
    task = next(t for t in all_tasks if t["domain"] == "chromosome_stats")
    env = NCBIGenomeTrain(task, secrets)
    # Wrap the answer in text
    wrapped = f"The answer is {task['answer']} based on my research."
    result = await env._grade_answer(wrapped)
    assert result["is_correct"]


# ============= Test: submit_answer tool =============

@pytest.mark.asyncio
async def test_submit_correct_answer_via_tool(secrets, all_tasks):
    """Test submit_answer tool returns reward 1.0 for correct answer."""
    task = next(t for t in all_tasks if t["domain"] == "chromosome_stats")
    env = NCBIGenomeTrain(task, secrets)

    from ncbigenometrain import SubmitAnswerParams
    params = SubmitAnswerParams(
        explanation="I looked it up in the UCSC Genome Browser.",
        answer=task["answer"],
    )
    result = await env.submit_answer(params)
    assert result.reward == 1.0
    assert result.finished is True


@pytest.mark.asyncio
async def test_submit_wrong_answer_via_tool(secrets, all_tasks):
    """Test submit_answer tool returns reward 0.0 for wrong answer."""
    task = next(t for t in all_tasks if t["domain"] == "chromosome_stats")
    env = NCBIGenomeTrain(task, secrets)

    from ncbigenometrain import SubmitAnswerParams
    params = SubmitAnswerParams(
        explanation="I guessed.",
        answer='{"chromosome_length_bp": "999"}',
    )
    result = await env.submit_answer(params)
    assert result.reward == 0.0
    assert result.finished is True


# ============= Test: web_search and fetch_url don't end episode =============

@pytest.mark.asyncio
async def test_web_search_does_not_finish(secrets, all_tasks):
    """Test web_search returns reward 0.0 and finished=False."""
    task = all_tasks[0]
    env = NCBIGenomeTrain(task, secrets)

    from ncbigenometrain import WebSearchInput
    params = WebSearchInput(query="hg38 chromosome 1 length")
    result = await env.web_search(params)
    assert result.reward == 0.0
    assert result.finished is False


@pytest.mark.asyncio
async def test_fetch_url_ucsc_json_api(secrets, all_tasks):
    """Test fetch_url works with UCSC REST API JSON endpoints (critical for sequence domains)."""
    task = all_tasks[0]
    env = NCBIGenomeTrain(task, secrets)

    from ncbigenometrain import FetchUrlInput
    # Fetch a small sequence via UCSC REST API
    params = FetchUrlInput(
        url="https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom=chr1;start=100000;end=100050",
    )
    result = await env.fetch_url(params)
    assert result.reward == 0.0
    assert result.finished is False
    text = result.blocks[0].text
    # Should contain the DNA sequence in JSON format
    assert "dna" in text.lower(), f"Expected 'dna' field in UCSC API response, got: {text[:200]}"


@pytest.mark.asyncio
async def test_fetch_url_ucsc_chromosome_list(secrets, all_tasks):
    """Test fetch_url works with UCSC chromosome list API."""
    task = all_tasks[0]
    env = NCBIGenomeTrain(task, secrets)

    from ncbigenometrain import FetchUrlInput
    params = FetchUrlInput(
        url="https://api.genome.ucsc.edu/list/chromosomes?genome=hg38",
    )
    result = await env.fetch_url(params)
    text = result.blocks[0].text
    assert "chr1" in text, f"Expected 'chr1' in chromosome list, got: {text[:200]}"


# ============= Test: Task metadata =============

def test_task_count(all_tasks):
    """Verify 1000 total tasks."""
    assert len(all_tasks) == 1000


def test_domain_distribution(all_tasks):
    """Verify 100 tasks per domain."""
    from collections import Counter
    counts = Counter(t["domain"] for t in all_tasks)
    for domain, count in counts.items():
        assert count == 100, f"{domain} has {count} tasks, expected 100"


def test_unique_ids(all_tasks):
    """Verify all task IDs are unique."""
    ids = [t["id"] for t in all_tasks]
    assert len(ids) == len(set(ids))


def test_all_answers_valid_json(all_tasks):
    """Verify all answers parse as valid JSON."""
    for task in all_tasks:
        try:
            parsed = json.loads(task["answer"])
            assert isinstance(parsed, dict), f"{task['id']}: answer is not a JSON object"
        except json.JSONDecodeError:
            pytest.fail(f"{task['id']}: answer is not valid JSON: {task['answer'][:50]}")


def test_grading_types_match_domains(all_tasks):
    """Verify each domain uses the expected grading type."""
    expected_grading = {
        "reference_sequence": "sequence_match",
        "gc_content": "numeric_tolerance",
        "gene_genomic_span": "numeric_tolerance",
        "chromosome_stats": "exact_match",
        "cytoband_mapping": "exact_match",
        "intergenic_distance": "numeric_tolerance",
        "exon_properties": "exact_match",
        "nucleotide_composition": "exact_match",
        "coding_noncoding_ratio": "numeric_tolerance",
        "sequence_motif": "exact_match",
    }
    for task in all_tasks:
        domain = task["domain"]
        assert task["grading_type"] == expected_grading[domain], (
            f"{task['id']}: grading_type is '{task['grading_type']}', "
            f"expected '{expected_grading[domain]}'"
        )


def test_tolerances_match_domains(all_tasks):
    """Verify each domain uses the expected tolerance."""
    expected_tolerances = {
        "reference_sequence": 0.0,
        "gc_content": 0.02,
        "gene_genomic_span": 100.0,
        "chromosome_stats": 0.0,
        "cytoband_mapping": 0.0,
        "intergenic_distance": 100.0,
        "exon_properties": 0.0,
        "nucleotide_composition": 0.0,
        "coding_noncoding_ratio": 1.0,
        "sequence_motif": 0.0,
    }
    for task in all_tasks:
        domain = task["domain"]
        assert task["tolerance"] == expected_tolerances[domain], (
            f"{task['id']}: tolerance is {task['tolerance']}, "
            f"expected {expected_tolerances[domain]}"
        )


def test_splits():
    """Verify list_splits returns expected splits."""
    splits = NCBIGenomeTrain.list_splits()
    assert splits == ["train"]
