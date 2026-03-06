"""
NCBIGenomeTrain Dataset Generator

Generates 1,000 hg38 genome-level QA pairs across 10 domains by:
1. Discovering genes via NCBI E-utilities (esearch)
2. Fetching genomic data via UCSC Genome Browser REST API
3. Computing answers programmatically (GC content, nucleotide counts, etc.)
4. Using gpt-5.4 to generate natural-language questions from computed facts
5. Validating and deduplicating results
6. Writing to JSONL format

Usage:
    source .env
    python generate_dataset.py
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

# ============= Configuration =============

TARGET_PER_DOMAIN = 100
OUTPUT_JSONL = Path(__file__).parent / "data" / "ncbigenometrain.jsonl"
PROGRESS_JSONL = Path(__file__).parent / "ncbigenometrain_progress.jsonl"
REFERENCE_FILE = Path(__file__).parent / "reference.txt"

UCSC_API_BASE = "https://api.genome.ucsc.edu"
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
RATE_LIMIT_DELAY = 0.35

DOMAINS = [
    "reference_sequence",
    "gc_content",
    "gene_genomic_span",
    "chromosome_stats",
    "cytoband_mapping",
    "intergenic_distance",
    "exon_properties",
    "nucleotide_composition",
    "coding_noncoding_ratio",
    "sequence_motif",
]

# hg38 chromosome sizes (from UCSC)
HG38_CHROMOSOMES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
}

# Standard chromosomes for sampling (exclude chrY for gene queries since few genes)
STANDARD_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]

# Restriction enzyme recognition sites (all 6-cutters for consistency)
RESTRICTION_SITES = {
    "EcoRI": "GAATTC",
    "BamHI": "GGATCC",
    "HindIII": "AAGCTT",
    "XhoI": "CTCGAG",
    "SalI": "GTCGAC",
    "NotI": "GCGGCCGC",
    "PstI": "CTGCAG",
    "SacI": "GAGCTC",
    "KpnI": "GGTACC",
    "NcoI": "CCATGG",
    "BglII": "AGATCT",
    "XbaI": "TCTAGA",
    "NheI": "GCTAGC",
    "SpeI": "ACTAGT",
    "ClaI": "ATCGAT",
    "EcoRV": "GATATC",
}

# Gene search queries for diversity (different biological categories per chromosome)
GENE_SEARCH_QUERIES = [
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND kinase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND receptor[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND transporter[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND channel[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND transcription factor[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND protease[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND phosphatase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND cytokine[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND enzyme[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND tumor suppressor[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND oncogene[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND collagen[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND integrin[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND growth factor[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND DNA repair[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND apoptosis[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND immune[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND metabolism[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND adhesion[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND hormone[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND dehydrogenase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND oxidase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND synthase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND transferase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND binding protein[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND homeobox[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND zinc finger[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND ubiquitin[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND ATPase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND GTPase[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND solute carrier[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND membrane[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND histone[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND ribosomal[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND mitochondrial[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND keratin[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND claudin[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND cadherin[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND synapse[All Fields]",
    "Homo sapiens[Orgn] AND genetype protein coding[Properties] AND alive[prop] AND globin[All Fields]",
]


# ============= Pydantic Models =============

class QAPair(BaseModel):
    question: str
    answer: str  # JSON string
    domain: str
    source_data: str
    grading_type: str
    tolerance: float = 0.0


# ============= Reference Examples =============

def load_reference_examples() -> str:
    """Load reference examples from reference.txt."""
    with open(REFERENCE_FILE, "r") as f:
        content = f.read()
    examples = []
    blocks = content.split("---")
    for block in blocks:
        block = block.strip()
        if "Question:" in block and "Answer:" in block:
            q_match = re.search(r'Question:\s*(.+?)(?=\n\nAnswer:)', block, re.DOTALL)
            a_match = re.search(r'Answer:\s*(.+?)(?=\n\nSource:)', block, re.DOTALL)
            if q_match and a_match:
                examples.append(
                    f"Question: {q_match.group(1).strip()}\n"
                    f"Answer: {a_match.group(1).strip()}"
                )
    return "\n\n".join(examples[:10])


# ============= UCSC API Helpers =============

async def ucsc_fetch_sequence(
    client: httpx.AsyncClient,
    chrom: str,
    start: int,
    end: int,
) -> str | None:
    """Fetch DNA sequence from UCSC Genome Browser REST API (0-based coordinates)."""
    url = f"{UCSC_API_BASE}/getData/sequence"
    params = {"genome": "hg38", "chrom": chrom, "start": str(start), "end": str(end)}
    try:
        resp = await client.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        seq = data.get("dna", "")
        if not seq:
            return None
        return seq.upper()
    except Exception as e:
        print(f"    UCSC sequence fetch error {chrom}:{start}-{end}: {e}")
        return None


async def ucsc_fetch_gene_track(
    client: httpx.AsyncClient,
    chrom: str | None = None,
    start: int | None = None,
    end: int | None = None,
) -> list[dict]:
    """Fetch ncbiRefSeqCurated track data from UCSC."""
    url = f"{UCSC_API_BASE}/getData/track"
    params = {"genome": "hg38", "track": "ncbiRefSeqCurated"}
    if chrom:
        params["chrom"] = chrom
    if start is not None:
        params["start"] = str(start)
    if end is not None:
        params["end"] = str(end)
    try:
        resp = await client.get(url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # Track data is nested under the track name
        track_data = data.get("ncbiRefSeqCurated", data.get(chrom, []))
        if isinstance(track_data, dict):
            # Sometimes returned as {chrom: [records]}
            records = []
            for v in track_data.values():
                if isinstance(v, list):
                    records.extend(v)
            return records
        return track_data if isinstance(track_data, list) else []
    except Exception as e:
        print(f"    UCSC gene track fetch error: {e}")
        return []


async def ucsc_fetch_cytobands(
    client: httpx.AsyncClient,
    chrom: str,
) -> list[dict]:
    """Fetch cytoBandIdeo track data from UCSC."""
    url = f"{UCSC_API_BASE}/getData/track"
    params = {"genome": "hg38", "track": "cytoBandIdeo", "chrom": chrom}
    try:
        resp = await client.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        track_data = data.get("cytoBandIdeo", [])
        if isinstance(track_data, dict):
            records = []
            for v in track_data.values():
                if isinstance(v, list):
                    records.extend(v)
            return records
        return track_data if isinstance(track_data, list) else []
    except Exception as e:
        print(f"    UCSC cytoband fetch error for {chrom}: {e}")
        return []


async def ucsc_fetch_chromosome_sizes(client: httpx.AsyncClient) -> dict[str, int]:
    """Fetch chromosome sizes from UCSC."""
    url = f"{UCSC_API_BASE}/list/chromosomes"
    params = {"genome": "hg38"}
    try:
        resp = await client.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("chromosomes", {})
    except Exception as e:
        print(f"    UCSC chromosome sizes fetch error: {e}")
        return HG38_CHROMOSOMES


# ============= NCBI E-utilities Helpers =============

async def eutils_request(
    client: httpx.AsyncClient,
    endpoint: str,
    params: dict[str, str],
    ncbi_api_key: str | None = None,
) -> str:
    """Make an E-utilities request with rate limiting."""
    if ncbi_api_key:
        params["api_key"] = ncbi_api_key
    url = f"{EUTILS_BASE}/{endpoint}"
    for attempt in range(5):
        resp = await client.get(url, params=params, timeout=30)
        if resp.status_code == 429:
            wait = 2 ** attempt
            print(f"    Rate limited, waiting {wait}s...")
            await asyncio.sleep(wait)
            continue
        resp.raise_for_status()
        await asyncio.sleep(RATE_LIMIT_DELAY)
        return resp.text
    resp.raise_for_status()
    return resp.text


async def esearch_gene_ids(
    client: httpx.AsyncClient,
    query: str,
    retmax: int = 50,
    ncbi_api_key: str | None = None,
) -> list[str]:
    """Search for Gene IDs using esearch."""
    params = {
        "db": "gene",
        "term": query,
        "retmax": str(retmax),
        "retmode": "json",
    }
    text = await eutils_request(client, "esearch.fcgi", params, ncbi_api_key)
    data = json.loads(text)
    return data.get("esearchresult", {}).get("idlist", [])


async def esummary_gene(
    client: httpx.AsyncClient,
    gene_id: str,
    ncbi_api_key: str | None = None,
) -> dict[str, Any] | None:
    """Get gene summary via esummary."""
    params = {"db": "gene", "id": gene_id, "retmode": "json"}
    try:
        text = await eutils_request(client, "esummary.fcgi", params, ncbi_api_key)
        data = json.loads(text)
        result = data.get("result", {})
        gene_data = result.get(gene_id)
        if not gene_data or "error" in gene_data:
            return None
        return gene_data
    except Exception as e:
        print(f"    esummary error for gene {gene_id}: {e}")
        return None


# ============= Computation Helpers =============

def compute_gc_content(sequence: str) -> float:
    """Compute GC content rounded to 2 decimal places."""
    seq = sequence.upper()
    if not seq:
        return 0.0
    gc = sum(1 for c in seq if c in "GC")
    return round(gc / len(seq), 2)


def count_nucleotides(sequence: str) -> dict[str, int]:
    """Count A, T, G, C in a sequence."""
    seq = sequence.upper()
    return {
        "A": seq.count("A"),
        "T": seq.count("T"),
        "G": seq.count("G"),
        "C": seq.count("C"),
    }


def count_motif(sequence: str, motif: str) -> int:
    """Count non-overlapping occurrences of a motif in a sequence."""
    seq = sequence.upper()
    motif = motif.upper()
    count = 0
    start = 0
    while True:
        idx = seq.find(motif, start)
        if idx == -1:
            break
        count += 1
        start = idx + 1  # Allow overlapping for completeness
    return count


def find_cytoband(cytobands: list[dict], position: int) -> str | None:
    """Find which cytoband a position falls in."""
    for band in cytobands:
        chrom_start = band.get("chromStart", 0)
        chrom_end = band.get("chromEnd", 0)
        if chrom_start <= position < chrom_end:
            name = band.get("name", "")
            chrom = band.get("chrom", "").replace("chr", "")
            return f"{chrom}{name}"
    return None


def parse_gene_record(record: dict) -> dict[str, Any]:
    """Parse a UCSC ncbiRefSeqCurated record into useful fields."""
    exon_starts_str = record.get("exonStarts", "")
    exon_ends_str = record.get("exonEnds", "")

    if isinstance(exon_starts_str, str):
        exon_starts = [int(x) for x in exon_starts_str.strip(",").split(",") if x]
    else:
        exon_starts = exon_starts_str or []

    if isinstance(exon_ends_str, str):
        exon_ends = [int(x) for x in exon_ends_str.strip(",").split(",") if x]
    else:
        exon_ends = exon_ends_str or []

    return {
        "name": record.get("name", ""),  # transcript accession e.g. NM_000546.6
        "name2": record.get("name2", ""),  # gene symbol e.g. TP53
        "chrom": record.get("chrom", ""),
        "strand": record.get("strand", ""),
        "txStart": record.get("txStart", 0),
        "txEnd": record.get("txEnd", 0),
        "cdsStart": record.get("cdsStart", 0),
        "cdsEnd": record.get("cdsEnd", 0),
        "exonCount": record.get("exonCount", 0),
        "exonStarts": exon_starts,
        "exonEnds": exon_ends,
    }


def get_canonical_transcript(records: list[dict], gene_symbol: str) -> dict | None:
    """Get the canonical NM_ transcript for a gene (longest NM_ transcript)."""
    nm_records = []
    for r in records:
        parsed = parse_gene_record(r)
        if parsed["name2"] == gene_symbol and parsed["name"].startswith("NM_"):
            span = parsed["txEnd"] - parsed["txStart"]
            nm_records.append((span, parsed))

    if not nm_records:
        return None

    nm_records.sort(key=lambda x: x[0], reverse=True)
    return nm_records[0][1]


# ============= Gene Discovery =============

async def discover_genes(
    client: httpx.AsyncClient,
    ncbi_api_key: str | None,
    target_count: int = 2000,
) -> list[dict]:
    """Discover a diverse set of human protein-coding genes via NCBI + UCSC."""
    print("Discovering genes...")
    all_gene_ids: list[str] = []
    seen_gene_ids: set[str] = set()

    for query in GENE_SEARCH_QUERIES:
        if len(all_gene_ids) >= target_count:
            break
        try:
            gene_ids = await esearch_gene_ids(client, query, retmax=100, ncbi_api_key=ncbi_api_key)
            for gid in gene_ids:
                if gid not in seen_gene_ids:
                    seen_gene_ids.add(gid)
                    all_gene_ids.append(gid)
        except Exception as e:
            print(f"  Search error: {e}")
            continue

    print(f"  Found {len(all_gene_ids)} candidate gene IDs from NCBI")

    # Fetch gene summaries to get symbols and chromosomes
    genes = []
    seen_symbols: set[str] = set()
    for gid in all_gene_ids:
        if len(genes) >= target_count:
            break
        gene_data = await esummary_gene(client, gid, ncbi_api_key)
        if not gene_data:
            continue

        symbol = gene_data.get("name", "")
        organism = gene_data.get("organism", {}).get("scientificname", "")
        chrom = gene_data.get("chromosome", "")

        if organism != "Homo sapiens":
            continue
        if not symbol or symbol in seen_symbols:
            continue
        if not chrom or chrom not in [str(i) for i in range(1, 23)] + ["X"]:
            continue

        # Extract genomic coordinates from NCBI for faster UCSC lookups
        genomic_info = gene_data.get("genomicinfo", [])
        ncbi_start = None
        ncbi_end = None
        if genomic_info:
            gi = genomic_info[0]
            ncbi_start = gi.get("chrstart")
            ncbi_end = gi.get("chrstop")
            # NCBI returns these as integers, may be reversed for minus strand
            if ncbi_start is not None and ncbi_end is not None:
                ncbi_start, ncbi_end = min(ncbi_start, ncbi_end), max(ncbi_start, ncbi_end)

        seen_symbols.add(symbol)
        genes.append({
            "gene_id": gid,
            "symbol": symbol,
            "full_name": gene_data.get("description", ""),
            "chromosome": f"chr{chrom}",
            "map_location": gene_data.get("maplocation", ""),
            "ncbi_start": ncbi_start,
            "ncbi_end": ncbi_end,
        })
        if len(genes) % 50 == 0:
            print(f"  Fetched {len(genes)} gene summaries...")

    print(f"  Total genes with valid data: {len(genes)}")
    return genes


async def fetch_gene_ucsc_data(
    client: httpx.AsyncClient,
    gene_symbol: str,
    chrom: str,
    ncbi_start: int | None = None,
    ncbi_end: int | None = None,
) -> dict | None:
    """Fetch canonical transcript data for a gene from UCSC.

    Uses NCBI coordinates to narrow the UCSC track query for speed.
    """
    start = None
    end = None
    if ncbi_start is not None and ncbi_end is not None:
        # Add padding around NCBI coordinates
        padding = max(10000, (ncbi_end - ncbi_start) // 2)
        start = max(0, ncbi_start - padding)
        end = ncbi_end + padding

    records = await ucsc_fetch_gene_track(client, chrom=chrom, start=start, end=end)
    if not records:
        return None
    canonical = get_canonical_transcript(records, gene_symbol)
    return canonical


# ============= Question Generation =============

QUESTION_PROMPT_TEMPLATE = """You are generating a question for a genome informatics benchmark.
Given a computed genomic fact, write a clear, specific question that can be answered by
querying NCBI or UCSC genome databases.

Requirements:
1. The question MUST reference the hg38 human reference genome
2. The question should be natural and clearly worded
3. Include specific chromosome names, coordinates, gene symbols, or transcript accessions as appropriate
4. Do NOT reveal the answer in the question
5. The answer is a JSON object -- the question should make clear what fields are expected

{style_instruction}

Domain: {domain}
Computed Fact: {fact_description}
Answer (JSON): {answer_json}

Here are reference examples:
{reference_examples}

Respond with ONLY a JSON object:
{{"question": "your question here"}}
"""

STYLE_INSTRUCTIONS = [
    'Start the question with "What is" or "What are". Be direct and specific.',
    'Start the question with "How many" if asking about counts, otherwise "What is the".',
    'Use a phrasing that includes the gene symbol prominently, e.g. "For the human BRCA1 gene...".',
    'Include the specific transcript accession (e.g., NM_000546.6) in the question.',
    'Frame the question as a comparison if multiple values are involved, otherwise use "What is".',
    'Start with "In the hg38 reference genome," to set context immediately.',
]

_style_counter = 0


async def generate_question_text(
    oai_client: AsyncOpenAI,
    domain: str,
    fact_description: str,
    answer_json: str,
    reference_examples: str,
) -> str | None:
    """Use LLM to generate a natural-language question from computed facts."""
    global _style_counter
    style = STYLE_INSTRUCTIONS[_style_counter % len(STYLE_INSTRUCTIONS)]
    _style_counter += 1

    prompt = QUESTION_PROMPT_TEMPLATE.format(
        style_instruction=style,
        domain=domain,
        fact_description=fact_description,
        answer_json=answer_json,
        reference_examples=reference_examples,
    )

    try:
        response = await oai_client.chat.completions.create(
            model="gpt-5.4",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        result_text = response.choices[0].message.content or ""
        result = json.loads(result_text)
        question = result.get("question", "")
        if not question or len(question) < 40:
            return None
        return question
    except Exception as e:
        print(f"    Question generation error: {e}")
        return None


# ============= Domain Generators =============

async def generate_reference_sequence_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate reference_sequence domain tasks.

    Questions use 1-based inclusive coordinates (standard genomic notation).
    UCSC API uses 0-based half-open coordinates internally.
    Conversion: 1-based [start, end] → 0-based [start-1, end)
    """
    print(f"\n{'='*60}")
    print("Generating reference_sequence tasks")
    print(f"{'='*60}")

    pairs = []
    attempts = 0
    max_attempts = target * 3

    while len(pairs) < target and attempts < max_attempts:
        attempts += 1
        chrom = random.choice(STANDARD_CHROMS)
        chrom_size = HG38_CHROMOSOMES[chrom]
        window_size = random.choice([50, 75, 100, 100, 100, 150])
        # Pick a position in a reasonable range (avoid telomeres and centromeres extremes)
        margin = max(1000000, chrom_size // 20)
        # Generate 1-based coordinates for the question
        start_1based = random.randint(margin, chrom_size - margin - window_size)
        end_1based = start_1based + window_size - 1  # inclusive end

        # Convert to 0-based half-open for UCSC API
        ucsc_start = start_1based - 1
        ucsc_end = end_1based  # half-open end = inclusive end

        seq = await ucsc_fetch_sequence(http_client, chrom, ucsc_start, ucsc_end)
        if not seq or len(seq) != window_size:
            continue

        # Skip sequences that are mostly N (unmapped regions)
        n_count = seq.count("N")
        if n_count > len(seq) * 0.1:
            continue

        answer = json.dumps({"reference_sequence": seq})
        # Use 1-based coordinates in the fact/question
        fact = f"The DNA sequence at {chrom}:{start_1based}-{end_1based} in hg38 is {len(seq)} bp long."
        source_data = f"{chrom}:{start_1based}-{end_1based}(1-based)"

        question = await generate_question_text(
            oai_client, "reference_sequence", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question,
            answer=answer,
            domain="reference_sequence",
            source_data=source_data,
            grading_type="sequence_match",
        ))
        print(f"  [{len(pairs)}/{target}] {chrom}:{start_1based}-{end_1based} ({window_size}bp)")
        await asyncio.sleep(0.3)

    return pairs


async def generate_gc_content_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    genes: list[dict],
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate gc_content domain tasks."""
    print(f"\n{'='*60}")
    print("Generating gc_content tasks")
    print(f"{'='*60}")

    pairs = []
    used_genes: set[str] = set()
    gene_idx = 0

    while len(pairs) < target and gene_idx < len(genes) - 2:
        # Randomly decide 1, 2, or 3 genes per question
        n_genes = random.choice([1, 1, 1, 2, 2, 3])
        selected = []

        for _ in range(n_genes):
            while gene_idx < len(genes):
                g = genes[gene_idx]
                gene_idx += 1
                if g["symbol"] not in used_genes:
                    selected.append(g)
                    used_genes.add(g["symbol"])
                    break

        if not selected:
            break

        # Fetch coordinates and sequences for each gene
        gene_results = []
        for g in selected:
            ucsc_data = g.get("_ucsc")
            if not ucsc_data:
                ucsc_data = await fetch_gene_ucsc_data(http_client, g["symbol"], g["chromosome"], g.get("ncbi_start"), g.get("ncbi_end"))
            if not ucsc_data:
                continue

            seq = await ucsc_fetch_sequence(
                http_client, ucsc_data["chrom"], ucsc_data["txStart"], ucsc_data["txEnd"]
            )
            if not seq:
                continue

            gc = compute_gc_content(seq)
            gene_results.append({
                "symbol": g["symbol"],
                "chrom": ucsc_data["chrom"],
                "txStart": ucsc_data["txStart"],
                "txEnd": ucsc_data["txEnd"],
                "transcript": ucsc_data["name"],
                "gc_content": gc,
            })

        if not gene_results:
            continue

        # Build answer JSON
        answer_obj = {}
        for gr in gene_results:
            answer_obj[f"{gr['symbol']}_gc_content"] = f"{gr['gc_content']:.2f}"
        answer = json.dumps(answer_obj)

        source_parts = [f"{gr['symbol']}:{gr['chrom']}:{gr['txStart']}-{gr['txEnd']}" for gr in gene_results]
        source_data = ",".join(source_parts)

        gene_names = ", ".join(gr["symbol"] for gr in gene_results)
        fact = f"GC content computed from hg38 genomic sequences for genes: {gene_names}. " + \
               "; ".join(f"{gr['symbol']} ({gr['transcript']}, {gr['chrom']}:{gr['txStart']}-{gr['txEnd']}): GC={gr['gc_content']:.2f}" for gr in gene_results)

        question = await generate_question_text(
            oai_client, "gc_content", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question,
            answer=answer,
            domain="gc_content",
            source_data=source_data,
            grading_type="numeric_tolerance",
            tolerance=0.02,
        ))
        print(f"  [{len(pairs)}/{target}] GC content for {gene_names}")
        await asyncio.sleep(0.3)

    return pairs


async def generate_gene_span_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    genes: list[dict],
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate gene_genomic_span domain tasks."""
    print(f"\n{'='*60}")
    print("Generating gene_genomic_span tasks")
    print(f"{'='*60}")

    pairs = []
    used_genes: set[str] = set()

    for g in genes:
        if len(pairs) >= target:
            break
        if g["symbol"] in used_genes:
            continue

        ucsc_data = g.get("_ucsc")
        if not ucsc_data:
            ucsc_data = await fetch_gene_ucsc_data(http_client, g["symbol"], g["chromosome"], g.get("ncbi_start"), g.get("ncbi_end"))
        if not ucsc_data:
            continue

        span = ucsc_data["txEnd"] - ucsc_data["txStart"]
        if span < 100:
            continue

        used_genes.add(g["symbol"])
        answer = json.dumps({"gene_span_bp": str(span)})
        source_data = f"{g['symbol']}:{ucsc_data['chrom']}:{ucsc_data['txStart']}-{ucsc_data['txEnd']}:{ucsc_data['name']}"

        fact = f"The canonical transcript {ucsc_data['name']} of gene {g['symbol']} spans from {ucsc_data['txStart']} to {ucsc_data['txEnd']} on {ucsc_data['chrom']} in hg38, a total of {span} bp."

        question = await generate_question_text(
            oai_client, "gene_genomic_span", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question,
            answer=answer,
            domain="gene_genomic_span",
            source_data=source_data,
            grading_type="numeric_tolerance",
            tolerance=100,
        ))
        print(f"  [{len(pairs)}/{target}] {g['symbol']}: {span} bp")
        await asyncio.sleep(0.3)

    return pairs


async def generate_chromosome_stats_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate chromosome_stats domain tasks."""
    print(f"\n{'='*60}")
    print("Generating chromosome_stats tasks")
    print(f"{'='*60}")

    # Fetch actual sizes from UCSC
    chrom_sizes = await ucsc_fetch_chromosome_sizes(http_client)

    pairs = []
    chroms = list(HG38_CHROMOSOMES.keys())

    # Type 1: Individual chromosome lengths (25 questions)
    for chrom in chroms:
        if len(pairs) >= min(25, target):
            break
        size = chrom_sizes.get(chrom, HG38_CHROMOSOMES[chrom])
        answer = json.dumps({"chromosome_length_bp": str(size)})
        source_data = f"{chrom}:length"
        fact = f"Chromosome {chrom} in hg38 has a total length of {size} base pairs."

        question = await generate_question_text(
            oai_client, "chromosome_stats", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="chromosome_stats",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {chrom} length: {size}")
        await asyncio.sleep(0.3)

    # Type 2: Comparative questions (25 questions)
    random.shuffle(chroms)
    for i in range(0, len(chroms) - 1, 2):
        if len(pairs) >= min(50, target):
            break
        c1, c2 = chroms[i], chroms[i + 1]
        s1 = chrom_sizes.get(c1, HG38_CHROMOSOMES[c1])
        s2 = chrom_sizes.get(c2, HG38_CHROMOSOMES[c2])
        longer = c1 if s1 > s2 else c2
        diff = abs(s1 - s2)
        answer = json.dumps({"longer_chromosome": longer, "length_difference_bp": str(diff)})
        source_data = f"{c1}:{s1},{c2}:{s2}"
        fact = f"In hg38, {c1} is {s1} bp and {c2} is {s2} bp. The longer is {longer} by {diff} bp."

        question = await generate_question_text(
            oai_client, "chromosome_stats", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="chromosome_stats",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {c1} vs {c2}: {longer} longer by {diff}")
        await asyncio.sleep(0.3)

    # Type 3: Size ranking questions (25 questions)
    sorted_chroms = sorted(HG38_CHROMOSOMES.items(), key=lambda x: x[1], reverse=True)
    for rank_idx in range(min(25, target - len(pairs))):
        if len(pairs) >= min(75, target):
            break
        rank = rank_idx + 1
        chrom, size = sorted_chroms[rank_idx % len(sorted_chroms)]
        answer = json.dumps({"chromosome": chrom, "rank": str(rank), "length_bp": str(size)})
        source_data = f"rank:{rank}:{chrom}:{size}"
        fact = f"In hg38, {chrom} is the {rank}th largest chromosome with {size} bp."

        question = await generate_question_text(
            oai_client, "chromosome_stats", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="chromosome_stats",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] Rank {rank}: {chrom}")
        await asyncio.sleep(0.3)

    # Type 4: Sum/total questions and misc (remaining to 100)
    sum_attempts = 0
    while len(pairs) < target:
        sum_attempts += 1
        # Pick 3-5 random chromosomes, ask for their total
        n = random.choice([2, 3, 4, 5])
        selected = random.sample(chroms, min(n, len(chroms)))
        total = sum(chrom_sizes.get(c, HG38_CHROMOSOMES[c]) for c in selected)
        answer = json.dumps({"total_length_bp": str(total)})
        source_data = ",".join(f"{c}:{chrom_sizes.get(c, HG38_CHROMOSOMES[c])}" for c in selected)
        chrom_list = ", ".join(selected)
        fact = f"The combined length of chromosomes {chrom_list} in hg38 is {total} bp."

        question = await generate_question_text(
            oai_client, "chromosome_stats", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            if sum_attempts > target * 3:
                break
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="chromosome_stats",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] Combined: {chrom_list}")
        await asyncio.sleep(0.3)

    return pairs


async def generate_cytoband_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate cytoband_mapping domain tasks."""
    print(f"\n{'='*60}")
    print("Generating cytoband_mapping tasks")
    print(f"{'='*60}")

    pairs = []
    all_cytobands: dict[str, list[dict]] = {}

    # Fetch cytobands for all standard chromosomes
    for chrom in STANDARD_CHROMS:
        bands = await ucsc_fetch_cytobands(http_client, chrom)
        if bands:
            all_cytobands[chrom] = bands
            await asyncio.sleep(0.2)

    if not all_cytobands:
        print("  ERROR: Could not fetch cytoband data")
        return pairs

    # Type 1: Position → cytoband (50 questions)
    used_bands: set[str] = set()
    attempts = 0
    while len(pairs) < min(50, target) and attempts < 200:
        attempts += 1
        chrom = random.choice(list(all_cytobands.keys()))
        bands = all_cytobands[chrom]
        if not bands:
            continue

        band = random.choice(bands)
        band_start = band.get("chromStart", 0)
        band_end = band.get("chromEnd", 0)
        band_name = band.get("name", "")
        chrom_num = chrom.replace("chr", "")
        full_band = f"{chrom_num}{band_name}"

        if full_band in used_bands or not band_name:
            continue

        # Pick a random position within this band
        if band_end <= band_start:
            continue
        pos = random.randint(band_start, band_end - 1)

        used_bands.add(full_band)
        answer = json.dumps({"cytoband": full_band})
        source_data = f"{chrom}:{pos}:band={full_band}"
        fact = f"Position {chrom}:{pos} in hg38 falls within cytoband {full_band} (coordinates {band_start}-{band_end})."

        question = await generate_question_text(
            oai_client, "cytoband_mapping", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="cytoband_mapping",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {chrom}:{pos} → {full_band}")
        await asyncio.sleep(0.3)

    # Type 2: Cytoband → coordinates (50 questions)
    used_bands_reverse: set[str] = set()
    attempts = 0
    while len(pairs) < target and attempts < 200:
        attempts += 1
        chrom = random.choice(list(all_cytobands.keys()))
        bands = all_cytobands[chrom]
        if not bands:
            continue

        band = random.choice(bands)
        band_name = band.get("name", "")
        chrom_num = chrom.replace("chr", "")
        full_band = f"{chrom_num}{band_name}"
        band_start = band.get("chromStart", 0)
        band_end = band.get("chromEnd", 0)

        if full_band in used_bands_reverse or not band_name:
            continue

        used_bands_reverse.add(full_band)
        answer = json.dumps({"start": str(band_start), "end": str(band_end)})
        source_data = f"band={full_band}:{chrom}:{band_start}-{band_end}"
        fact = f"Cytoband {full_band} on {chrom} in hg38 spans from position {band_start} to {band_end}."

        question = await generate_question_text(
            oai_client, "cytoband_mapping", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="cytoband_mapping",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {full_band} → {band_start}-{band_end}")
        await asyncio.sleep(0.3)

    return pairs


async def generate_intergenic_distance_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    genes: list[dict],
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate intergenic_distance domain tasks.

    Strategy 1: Use pre-validated genes grouped by chromosome.
    Strategy 2 (fallback): Fetch all genes in random 2Mb windows from UCSC to
    find adjacent non-overlapping gene pairs directly.
    """
    print(f"\n{'='*60}")
    print("Generating intergenic_distance tasks")
    print(f"{'='*60}")

    pairs = []
    used_gene_pairs: set[str] = set()

    # ---- Strategy 1: Use pre-validated genes ----
    genes_by_chrom: dict[str, list[dict]] = {}
    for g in genes:
        ucsc = g.get("_ucsc")
        if not ucsc:
            continue
        chrom = g["chromosome"]
        if chrom not in genes_by_chrom:
            genes_by_chrom[chrom] = []
        genes_by_chrom[chrom].append({**g, **ucsc})

    for chrom, chrom_genes in genes_by_chrom.items():
        if len(pairs) >= target:
            break
        if len(chrom_genes) < 2:
            continue

        chrom_genes.sort(key=lambda x: x["txStart"])
        for i in range(len(chrom_genes) - 1):
            if len(pairs) >= target:
                break
            g1 = chrom_genes[i]
            g2 = chrom_genes[i + 1]
            pair_key = f"{g1['symbol']}:{g2['symbol']}"
            if pair_key in used_gene_pairs:
                continue
            distance = g2["txStart"] - g1["txEnd"]
            if distance <= 0:
                continue

            used_gene_pairs.add(pair_key)
            answer = json.dumps({"intergenic_distance_bp": str(distance)})
            source_data = f"{g1['symbol']}:{chrom}:{g1['txEnd']},{g2['symbol']}:{chrom}:{g2['txStart']}"
            fact = f"On {chrom} in hg38, {g1['symbol']} ends at {g1['txEnd']} and {g2['symbol']} starts at {g2['txStart']}. The intergenic distance is {distance} bp."

            question = await generate_question_text(
                oai_client, "intergenic_distance", fact, answer, reference_examples
            )
            if not question or question in existing_questions:
                continue

            existing_questions.add(question)
            pairs.append(QAPair(
                question=question, answer=answer, domain="intergenic_distance",
                source_data=source_data, grading_type="numeric_tolerance",
                tolerance=100,
            ))
            print(f"  [{len(pairs)}/{target}] {g1['symbol']} → {g2['symbol']}: {distance} bp")
            await asyncio.sleep(0.3)

    # ---- Strategy 2: Fetch genes in random 2Mb windows from UCSC ----
    if len(pairs) < target:
        print(f"  Strategy 1 yielded {len(pairs)} pairs, using Strategy 2 (random UCSC windows)...")
        attempts = 0
        max_attempts = (target - len(pairs)) * 5
        while len(pairs) < target and attempts < max_attempts:
            attempts += 1
            chrom = random.choice(STANDARD_CHROMS)
            chrom_size = HG38_CHROMOSOMES[chrom]
            window = 2_000_000
            margin = max(5_000_000, chrom_size // 10)
            start = random.randint(margin, chrom_size - margin - window)
            end = start + window

            records = await ucsc_fetch_gene_track(http_client, chrom=chrom, start=start, end=end)
            if not records:
                continue

            # Parse and find NM_ transcripts, pick one per gene symbol
            seen_symbols: dict[str, dict] = {}
            for r in records:
                parsed = parse_gene_record(r)
                if not parsed["name"].startswith("NM_"):
                    continue
                sym = parsed["name2"]
                if not sym or sym in seen_symbols:
                    continue
                if parsed["exonCount"] < 2:
                    continue
                seen_symbols[sym] = parsed

            if len(seen_symbols) < 2:
                continue

            # Sort by txStart
            sorted_genes = sorted(seen_symbols.values(), key=lambda x: x["txStart"])
            for i in range(len(sorted_genes) - 1):
                if len(pairs) >= target:
                    break
                g1 = sorted_genes[i]
                g2 = sorted_genes[i + 1]
                pair_key = f"{g1['name2']}:{g2['name2']}"
                if pair_key in used_gene_pairs:
                    continue
                distance = g2["txStart"] - g1["txEnd"]
                if distance <= 0:
                    continue

                used_gene_pairs.add(pair_key)
                answer = json.dumps({"intergenic_distance_bp": str(distance)})
                source_data = f"{g1['name2']}:{chrom}:{g1['txEnd']},{g2['name2']}:{chrom}:{g2['txStart']}"
                fact = f"On {chrom} in hg38, {g1['name2']} ({g1['name']}) ends at {g1['txEnd']} and {g2['name2']} ({g2['name']}) starts at {g2['txStart']}. The intergenic distance is {distance} bp."

                question = await generate_question_text(
                    oai_client, "intergenic_distance", fact, answer, reference_examples
                )
                if not question or question in existing_questions:
                    continue

                existing_questions.add(question)
                pairs.append(QAPair(
                    question=question, answer=answer, domain="intergenic_distance",
                    source_data=source_data, grading_type="numeric_tolerance",
                    tolerance=100,
                ))
                print(f"  [{len(pairs)}/{target}] {g1['name2']} → {g2['name2']}: {distance} bp (window scan)")
                await asyncio.sleep(0.3)

    return pairs


async def generate_exon_properties_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    genes: list[dict],
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate exon_properties domain tasks."""
    print(f"\n{'='*60}")
    print("Generating exon_properties tasks")
    print(f"{'='*60}")

    pairs = []
    used_genes: set[str] = set()

    for g in genes:
        if len(pairs) >= target:
            break
        if g["symbol"] in used_genes:
            continue

        ucsc_data = g.get("_ucsc")
        if not ucsc_data:
            ucsc_data = await fetch_gene_ucsc_data(http_client, g["symbol"], g["chromosome"], g.get("ncbi_start"), g.get("ncbi_end"))
        if not ucsc_data:
            continue

        exon_count = ucsc_data["exonCount"]
        exon_starts = ucsc_data["exonStarts"]
        exon_ends = ucsc_data["exonEnds"]

        if exon_count < 2 or len(exon_starts) != len(exon_ends):
            continue

        used_genes.add(g["symbol"])

        # Alternate between exon count and specific exon length questions
        if len(pairs) % 2 == 0:
            # Exon count question
            answer = json.dumps({"exon_count": str(exon_count)})
            source_data = f"{g['symbol']}:{ucsc_data['name']}:exon_count={exon_count}"
            fact = f"The canonical transcript {ucsc_data['name']} of {g['symbol']} on {ucsc_data['chrom']} has {exon_count} exons."

        else:
            # Specific exon length question
            exon_idx = random.randint(0, min(exon_count - 1, len(exon_starts) - 1))
            exon_len = exon_ends[exon_idx] - exon_starts[exon_idx]
            exon_num = exon_idx + 1  # 1-indexed for human readability
            answer = json.dumps({"exon_length_bp": str(exon_len)})
            source_data = f"{g['symbol']}:{ucsc_data['name']}:exon{exon_num}={exon_starts[exon_idx]}-{exon_ends[exon_idx]}"
            fact = f"Exon {exon_num} of {g['symbol']} ({ucsc_data['name']}) on {ucsc_data['chrom']} spans {exon_starts[exon_idx]}-{exon_ends[exon_idx]}, length {exon_len} bp."

        question = await generate_question_text(
            oai_client, "exon_properties", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="exon_properties",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {g['symbol']} exon data")
        await asyncio.sleep(0.3)

    return pairs


async def generate_nucleotide_composition_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate nucleotide_composition domain tasks.

    Uses 0-based UCSC coordinates internally but presents 1-based in questions.
    """
    print(f"\n{'='*60}")
    print("Generating nucleotide_composition tasks")
    print(f"{'='*60}")

    pairs = []
    attempts = 0
    max_attempts = target * 3

    while len(pairs) < target and attempts < max_attempts:
        attempts += 1
        chrom = random.choice(STANDARD_CHROMS)
        chrom_size = HG38_CHROMOSOMES[chrom]
        window_size = random.choice([500, 1000, 1000, 2000, 5000])
        margin = max(1000000, chrom_size // 20)
        # 0-based coords for UCSC
        ucsc_start = random.randint(margin, chrom_size - margin - window_size)
        ucsc_end = ucsc_start + window_size
        # 1-based coords for question
        start_1based = ucsc_start + 1
        end_1based = ucsc_end  # 0-based exclusive end = 1-based inclusive end

        seq = await ucsc_fetch_sequence(http_client, chrom, ucsc_start, ucsc_end)
        if not seq or len(seq) != window_size:
            continue

        # Skip sequences with too many Ns
        n_count = seq.count("N")
        if n_count > len(seq) * 0.1:
            continue

        counts = count_nucleotides(seq)
        answer = json.dumps({k: str(v) for k, v in counts.items()})
        source_data = f"{chrom}:{start_1based}-{end_1based}(1-based)"
        fact = f"Region {chrom}:{start_1based}-{end_1based} in hg38 ({window_size} bp) contains: A={counts['A']}, T={counts['T']}, G={counts['G']}, C={counts['C']}."

        question = await generate_question_text(
            oai_client, "nucleotide_composition", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="nucleotide_composition",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {chrom}:{start_1based}-{end_1based} A={counts['A']} T={counts['T']} G={counts['G']} C={counts['C']}")
        await asyncio.sleep(0.3)

    return pairs


async def generate_coding_noncoding_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    genes: list[dict],
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate coding_noncoding_ratio domain tasks."""
    print(f"\n{'='*60}")
    print("Generating coding_noncoding_ratio tasks")
    print(f"{'='*60}")

    pairs = []
    used_genes: set[str] = set()

    for g in genes:
        if len(pairs) >= target:
            break
        if g["symbol"] in used_genes:
            continue

        ucsc_data = g.get("_ucsc")
        if not ucsc_data:
            ucsc_data = await fetch_gene_ucsc_data(http_client, g["symbol"], g["chromosome"], g.get("ncbi_start"), g.get("ncbi_end"))
        if not ucsc_data:
            continue

        exon_starts = ucsc_data["exonStarts"]
        exon_ends = ucsc_data["exonEnds"]
        exon_count = ucsc_data["exonCount"]

        if exon_count < 2 or len(exon_starts) != len(exon_ends):
            continue

        total_span = ucsc_data["txEnd"] - ucsc_data["txStart"]
        if total_span < 1000:
            continue

        total_exonic = sum(exon_ends[i] - exon_starts[i] for i in range(len(exon_starts)))
        total_intronic = total_span - total_exonic
        intronic_pct = round(total_intronic / total_span * 100, 1)

        if intronic_pct < 1.0:
            continue

        used_genes.add(g["symbol"])
        answer = json.dumps({"intronic_percentage": str(intronic_pct)})
        source_data = f"{g['symbol']}:{ucsc_data['name']}:span={total_span}:exonic={total_exonic}:intronic={total_intronic}"
        fact = f"Gene {g['symbol']} ({ucsc_data['name']}) on {ucsc_data['chrom']}: total span = {total_span} bp, total exonic = {total_exonic} bp, total intronic = {total_intronic} bp, intronic percentage = {intronic_pct}%."

        question = await generate_question_text(
            oai_client, "coding_noncoding_ratio", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="coding_noncoding_ratio",
            source_data=source_data, grading_type="numeric_tolerance",
            tolerance=1.0,
        ))
        print(f"  [{len(pairs)}/{target}] {g['symbol']}: {intronic_pct}% intronic")
        await asyncio.sleep(0.3)

    return pairs


async def generate_sequence_motif_tasks(
    http_client: httpx.AsyncClient,
    oai_client: AsyncOpenAI,
    reference_examples: str,
    existing_questions: set[str],
    target: int = 100,
) -> list[QAPair]:
    """Generate sequence_motif domain tasks.

    Uses 0-based UCSC coordinates internally but presents 1-based in questions.
    """
    print(f"\n{'='*60}")
    print("Generating sequence_motif tasks")
    print(f"{'='*60}")

    pairs = []
    attempts = 0
    max_attempts = target * 3
    motif_names = list(RESTRICTION_SITES.keys())

    while len(pairs) < target and attempts < max_attempts:
        attempts += 1
        chrom = random.choice(STANDARD_CHROMS)
        chrom_size = HG38_CHROMOSOMES[chrom]
        window_size = random.choice([50000, 100000, 100000, 200000])
        margin = max(1000000, chrom_size // 20)
        # 0-based for UCSC
        ucsc_start = random.randint(margin, chrom_size - margin - window_size)
        ucsc_end = ucsc_start + window_size
        # 1-based for questions
        start_1based = ucsc_start + 1
        end_1based = ucsc_end

        motif_name = random.choice(motif_names)
        motif_seq = RESTRICTION_SITES[motif_name]

        seq = await ucsc_fetch_sequence(http_client, chrom, ucsc_start, ucsc_end)
        if not seq or len(seq) < window_size * 0.9:
            continue

        # Skip if too many Ns
        n_count = seq.count("N")
        if n_count > len(seq) * 0.1:
            continue

        motif_count = count_motif(seq, motif_seq)
        if motif_count == 0:
            continue  # Boring question

        answer = json.dumps({"motif": motif_seq, "motif_name": motif_name, "count": str(motif_count)})
        source_data = f"{chrom}:{start_1based}-{end_1based}(1-based):motif={motif_name}({motif_seq}):count={motif_count}"
        fact = f"In region {chrom}:{start_1based}-{end_1based} ({window_size} bp) of hg38, the {motif_name} recognition sequence {motif_seq} appears {motif_count} times."

        question = await generate_question_text(
            oai_client, "sequence_motif", fact, answer, reference_examples
        )
        if not question or question in existing_questions:
            continue

        existing_questions.add(question)
        pairs.append(QAPair(
            question=question, answer=answer, domain="sequence_motif",
            source_data=source_data, grading_type="exact_match",
        ))
        print(f"  [{len(pairs)}/{target}] {chrom}:{start_1based}-{end_1based} {motif_name}({motif_seq}): {motif_count}")
        await asyncio.sleep(0.3)

    return pairs


# ============= Progress Management =============

def save_one_qa(qa: QAPair, path: Path) -> None:
    """Append a single QA pair to the progress JSONL file."""
    record = {
        "question": qa.question,
        "answer": qa.answer,
        "domain": qa.domain,
        "source_data": qa.source_data,
        "grading_type": qa.grading_type,
        "tolerance": qa.tolerance,
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_progress(path: Path) -> list[QAPair]:
    """Load previous progress from JSONL."""
    if not path.exists():
        return []
    pairs = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            pairs.append(QAPair(
                question=data["question"],
                answer=data["answer"],
                domain=data["domain"],
                source_data=data["source_data"],
                grading_type=data["grading_type"],
                tolerance=data.get("tolerance", 0.0),
            ))
    return pairs


# ============= Main =============

async def main():
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        print("ERROR: Set OPENAI_API_KEY environment variable")
        sys.exit(1)

    ncbi_api_key = os.environ.get("NCBI_API_KEY")
    if ncbi_api_key:
        print("Using NCBI API key for elevated rate limits")
        global RATE_LIMIT_DELAY
        RATE_LIMIT_DELAY = 0.11
    else:
        print("No NCBI_API_KEY set -- using default rate limit")

    oai_client = AsyncOpenAI(api_key=openai_api_key)
    reference_examples = load_reference_examples()

    # Load progress
    all_qa_pairs = load_progress(PROGRESS_JSONL)
    existing_questions = {qa.question for qa in all_qa_pairs}

    if all_qa_pairs:
        print(f"Loaded {len(all_qa_pairs)} existing QA pairs from progress file")
        domain_counts: dict[str, int] = {}
        for qa in all_qa_pairs:
            domain_counts[qa.domain] = domain_counts.get(qa.domain, 0) + 1
        for d, c in sorted(domain_counts.items()):
            print(f"  {d}: {c}")

    async with httpx.AsyncClient() as http_client:
        # Discover genes -- shared across ALL gene-based domains.
        # Each domain tracks its own used-genes set, so the same gene pool
        # can serve gc_content, gene_genomic_span, exon_properties, and
        # coding_noncoding_ratio independently.
        genes = await discover_genes(http_client, ncbi_api_key, target_count=2000)
        random.shuffle(genes)

        # Pre-validate genes: fetch UCSC data once and cache it so every
        # domain generator doesn't have to re-fetch (and potentially fail).
        print("\nPre-validating genes against UCSC ncbiRefSeqCurated...")
        validated_genes: list[dict] = []
        for idx, g in enumerate(genes):
            ucsc_data = await fetch_gene_ucsc_data(
                http_client, g["symbol"], g["chromosome"],
                g.get("ncbi_start"), g.get("ncbi_end"),
            )
            if ucsc_data and ucsc_data["exonCount"] >= 2:
                g["_ucsc"] = ucsc_data  # cache
                validated_genes.append(g)
            if (idx + 1) % 50 == 0:
                print(f"  Validated {idx + 1}/{len(genes)}, usable so far: {len(validated_genes)}")
        print(f"  Total validated genes with UCSC data: {len(validated_genes)}")

        # Process each domain -- gene-based domains all receive the full
        # validated gene list and filter internally.
        domain_generators = {
            "reference_sequence": lambda: generate_reference_sequence_tasks(
                http_client, oai_client, reference_examples, existing_questions),
            "gc_content": lambda: generate_gc_content_tasks(
                http_client, oai_client, validated_genes, reference_examples, existing_questions),
            "gene_genomic_span": lambda: generate_gene_span_tasks(
                http_client, oai_client, validated_genes, reference_examples, existing_questions),
            "chromosome_stats": lambda: generate_chromosome_stats_tasks(
                http_client, oai_client, reference_examples, existing_questions),
            "cytoband_mapping": lambda: generate_cytoband_tasks(
                http_client, oai_client, reference_examples, existing_questions),
            "intergenic_distance": lambda: generate_intergenic_distance_tasks(
                http_client, oai_client, validated_genes, reference_examples, existing_questions),
            "exon_properties": lambda: generate_exon_properties_tasks(
                http_client, oai_client, validated_genes, reference_examples, existing_questions),
            "nucleotide_composition": lambda: generate_nucleotide_composition_tasks(
                http_client, oai_client, reference_examples, existing_questions),
            "coding_noncoding_ratio": lambda: generate_coding_noncoding_tasks(
                http_client, oai_client, validated_genes, reference_examples, existing_questions),
            "sequence_motif": lambda: generate_sequence_motif_tasks(
                http_client, oai_client, reference_examples, existing_questions),
        }

        for domain in DOMAINS:
            existing_count = sum(1 for qa in all_qa_pairs if qa.domain == domain)
            remaining = TARGET_PER_DOMAIN - existing_count
            if remaining <= 0:
                print(f"\nSkipping {domain} (already have {existing_count}/{TARGET_PER_DOMAIN})")
                continue

            try:
                generator = domain_generators[domain]
                domain_pairs = await generator()
                for qa in domain_pairs:
                    save_one_qa(qa, PROGRESS_JSONL)
                all_qa_pairs.extend(domain_pairs)
            except Exception as e:
                print(f"  Domain processing error for {domain}: {e}")
                import traceback
                traceback.print_exc()

    # Final output with IDs
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Total QA pairs: {len(all_qa_pairs)}")

    domain_counters: dict[str, int] = {}
    output_records = []

    for qa in all_qa_pairs:
        domain_counters[qa.domain] = domain_counters.get(qa.domain, 0) + 1
        idx = domain_counters[qa.domain]
        record = {
            "id": f"ncbigenometrain_train_{qa.domain}_{idx:03d}",
            "question": qa.question,
            "answer": qa.answer,
            "domain": qa.domain,
            "source_data": qa.source_data,
            "grading_type": qa.grading_type,
            "tolerance": qa.tolerance,
        }
        output_records.append(record)

    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSONL, "w") as f:
        for record in output_records:
            f.write(json.dumps(record) + "\n")

    print(f"\nSaved to {OUTPUT_JSONL}")
    print(f"\nDomain distribution:")
    for domain, count in sorted(domain_counters.items()):
        print(f"  {domain}: {count}")

    # Print sample
    print(f"\nSample QA pairs:")
    for qa in all_qa_pairs[:5]:
        print(f"\n  Q: {qa.question}")
        print(f"  A: {qa.answer[:100]}...")
        print(f"  Domain: {qa.domain}")
        print(f"  Grading: {qa.grading_type}")


if __name__ == "__main__":
    asyncio.run(main())
