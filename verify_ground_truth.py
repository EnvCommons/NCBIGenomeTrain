"""Verify ground truth data against live UCSC API."""
import json
import httpx
import asyncio


UCSC_API = "https://api.genome.ucsc.edu"


async def verify_reference_sequence():
    """Verify a reference_sequence entry."""
    print("=== Verifying reference_sequence ===")
    # Entry: chr8:113803932-113804031 (1-based) → 0-based [113803931, 113804031)
    expected = "TTTGTGTACAACATGTTTTGAAATATGTATACACAGAAGAATGCTAAAACCTAATTAACATATGCATTACTTCACATATTTATTTATGGTGGGCACACTT"

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/getData/sequence",
            params={"genome": "hg38", "chrom": "chr8", "start": "113803931", "end": "113804031"},
            timeout=30,
        )
        data = resp.json()
        seq = data.get("dna", "").upper()

    print(f"  API seq len: {len(seq)}, Expected len: {len(expected)}")
    match = seq == expected
    print(f"  Match: {match}")
    if not match:
        print(f"  API: {seq}")
        print(f"  Exp: {expected}")
    return match


async def verify_chromosome_stats():
    """Verify chromosome length for chr1."""
    print("\n=== Verifying chromosome_stats ===")
    expected_len = 248956422

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/list/chromosomes",
            params={"genome": "hg38"},
            timeout=30,
        )
        data = resp.json()
        sizes = data.get("chromosomes", {})
        actual = sizes.get("chr1", 0)

    print(f"  Expected chr1 length: {expected_len}")
    print(f"  API chr1 length: {actual}")
    match = actual == expected_len
    print(f"  Match: {match}")
    return match


async def verify_gc_content():
    """Verify GC content for SUZ12 (chr17:31937006-32001038)."""
    print("\n=== Verifying gc_content (SUZ12) ===")
    expected_gc = 41.0  # percent, matching compute_gc_content

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/getData/sequence",
            params={"genome": "hg38", "chrom": "chr17", "start": "31937006", "end": "32001038"},
            timeout=30,
        )
        data = resp.json()
        seq = data.get("dna", "").upper()

    gc_count = sum(1 for c in seq if c in "GC")
    actual_gc = round(gc_count / len(seq) * 100, 2)
    print(f"  Seq length: {len(seq)}")
    print(f"  Expected GC: {expected_gc}%")
    print(f"  Computed GC: {actual_gc}%")
    match = abs(actual_gc - expected_gc) <= 2.0
    print(f"  Match (within tol 2.0 percentage points): {match}")
    return match


async def verify_gene_span():
    """Verify gene span for SUZ12."""
    print("\n=== Verifying gene_genomic_span (SUZ12) ===")
    # Source: SUZ12:chr17:31937006-32001038:NM_001321207.2
    expected_span = 64032
    actual_span = 32001038 - 31937006
    print(f"  Expected span: {expected_span}")
    print(f"  Computed span (32001038-31937006): {actual_span}")
    match = actual_span == expected_span
    print(f"  Match: {match}")
    return match


async def verify_cytoband():
    """Verify cytoband for chr22:48153177."""
    print("\n=== Verifying cytoband_mapping ===")
    expected_band = "22q13.32"

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/getData/track",
            params={"genome": "hg38", "track": "cytoBandIdeo", "chrom": "chr22"},
            timeout=30,
        )
        data = resp.json()
        bands = data.get("cytoBandIdeo", [])

    pos = 48153177
    found_band = None
    for band in bands:
        if isinstance(band, dict):
            start = band.get("chromStart", 0)
            end = band.get("chromEnd", 0)
            if start <= pos < end:
                name = band.get("name", "")
                found_band = f"22{name}"
                break

    print(f"  Position: chr22:{pos}")
    print(f"  Expected band: {expected_band}")
    print(f"  Found band: {found_band}")
    match = found_band == expected_band
    print(f"  Match: {match}")
    return match


async def verify_nucleotide_composition():
    """Verify nucleotide counts for chr14:65743229-65744228 (1-based)."""
    print("\n=== Verifying nucleotide_composition ===")
    # 1-based [65743229, 65744228] → 0-based [65743228, 65744228)
    expected = {"A": 285, "T": 347, "G": 176, "C": 192}

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/getData/sequence",
            params={"genome": "hg38", "chrom": "chr14", "start": "65743228", "end": "65744228"},
            timeout=30,
        )
        data = resp.json()
        seq = data.get("dna", "").upper()

    actual = {"A": seq.count("A"), "T": seq.count("T"), "G": seq.count("G"), "C": seq.count("C")}
    print(f"  Seq length: {len(seq)}")
    print(f"  Expected: {expected}")
    print(f"  Actual:   {actual}")
    match = actual == expected
    print(f"  Match: {match}")
    return match


async def verify_exon_count():
    """Verify exon count for SUZ12 NM_001321207.2."""
    print("\n=== Verifying exon_properties (SUZ12 exon count) ===")
    expected_count = 15

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/getData/track",
            params={
                "genome": "hg38",
                "track": "ncbiRefSeqCurated",
                "chrom": "chr17",
                "start": "31930000",
                "end": "32010000",
            },
            timeout=60,
        )
        data = resp.json()

    # Find NM_001321207 in the results
    records = data.get("ncbiRefSeqCurated", [])
    if isinstance(records, dict):
        flat = []
        for v in records.values():
            if isinstance(v, list):
                flat.extend(v)
        records = flat

    found = None
    for r in records:
        name = r.get("name", "")
        if name.startswith("NM_001321207"):
            found = r
            break

    if found:
        actual_count = found.get("exonCount", 0)
        print(f"  Transcript: {found.get('name')}")
        print(f"  Expected exon count: {expected_count}")
        print(f"  Actual exon count: {actual_count}")
        match = actual_count == expected_count
        print(f"  Match: {match}")
        return match
    else:
        print("  ERROR: Transcript NM_001321207 not found in UCSC data")
        return False


async def verify_sequence_motif():
    """Verify motif count for SalI (GTCGAC) in chr15:89272384-89472383 (1-based)."""
    print("\n=== Verifying sequence_motif ===")
    # 1-based [89272384, 89472383] → 0-based [89272383, 89472383)
    expected_count = 3
    motif = "GTCGAC"

    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{UCSC_API}/getData/sequence",
            params={"genome": "hg38", "chrom": "chr15", "start": "89272383", "end": "89472383"},
            timeout=30,
        )
        data = resp.json()
        seq = data.get("dna", "").upper()

    count = 0
    start = 0
    while True:
        idx = seq.find(motif, start)
        if idx == -1:
            break
        count += 1
        start = idx + 1

    print(f"  Seq length: {len(seq)}")
    print(f"  Motif: {motif}")
    print(f"  Expected count: {expected_count}")
    print(f"  Actual count: {count}")
    match = count == expected_count
    print(f"  Match: {match}")
    return match


async def verify_intergenic_distance():
    """Verify intergenic distance between TRPV1 and ALOX15 on chr17."""
    print("\n=== Verifying intergenic_distance (TRPV1 → ALOX15) ===")
    # Source: TRPV1:chr17:3609411,ALOX15:chr17:4630918
    expected_distance = 1021507
    actual_distance = 4630918 - 3609411
    print(f"  TRPV1 txEnd: 3609411")
    print(f"  ALOX15 txStart: 4630918")
    print(f"  Expected distance: {expected_distance}")
    print(f"  Computed distance: {actual_distance}")
    match = actual_distance == expected_distance
    print(f"  Match: {match}")
    return match


async def verify_coding_noncoding():
    """Verify intronic percentage for SUZ12."""
    print("\n=== Verifying coding_noncoding_ratio (SUZ12) ===")
    # Source: SUZ12:NM_001321207.2:span=64032:exonic=4426:intronic=59606
    expected_pct = 93.1
    span = 64032
    exonic = 4426
    intronic = span - exonic
    actual_pct = round(intronic / span * 100, 1)
    print(f"  Span: {span}, Exonic: {exonic}, Intronic: {intronic}")
    print(f"  Expected intronic %: {expected_pct}")
    print(f"  Computed intronic %: {actual_pct}")
    match = abs(actual_pct - expected_pct) <= 1.0
    print(f"  Match (within tol 1.0): {match}")
    return match


async def main():
    results = []
    results.append(("reference_sequence", await verify_reference_sequence()))
    results.append(("chromosome_stats", await verify_chromosome_stats()))
    results.append(("gc_content", await verify_gc_content()))
    results.append(("gene_genomic_span", await verify_gene_span()))
    results.append(("cytoband_mapping", await verify_cytoband()))
    results.append(("nucleotide_composition", await verify_nucleotide_composition()))
    results.append(("exon_properties", await verify_exon_count()))
    results.append(("sequence_motif", await verify_sequence_motif()))
    results.append(("intergenic_distance", await verify_intergenic_distance()))
    results.append(("coding_noncoding_ratio", await verify_coding_noncoding()))

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    passed = sum(1 for _, r in results if r)
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
    print(f"\n  {passed}/{len(results)} passed")


if __name__ == "__main__":
    asyncio.run(main())
