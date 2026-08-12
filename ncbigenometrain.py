"""
NCBIGenomeTrain Environment

A training environment with 700 QA pairs across 7 genome-level domains.
Agents research questions using web search, URL fetching and a bash sandbox,
then submit structured JSON answers about the hg38 human reference genome.

Domains: reference_sequence, gc_content, chromosome_stats, cytoband_mapping,
nucleotide_composition, coding_noncoding_ratio, sequence_motif.
"""

from __future__ import annotations

import json
import re
from typing import List

import httpx
import openai
from pydantic import BaseModel, Field

from openreward import AsyncOpenReward, SandboxSettings
from openreward.environments import Environment, JSONObject, TextBlock, ToolOutput, terminal, tool
from openreward.toolsets import WebToolset
from openreward.toolsets._web_common import WebFetchParams
from constants import NCBIGENOMETRAIN_JSONL


# ============= Fetch diagnostics =============

# Content types with no useful text form, so web_fetch can say so instead of "no content".
_BINARY_CONTENT_HINTS = (
    "application/octet-stream",
    "application/x-bigwig",
    "application/x-bam",
    "application/gzip",
    "application/x-gzip",
    "application/zip",
    "application/x-2bit",
    "image/",
    "audio/",
    "video/",
)


def _is_binary_content_type(content_type: str) -> bool:
    """True when the content type names a format with no readable text form."""
    ct = content_type.lower()
    return any(hint in ct for hint in _BINARY_CONTENT_HINTS)


def _http_status_hint(status: int) -> str:
    """Describe an HTTP status in terms of what the agent should do next."""
    hints = {
        403: "HTTP 403 Forbidden — the endpoint refused the request, often a bot check "
             "or a browser-only page; try the site's REST/API endpoint instead",
        404: "HTTP 404 Not Found — check the accession, coordinates or path in the URL",
        429: "HTTP 429 Too Many Requests — this endpoint is rate-limiting; slow down or "
             "use a different data source",
        400: "HTTP 400 Bad Request — the endpoint rejected the query parameters",
        414: "HTTP 414 URI Too Long — the requested region is probably too large for this endpoint",
    }
    if status in hints:
        return hints[status]
    if 500 <= status < 600:
        return f"HTTP {status} — a server-side error at the endpoint, so retrying may help"
    return f"HTTP {status}"


def _search_failure_reason(exc: Exception) -> str:
    """Describe a web_search failure by likely cause, so a retry decision is possible."""
    name = type(exc).__name__
    text = str(exc).lower()
    if "401" in text or "unauthorized" in text or "invalid api key" in text:
        return (
            f"the search backend rejected our credentials ({name}); this is an environment "
            f"configuration problem, not something a different query will fix"
        )
    if "429" in text or "rate limit" in text or "quota" in text:
        return (
            f"the search backend is rate-limiting or out of quota ({name}); slow down, or use "
            f"web_fetch against a known endpoint instead of searching"
        )
    if "timeout" in text or "timed out" in text:
        return f"the search backend timed out ({name}); retrying may help"
    if "connect" in text or "dns" in text or "network" in text:
        return f"the search backend was unreachable ({name}: {exc})"
    return f"{name}: {exc}"


def _fetch_failure_message(url: str, tavily_error: str | None, direct_error: str | None) -> str:
    """Build a message naming what each fetch path did, so causes stay distinguishable."""
    lines = [f"Could not extract content from {url}"]
    lines.append(f"  - Tavily extract: {tavily_error or 'no content returned'}")
    lines.append(f"  - Direct HTTP fetch: {direct_error or 'no content returned'}")
    return "\n".join(lines)


# ============= Data Loading =============

def load_ncbigenometrain_data() -> dict[str, list[JSONObject]]:
    """Load all tasks from JSONL file."""
    tasks: list[JSONObject] = []
    if not NCBIGENOMETRAIN_JSONL.exists():
        return {"train": tasks}

    with open(NCBIGENOMETRAIN_JSONL, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            required = ["id", "question", "answer", "domain", "source_data", "grading_type"]
            if not all(k in data for k in required):
                continue
            tasks.append(data)

    return {"train": tasks}


ALL_DATA = load_ncbigenometrain_data()


# ============= Pydantic Models =============

class NCBIGenomeQATaskSpec(BaseModel):
    id: str
    question: str
    answer: str  # JSON string
    domain: str
    source_data: str
    grading_type: str
    tolerance: float = 0.0


NCBI_MAX_FETCH_CHARS = 100_000


class FallbackWebToolset(WebToolset):
    """WebToolset whose web_fetch falls back to a direct HTTP GET.

    Subclassing rather than defining web_fetch on the environment: the framework
    rejects a tool name defined in both an environment and its toolset, so the
    override has to live here. web_search is inherited unchanged.

    Many NCBI and UCSC endpoints answer with JSON, plain text, or a
    JavaScript-only shell, none of which a generic extractor reads usefully — so
    an errored or near-empty backend fetch retries directly over HTTP.
    """

    @tool
    async def web_fetch(self, params: WebFetchParams) -> ToolOutput:
        out = await super().web_fetch(params)
        meta = out.metadata or {}
        text = out.blocks[0].text if out.blocks else ""
        if not meta.get("error") and len(str(meta.get("content") or text).strip()) >= 10:
            return out

        direct, reason = await self.env._direct_fetch(params.url)
        if not direct:
            extra = f"\n\nDirect fetch also failed: {reason}" if reason else ""
            return ToolOutput(
                blocks=[TextBlock(type="text", text=text + extra)],
                metadata={**meta, "url": params.url, "direct_fetch_error": reason},
                reward=0.0,
                finished=False,
            )
        body = direct[:NCBI_MAX_FETCH_CHARS]
        if len(direct) > NCBI_MAX_FETCH_CHARS:
            body += "\n... (truncated)"
        return ToolOutput(
            blocks=[TextBlock(type="text", text=f"Content from {params.url}:\n\n{body}")],
            metadata={"url": params.url, "source": "direct-http", "total_length": len(direct)},
            reward=0.0,
            finished=False,
        )


class BashInput(BaseModel):
    command: str = Field(
        ...,
        description="Shell command to run in the sandbox (network and python3 available)",
    )


class SubmitAnswerParams(BaseModel):
    # A terminal tool takes at most one field — the assistant's final message,
    # which carries both the answer and whatever reasoning it chose to show.
    answer: str = Field(
        ...,
        description="The assistant's final message, containing the answer as a JSON object",
    )


# ============= Grading =============

GRADER_PROMPT = """You are evaluating an answer to a genome informatics question about the hg38 human reference genome.

Question: {question}

Expected answer (JSON): {expected}

Submitted answer: {submitted}

Grading rules:
- For DNA sequences: case-insensitive exact match required
- For numeric values (GC content, percentages): accept if within {tolerance} of expected
- For integer values (counts, lengths, distances): accept exact match or within {tolerance}
- For string values (cytobands, chromosome names): exact match required (case-insensitive)
- If the submitted answer is in a different format but contains the same information, accept it

Evaluate the answer and respond with a JSON object:
{{"result": "correct" or "incorrect" or "unsure", "explanation": "brief reasoning"}}
"""


def _normalize_value(val: str | int | float) -> str:
    """Normalize a value for comparison."""
    s = str(val).strip().strip('"').strip("'")
    # Remove commas from numbers
    s = s.replace(",", "")
    return s.lower()


def _grade_sequence_match(expected: dict, submitted: dict) -> dict:
    """Grade DNA sequence answers with case-insensitive match."""
    for key, exp_val in expected.items():
        sub_val = submitted.get(key, "")
        if not sub_val:
            # Try case-insensitive key match
            for sk, sv in submitted.items():
                if sk.lower() == key.lower():
                    sub_val = sv
                    break
        if not sub_val:
            return {"is_correct": False, "grading_response": f"Missing field: {key}"}

        exp_seq = str(exp_val).upper().strip()
        sub_seq = str(sub_val).upper().strip()
        if exp_seq != sub_seq:
            return {
                "is_correct": False,
                "grading_response": f"Sequence mismatch for {key}: expected {len(exp_seq)} bp, got {len(sub_seq)} bp",
            }
    return {"is_correct": True, "grading_response": "Sequence match correct"}


def _grade_exact_match(expected: dict, submitted: dict) -> dict:
    """Grade with exact string/numeric matching."""
    total = len(expected)
    correct = 0
    details = []

    for key, exp_val in expected.items():
        sub_val = submitted.get(key, "")
        if not sub_val:
            for sk, sv in submitted.items():
                if sk.lower() == key.lower():
                    sub_val = sv
                    break

        exp_norm = _normalize_value(exp_val)
        sub_norm = _normalize_value(sub_val)

        if exp_norm == sub_norm:
            correct += 1
        else:
            # Try numeric comparison
            try:
                if float(exp_norm) == float(sub_norm):
                    correct += 1
                else:
                    details.append(f"{key}: expected '{exp_val}', got '{sub_val}'")
            except (ValueError, TypeError):
                details.append(f"{key}: expected '{exp_val}', got '{sub_val}'")

    is_correct = correct == total
    return {
        "is_correct": is_correct,
        "grading_response": f"{correct}/{total} fields correct. " + "; ".join(details) if details else f"{correct}/{total} fields correct",
    }


def _grade_numeric_tolerance(expected: dict, submitted: dict, tolerance: float) -> dict:
    """Grade with numeric tolerance."""
    total = len(expected)
    correct = 0
    details = []

    for key, exp_val in expected.items():
        sub_val = submitted.get(key, "")
        if not sub_val:
            for sk, sv in submitted.items():
                if sk.lower() == key.lower():
                    sub_val = sv
                    break

        try:
            exp_num = float(_normalize_value(exp_val))
            sub_num = float(_normalize_value(sub_val))
            if abs(exp_num - sub_num) <= tolerance:
                correct += 1
            else:
                details.append(f"{key}: expected {exp_num}, got {sub_num} (tolerance {tolerance})")
        except (ValueError, TypeError):
            # Fall back to exact match
            if _normalize_value(exp_val) == _normalize_value(sub_val):
                correct += 1
            else:
                details.append(f"{key}: expected '{exp_val}', got '{sub_val}'")

    is_correct = correct == total
    return {
        "is_correct": is_correct,
        "grading_response": f"{correct}/{total} fields correct. " + "; ".join(details) if details else f"{correct}/{total} fields correct",
    }


# ============= Environment =============

class NCBIGenomeTrain(Environment):
    """hg38 genome-level QA environment with web search tools."""

    # web_search / web_fetch come from the SDK rather than being hand-rolled here.
    # Which provider answers is process configuration (OPENREWARD_SEARCH_BACKEND,
    # default "backsearch"), so changing search provider needs no change here.
    #
    # The toolset owns the error split too: an unfetchable page stays tool output
    # the agent can act on, while a missing key or exhausted quota raises so the
    # rollout ends with a blank reward rather than a score that reads as a bad answer.
    toolsets = [FallbackWebToolset]

    # Search hits keep their snippets, as the prompt promises. Off in the SDK by
    # default, which would force a fetch per candidate just to triage results.
    web_include_snippets = True

    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}) -> None:
        super().__init__(task_spec)
        self.config = NCBIGenomeQATaskSpec.model_validate(task_spec)

        openai_api_key = secrets.get("openai_api_key")
        if not openai_api_key:
            raise ValueError("OpenAI API key must be provided via secrets['openai_api_key']")

        # Read live by WebToolset on every tool call, so the search backend takes its
        # credentials from the session rather than the server process. The configured
        # backend picks the key it needs: `api_key` for backsearch, `tavily_api_key`
        # for tavily. No up-front check — which key is required depends on the backend.
        self.search_secrets = secrets

        self.openai_client = openai.AsyncClient(api_key=openai_api_key)

        or_api_key = secrets.get("api_key")
        if not or_api_key:
            raise ValueError("OpenReward API key must be provided via secrets['api_key']")

        self._sandbox_started = False
        self.sandbox = AsyncOpenReward(api_key=or_api_key).sandbox(SandboxSettings(
            environment="GeneralReasoning/NCBIGenomeTrain",
            image="generalreasoning/python-ds:3.12-tools",
            machine_size="1:2",
            # Network stays open: the point of bash is to pull a full region in one
            # request instead of reassembling it from paginated web_fetch pages.
            block_network=False,
        ))

    @classmethod
    def list_splits(cls) -> list[str]:
        return ["train"]

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        return ALL_DATA.get(split, [])

    async def teardown(self) -> None:
        if self._sandbox_started:
            await self.sandbox.stop()
            self._sandbox_started = False

    async def get_prompt(self) -> List[TextBlock]:
        # gc_content gold is a 0-1 fraction, so the unit has to be stated or a
        # correct percent answer grades as wrong.
        unit_hint = (
            " Express each GC content value as a decimal fraction between 0 and 1"
            " (e.g. 0.42), not as a percentage."
            if self.config.domain == "gc_content" else ""
        )
        prompt_text = (
            f"{self.config.question}\n\n"
            f"Use the available tools to research this question about the hg38 human reference genome. "
            f"You can search the web, fetch URLs from NCBI or UCSC Genome Browser, run shell commands "
            f"in a Linux sandbox (bash, with network access and Python available) to download and "
            f"compute over sequence data, and submit your answer. "
            f"Your answer must be a JSON object.{unit_hint} When you have it, reply with an ordinary "
            f"message (no tool call) containing that JSON object — that message is graded."
        )
        return [TextBlock(text=prompt_text)]

    async def _llm_grade(self, submitted_answer: str) -> dict:
        """Fallback LLM-based grading.

        Grading failures propagate: returning is_correct=False scored a rate limit or
        unparseable grader reply as a wrong answer instead of letting the platform retry.
        """
        prompt = GRADER_PROMPT.format(
            question=self.config.question,
            expected=self.config.answer,
            submitted=submitted_answer,
            tolerance=self.config.tolerance,
        )
        response = await self.openai_client.chat.completions.create(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        result_text = response.choices[0].message.content or ""
        result = json.loads(result_text)
        verdict = result.get("result", "incorrect")
        return {
            "is_correct": verdict == "correct",
            "grading_response": result_text,
        }

    async def _grade_answer(self, submitted_answer: str) -> dict:
        """Grade a submitted answer using programmatic checks with LLM fallback."""
        try:
            expected = json.loads(self.config.answer)
        except json.JSONDecodeError:
            return await self._llm_grade(submitted_answer)

        # Try to parse submitted answer as JSON
        submitted = None
        try:
            submitted = json.loads(submitted_answer)
        except json.JSONDecodeError:
            # Try to extract JSON from the string
            json_match = re.search(r'\{[^{}]+\}', submitted_answer)
            if json_match:
                try:
                    submitted = json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

        if submitted is None:
            return await self._llm_grade(submitted_answer)

        if not isinstance(submitted, dict):
            return await self._llm_grade(submitted_answer)

        grading_type = self.config.grading_type

        if grading_type == "sequence_match":
            return _grade_sequence_match(expected, submitted)
        elif grading_type == "exact_match":
            return _grade_exact_match(expected, submitted)
        elif grading_type == "numeric_tolerance":
            return _grade_numeric_tolerance(expected, submitted, self.config.tolerance)
        else:
            return await self._llm_grade(submitted_answer)

    # ============= Tools =============

    async def _direct_fetch(self, url: str) -> tuple[str | None, str | None]:
        """Fetch a URL over HTTP, returning (content, failure_reason) with exactly one set."""
        try:
            async with httpx.AsyncClient(follow_redirects=True) as client:
                resp = await client.get(url, timeout=30)
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "")
                if "json" in content_type:
                    try:
                        return json.dumps(resp.json(), indent=2), None
                    except ValueError as e:
                        return None, (
                            f"server sent content-type {content_type!r} but the body is not "
                            f"valid JSON ({e}); the endpoint may be returning an error page"
                        )
                if _is_binary_content_type(content_type):
                    return None, (
                        f"the response is binary (content-type {content_type!r}), so it has no "
                        f"text form this tool can return — binary formats such as bigWig/BAM/2bit "
                        f"cannot be read this way, so use an endpoint that serves text or JSON"
                    )
                text = resp.text
                if text and len(text.strip()) > 0:
                    return text, None
                return None, (
                    f"the server returned HTTP {resp.status_code} with an empty body "
                    f"(content-type {content_type!r})"
                )
        except httpx.HTTPStatusError as e:
            return None, f"the server returned {_http_status_hint(e.response.status_code)}"
        except httpx.TimeoutException:
            return None, "the request timed out after 30s; the endpoint may be slow or unreachable"
        except httpx.TooManyRedirects:
            return None, "the request exceeded the redirect limit"
        # Catches both an unsupported scheme (ftp://) and a URL with no scheme at all
        # ("notaurl"), which httpx also reports here rather than as InvalidURL.
        except httpx.UnsupportedProtocol:
            return None, (
                "the URL has a missing or unsupported scheme — it must start with http:// or "
                "https://, and this tool cannot fetch ftp:// or other protocols"
            )
        except httpx.InvalidURL as e:
            return None, f"the URL is malformed and could not be parsed ({e})"
        except httpx.RequestError as e:
            return None, f"the request failed before a response arrived ({type(e).__name__}: {e})"
        except Exception as e:  # noqa: BLE001 - last resort, still names the cause
            return None, f"unexpected {type(e).__name__}: {e}"

    @tool
    async def bash(self, params: BashInput) -> ToolOutput:
        """Run a bash command in a Linux sandbox with network access and python3.

        Use this for anything needing exact computation over sequence data —
        download a full region in one request and count bases, rather than
        reassembling it by hand from paginated web_fetch output. State persists
        between calls for the same task. A working sequence endpoint:

            curl -s "https://api.genome.ucsc.edu/getData/sequence\
?genome=hg38;chrom=chr1;start=112911846;end=112956196"

        which returns JSON with the region's sequence under the "dna" key. Note
        that this endpoint's coordinates are 0-based half-open, while genomic
        coordinates quoted in a question are 1-based inclusive: to fetch the
        region a question names, pass start-1 and end unchanged.
        """
        # Started on first use so lookup-only tasks never pay for a sandbox pod.
        if not self._sandbox_started:
            try:
                await self.sandbox.start()
                self._sandbox_started = True
            except Exception as e:
                return ToolOutput(
                    metadata={"error": "sandbox_start_failed", "detail": str(e)[:400]},
                    blocks=[TextBlock(text=f"Could not start the sandbox: {e}")],
                    reward=0.0,
                    finished=False,
                )

        result = await self.sandbox.run(params.command.strip())
        output, code = result
        if result.truncated:
            output = f"...(truncated, output exceeded limit)\n{output}"

        return ToolOutput(
            metadata={"output": output, "exit_code": code, "truncated": result.truncated},
            blocks=[TextBlock(text=f"{output}\n\n(exit {code})")],
            reward=0.0,
            finished=False,
        )

    @terminal
    @tool
    async def submit_answer(self, params: SubmitAnswerParams) -> ToolOutput:
        """Grade the assistant's final message against the expected answer.

        Terminal tool: hidden from the agent, which researches with web_search /
        web_fetch / bash and then writes its answer as an ordinary message. The harness
        routes that text here; _grade_answer parses it as JSON, falling back to
        extracting an embedded JSON object and then to LLM grading.
        """
        grading_result = await self._grade_answer(params.answer)
        is_correct = grading_result.get("is_correct", False)
        reward = 1.0 if is_correct else 0.0

        result_text = f"Answer {'correct' if is_correct else 'incorrect'}. Reward: {reward}"

        return ToolOutput(
            metadata={
                "task_id": self.config.id,
                "is_correct": is_correct,
                "grading_response": grading_result.get("grading_response", ""),
                "submitted_answer": params.answer,
                "correct_answer": self.config.answer,
                "question": self.config.question,
                "domain": self.config.domain,
                "grading_type": self.config.grading_type,
            },
            blocks=[TextBlock(text=result_text)],
            reward=reward,
            finished=True,
        )
