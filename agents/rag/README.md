# Local synthetic policy advisory

Use the existing Python 3.12 environment and the Member 1 requirements in this
directory. The caller supplies a dedicated writable Chroma directory **outside
the checkout**. Allow only trusted local operators to configure directories,
model snapshots, files and providers. Use a protected local filesystem.

```python
from agents.rag.service import PolicyService

with PolicyService(policy_index_path) as policies:
    policies.build()  # Explicit initialization or update
    result = policies.retrieve({"domain": "approval", "department": "ICU"})
    advisory = policies.explain(analysis)  # Validated OrchestratorResult
```

Ordinary workflows never call this API. A service owns its client. Close it
before deleting a temporary directory. Recovery, approvals and operational
records do not depend on this directory. Keep these provisional types internal.

## Corpus and indexing

The default allowlist contains nine synthetic Markdown basenames. Each has
one JSON header, the required disclaimer and one or more level-two sections.
The department can be a known synthetic code or null for all departments.
The explicit active flag controls eligibility. Multiple active versions or
multiple applicable documents for one domain require review. No legal or
clinical conflict interpretation is attempted. Keep files unchanged while
building. Use UTF-8. Source offsets are Unicode character offsets in decoded
original files, including line breaks. Do not allow concurrent changes to
trusted directory entries. Symlink checks cannot eliminate filesystem races.

Sections are split at 640 characters or less with up to 48 characters of
overlap. The adapter checks the actual tokenizer including special tokens
and shortens pieces to at most 200 tokens. The CPU adapter uses only the
cached safetensors snapshot of sentence-transformers/all-MiniLM-L6-v2 at
1110a243fdf4706b3f48f1d95db1a4f5529b4d41. No remote code or automatic
model download. Fixture is a deterministic test double with separate identity.

Chroma index version 1 uses explicit normalized 384-dimensional embeddings
and cosine distance (lower is closer). A unique collection is verified
before an atomic local pointer replacement. No old collections are deleted.
A failed build can leave an unreachable generation. Rebuild explicitly
after replacing files. Use one writer at a time. There is no distributed
transaction, automatic cleanup or authenticated policy administration.
Treat the active pointer and document configuration as local trust boundaries.
Hash checks detect inconsistent records, not a coordinated rewrite.

## Evidence and interpretation

Requests contain only domain, optional department and k from 1 to 5.
The default is 1. Search is restricted to explicitly applicable chunks.
For this small corpus the service checks all eligible hits before truncating,
verifies exact source and metadata, independently embeds source excerpts,
and checks cosine distances. An unavailable, irrelevant, invalid or ambiguous
result conveys no permission. Do not treat serialized explanations as trusted
inputs. Retrieve again from the configured corpus for a new decision.

Run `python -m agents.rag.evaluation` offline to evaluate unfiltered paraphrases.
The ten tuning probes maximize mean recall plus unrelated-query abstention
across k of 1, 2 or 3 and cosine distances from 0.20 to 1.00 in 0.05 steps.
Ties favor smaller k then lower distance. MiniLM selected k=1 and 0.55.
The test double uses a separately measured distance of 0.70. Fifteen held-out
probes include two multi-label cases. One result cannot cover both labels.
These provisional retrieval settings have no clinical meaning.

Deterministic explanations separate the historical analysis disposition from
quoted policy evidence and a bounded review cue. Opt-in reasoning requires an
explicit provider. GroqCue uses agents.llm.get_llm and accepts only structured
choices with the complete citation alias sequence. The caller must separately
authorize external processing. No live requests are part of the demos.
Only aliases and domain categories enter that provider. Policy text, event
details, paths and operational identifiers stay local. Treat all displayed
excerpts as untrusted plain text and escape them in any future UI. No keyword
filter can guarantee resistance to prompt injection or human deception.

Human review, fresh evidence, backend revalidation and authorized atomic
execution remain necessary. This advisory cannot approve, replan, trigger
tools, override optimizer constraints, decide triage or discharge, or update
workflow storage. Authenticated publication, policy version governance,
retention and linking policy evidence to workflow history need joint design.

## Preparing a local environment

Use an existing Python 3.12 HospitalAgent environment with the agent dependencies
already available. From the repository root on Windows, install the optional
packages only when authorized. These commands use uv and a stable environment.

```powershell
$py = '.\.venv-stable\Scripts\python.exe'
uv pip install --python $py --only-binary :all: -r agents/rag/requirements.txt
uv pip check --python $py
```

The verified environment used ChromaDB 1.5.9, Sentence Transformers 6.3.0,
torch 2.16.0, transformers 5.27.1, huggingface-hub 2.8.0, safetensors 0.8.0,
tokenizers 0.23.3 and numpy 2.5.5. The requirements pin the two direct
dependencies. This is not a complete lockfile or a clean-install certification.

For a machine missing the snapshot, an authorized operator with network access
can populate the default Hugging Face cache once. Run in an online provisioning
session before setting offline flags. Keep the cache outside the checkout.
Use the same account and cache for subsequent offline runs.

```powershell
@'
from hashlib import sha256
from pathlib import Path
from huggingface_hub import snapshot_download
from agents.rag.embeddings import MODEL, REVISION

path = Path(snapshot_download(
    MODEL, revision=REVISION,
    allow_patterns=["config.json", "config_sentence_transformers.json",
                    "model.safetensors", "modules.json", "sentence_bert_config.json",
                    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
                    "vocab.txt", "1_Pooling/config.json"],
))
assert path.name == REVISION
assert sha256((path / "model.safetensors").read_bytes()).hexdigest() == (
    "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
)
'@ | & $py -
```

This checksum identifies the tested artifact. Verify the repository and cache
through trusted channels. Do not substitute model code or pickle weights.
The preceding provisioning example is unnecessary on a machine with the
complete pinned snapshot. To verify in an offline session use

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:RUN_GROQ_LIVE_TESTS = '0'
& $py -m agents.demo_policy_rag --scenario real_model
& $py -m agents.rag.evaluation
```

The benchmark measures unfiltered paraphrase search. The runtime accepts
structured categories and applies metadata filters before selecting evidence.
A hit at rank one can miss another relevant policy. The deterministic service
presents the excerpts and citations. Groq never receives or interprets the
documents. Its optional role is choosing a bounded review cue using aliases
and domain names. Incomplete, failed and unsupported analyses withhold that
external step. Unknown department scopes produce a local evidence gap.
