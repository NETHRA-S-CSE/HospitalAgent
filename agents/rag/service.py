"""Optional policy advice for a validated historical analysis, never a workflow transition."""

from agents.core.orchestrator_models import OrchestratorResult
from agents.rag.corpus import FILES, ROOT, load
from agents.rag.embeddings import Fixture, MiniLM, embed
from agents.rag.models import Evidence, Explanation, Request, Result
from agents.tools.reasoning_policy import SYNTHETIC_DEPARTMENTS
from agents.rag.reasoning import interpret
from agents.rag.vector_store import Index, Unavailable, verified_hits

FIXTURE_DISTANCE = 0.70
MAX_DISTANCE = 0.55
QUERIES = {
    "bed": "Bed allocation and ward transfer eligibility and capacity",
    "staff": "Staff reassignment and shift schedule coverage",
    "emergency": "Emergency surge coordination across staff equipment and beds",
    "inventory": "Inventory stock shortage and replenishment",
    "equipment": "Equipment availability and transfer eligibility",
    "patient_flow": "Patient flow and discharge logistics for delayed transfers",
    "approval": "Human approval and backend revalidation before authorized execution",
    "replanning": "Resource conflict resolution and replanning for competing claims",
    "privacy": "Privacy restrictions for external language model prompts",
}


class PolicyService:
    """Use with a context manager. Reopen after changing any configured document."""

    def __init__(self, path, *, encoder=None, root=ROOT, files=FILES):
        self.encoder = encoder if encoder is not None else MiniLM()
        self.root, self.files = root, tuple(files)
        self.index = Index(path)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.index.close()

    def manifest(self):
        return load(self.encoder, self.root, self.files)

    def build(self):
        return self.index.build(self.manifest(), self.encoder)

    def retrieve(self, request):
        request = Request.model_validate(request)
        digest = "0" * 64

        def result(outcome, evidence=()):
            return Result(request=request, outcome=outcome, digest=digest, evidence=evidence)

        try:
            manifest = self.manifest()
            digest = manifest.digest
            active = [doc for doc in manifest.documents if doc.meta.active]
            conflicts = {doc.meta.policy_id for doc in active
                         if sum(d.meta.policy_id == doc.meta.policy_id for d in active) > 1}
            applicable = [d for d in active if d.meta.domain == request.domain
                          and d.meta.department in (None, request.department)]
            if len(applicable) > 1 or any(d.meta.policy_id in conflicts for d in applicable):
                return result("ambiguous_policy")
            if not applicable:
                return result("no_relevant_policy")
            allowed = {c.chunk_id: c for c in manifest.chunks if c.source == applicable[0].source}
            vector = embed(self.encoder, [QUERIES[request.domain]])[0]
            response = self.index.query(manifest, vector, list(allowed))
            hits = verified_hits(response, allowed, vector, self.encoder)
            cutoff = FIXTURE_DISTANCE if isinstance(self.encoder, Fixture) else MAX_DISTANCE
            evidence = [Evidence(chunk=allowed[key], citation=allowed[key].citation, distance=d)
                        for key, d in hits[:request.k] if d <= cutoff]
            return result("retrieved" if evidence else "no_relevant_policy", evidence)
        except (OSError, ImportError, Unavailable):
            return result("unavailable")
        except (ValueError, TypeError, KeyError):
            return result("invalid_evidence")

    def explain(self, analysis, *, provider=None):
        record = OrchestratorResult.model_validate(analysis)
        if record.event.department_code not in SYNTHETIC_DEPARTMENTS:
            return Explanation(workflow_id=record.workflow_id, analysis_disposition=record.disposition,
                               results=(), interpretation="evidence_gap", reasoning="withheld")
        domains = set()
        for agent in record.agent_results:
            domain = str(agent.agent_name).removesuffix("_agent")
            domains.add(domain)
            if domain == "emergency" and agent.assessment:
                domains.update(("bed", "staff", "equipment"))
        results = tuple(self.retrieve(Request(domain=d, department=record.event.department_code))
                        for d in sorted(domains))
        if len({r.digest for r in results}) > 1:
            results = tuple(Result(request=r.request, outcome="invalid_evidence", digest="0" * 64)
                            for r in results)
        cue, mode = interpret(record, results, provider)
        return Explanation(workflow_id=record.workflow_id, analysis_disposition=record.disposition,
                           results=results, interpretation=cue, reasoning=mode)
