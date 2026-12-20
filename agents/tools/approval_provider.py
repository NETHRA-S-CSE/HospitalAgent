"""Local synthetic decision port. No network, authentication or automatic approval."""

from copy import deepcopy
from typing import Protocol

from agents.core.approval_models import ApprovalRequest, Decision


class DecisionProvider(Protocol):
    def retrieve(self, request: ApprovalRequest) -> Decision | dict | None: ...


class MockDecisionProvider:
    """Return only an explicitly supplied record, failure or missing response."""

    def __init__(self, response=None):
        self.response = response

    def retrieve(self, request):
        if isinstance(self.response, Exception):
            raise self.response
        return deepcopy(self.response)
