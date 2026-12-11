"""Optional Agent2Agent integration. Install with `pip install 'openai-agents[a2a]'`."""

from ._publication import A2APublisher
from .client import A2AClient, A2AError
from .executor import A2AApprovalHandler, A2AExecutor, managed, with_publisher

__all__ = [
    "A2AApprovalHandler",
    "A2AClient",
    "A2AError",
    "A2AExecutor",
    "A2APublisher",
    "managed",
    "with_publisher",
]
