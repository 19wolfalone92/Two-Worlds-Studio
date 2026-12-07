"""Fail-closed boundary for legacy inference entry points.

No local permit issuance, no configurable allow flag, no trust in an injected
client, receipt or environment variable. The live authoritative controller
is NOT available. Replacing this denial requires a reviewed integration with
server-side fenced admission at the actual provider boundary. This module
is not an OS sandbox and does not protect other, unrecovered entry points.
"""


def require_authoritative_execution(error_type=RuntimeError):
    raise error_type('BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED')
