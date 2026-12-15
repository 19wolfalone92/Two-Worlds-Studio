"""Fail-closed boundary for legacy inference entry points.

No local permit issuance, no configurable allow flag, no trust in an injected
client, receipt or environment variable. The live authoritative controller
is NOT available. Replacing this denial requires a reviewed integration with
server-side fenced admission at the actual provider boundary. This module
is not an OS sandbox and does not protect other, unrecovered entry points.
"""


def require_authoritative_execution(error_type=RuntimeError):
    raise error_type('BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED')


# Private, frozen request profile. This is not a permission or a runnable task.
import json as _json
import re as _re

_STUDIO_WAN_PROFILE_JSON = '{"cost_microusd":0,"fps":24,"frames":241,"mode":"I2V","model":"Wan2.2 TI2V 5B","model_files":[{"name":"TI2V","sha256":"456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e","size":9999658848},{"name":"UMT5","sha256":"c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68","size":6735906897},{"name":"Wan VAE","sha256":"e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156","size":1409400960}],"operation":"studio-wan-i2v-v1","project":"two-worlds-studio","reference_sha256":"92a8b53d6c6186942ebefc9fbb6607438d07fbebd07a64a91af2594753db275e","schema":"studio-wan-i2v-intent/v1","source_commit":"4773cc82044ba413cdc3915b900d12ade41be407","source_tree":"602e15d947caad37148044d310698219c2bde7ac"}'

def build_studio_wan_intent(request_id: str, account_alias: str) -> dict:
    """Construct an exact request for review; never authorize or dispatch.

    The reviewed source pin is the existing handoff, not a future patched build.
    Account aliases are routing proposals, not verified account identities.
    """
    if type(request_id) is not str or _re.fullmatch(r"[A-Za-z0-9_-]{8,64}", request_id) is None:
        raise ValueError("INVALID_STUDIO_REQUEST_ID")
    if type(account_alias) is not str or account_alias not in ("primary", "secondary"):
        raise ValueError("INVALID_STUDIO_ACCOUNT_ALIAS")
    return {**_json.loads(_STUDIO_WAN_PROFILE_JSON), "request_id": request_id, "account_alias": account_alias}
