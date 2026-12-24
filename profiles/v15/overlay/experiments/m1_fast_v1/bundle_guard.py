"""Check the same frozen bundle on each call, overlapping independent asset reads."""

from concurrent.futures import ThreadPoolExecutor


def validate_bundle(frozen, path):
    protocol = frozen.o.parent
    manifest = protocol.read(path)
    if manifest["schema"] != "cpr-offline-candidate-bundle-v1":
        raise ValueError("Unsupported candidate bundle")
    # Use the original per-file verifier. Never cache successful checks between stages.
    items = manifest["pinned_sources_and_assets"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(protocol.check_hashes, {k: v}) for k, v in items.items()]
        for task in tasks:
            task.result()
    if manifest["active_scalar_fields_including_fallback"] > 70000:
        raise ValueError("Candidate exceeds small-head budget")
    return manifest
