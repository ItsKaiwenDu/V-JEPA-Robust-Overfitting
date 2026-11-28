"""UNEXECUTED source draft, outside the original runtime/upload graph.

No import, compilation for execution, call, test or observation is authorized by
authoring this file. The public entry refuses unconditionally. No operational
subject, path, namespace, bound, authority, clock or physical owner is bound.

The private descriptor-copy kernel is proposed source for static review ONLY.
It is not dispatched by the public entry, not an admission API, and not a way to
bypass any existing budget/execution gate. Direct private calls, altered globals,
patched stdlib functions and concurrent mutation are outside a supported public
domain. This is not an OS sandbox, privacy, ownership or resource-fit proof.

A future independently reviewed owner would have to establish and hold a regular
file descriptor before the kernel's first fstat. No such owner/acquisition domain
exists here. A supplied integer, metadata tuple, journal or bound is not evidence
of that ownership and cannot authorize collection. FIFO remains LSTAT-only under
the existing policy; this draft provides no FIFO-admission or path-opening route.
"""

import hashlib
import os
import stat

__all__ = ("FileObservationDraftRefusal", "observe_regular_file")


class FileObservationDraftRefusal(RuntimeError):
    """Draft refusal; no operational grant or successful observation receipt."""

    maximum_new_real_attempts = 0
    execution_binding = None
    target_approval = "HOLD_NOT_READY_NOT_REQUESTED"
    research_admitted = False
    training_admitted = False


def observe_regular_file(*_args, **_kwargs):
    """Refuse before inspecting arguments or dispatching any file operation.

    Argument binding, exception construction and traceback retention are fallible
    nonzero work; this is not a heap/time/erasure or arbitrary-Python-domain proof.
    No supplied source_reviewed/permission/clock/ownership label can enable this
    public entry. Later source review and fresh explicit scope are independent.
    """
    raise FileObservationDraftRefusal(
        "FO_NOT_ADMITTED: concrete subject, complete domain, physical owner, "
        "continuing clocks, resource fit and fresh collection authority are unbound."
    )


def _draft_uint(value, minimum, code):
    """Provisional private exact-integer check; values never confer permission."""
    if type(value) is not int or value < minimum:
        raise FileObservationDraftRefusal(code)


def _draft_metadata(result):
    """Copy proposed native stat fields; these are not owned clock observations."""
    return (
        result.st_dev,
        result.st_ino,
        result.st_mode,
        result.st_uid,
        result.st_gid,
        result.st_nlink,
        result.st_size,
        result.st_mtime_ns,
        result.st_ctime_ns,
    )


def _draft_owned_fd_copy(
    fd,
    *,
    expected_identity,
    expected_size,
    max_copied_bytes,
    max_total_requested_bytes,
    max_read_calls,
    chunk_bytes,
    journal,
):
    """Unadmitted proposed kernel for a future exclusively held regular FD.

    This PRIVATE function has real I/O if called; do not call it. No supported
    public path reaches it. Its provisional argument/result shapes are not an
    adopted operational encoding or a reviewed actual context/bound namespace.

    Proposed identity is (dev, ino, mode, uid, gid, nlink); expected_size is separate.
    These supplied values do not prove an actual owner, regular-file lifetime,
    completeness, immutable source, deployment, continuing clock or permission.
    Independent owner/lifetime qualification BEFORE the first fstat is missing.

    The exact builtin journal must be newly supplied for this proposed call;
    requiring an empty per-call list asserts nothing about original real history.
    The function never clears or rewrites it. Read-start records precede pread;
    returned bytes are retained before later concatenation/hash work. Any append
    can fail, including after an effect. A missing completion record does not
    erase that effect. The journal is not a durable sink or complete error proof.

    No exception handler masks, retries or converts an OS error/BaseException.
    Earlier journal entries and traceback references can retain partial bytes;
    lifetime/privacy/secure erasure and durable publication are not established.
    No descriptor is opened, duplicated, closed or acquired here. A future owner
    must retain and close its own handle under separately reviewed accounting.

    pread capability/platform/domain and the native stdlib/provider remain
    unqualified. Stat equality is only equality of sampled metadata, not an atomic
    snapshot or immutable-source proof. Copies, joins, journal metadata, hashing,
    import/setup, failures and owner work have nonzero unmeasured costs. Supplied
    limits are not original cap admission, OS quotas or peak-memory/time proof.
    """
    _draft_uint(fd, 0, "FO_DRAFT_FD_DOMAIN")
    _draft_uint(expected_size, 0, "FO_DRAFT_SIZE_DOMAIN")
    _draft_uint(max_copied_bytes, 0, "FO_DRAFT_COPY_BOUND_DOMAIN")
    _draft_uint(max_total_requested_bytes, 1, "FO_DRAFT_REQUEST_BOUND_DOMAIN")
    _draft_uint(max_read_calls, 1, "FO_DRAFT_CALL_BOUND_DOMAIN")
    _draft_uint(chunk_bytes, 1, "FO_DRAFT_CHUNK_DOMAIN")
    if type(expected_identity) is not tuple or len(expected_identity) != 6:
        raise FileObservationDraftRefusal("FO_DRAFT_IDENTITY_DOMAIN")
    for component in expected_identity:
        _draft_uint(component, 0, "FO_DRAFT_IDENTITY_COMPONENT")
    if not stat.S_ISREG(expected_identity[2]):
        raise FileObservationDraftRefusal("FO_DRAFT_DECLARED_KIND")
    if type(journal) is not list or journal:
        raise FileObservationDraftRefusal("FO_DRAFT_NEW_JOURNAL_REQUIRED")
    if expected_size > max_copied_bytes:
        raise FileObservationDraftRefusal("FO_DRAFT_COPY_BOUND")
    # The final one-byte extent probe is real work and part of the requested cap.
    if expected_size + 1 > max_total_requested_bytes:
        raise FileObservationDraftRefusal("FO_DRAFT_PROBE_BOUND")

    journal.append(("STAT_BEFORE_BEGIN",))
    before_result = os.fstat(fd)
    before = _draft_metadata(before_result)
    journal.append(("STAT_BEFORE_RETURN", before))
    if not stat.S_ISREG(before_result.st_mode):
        raise FileObservationDraftRefusal("FO_DRAFT_OBSERVED_KIND")
    if before[:6] != expected_identity or before_result.st_size != expected_size:
        raise FileObservationDraftRefusal("FO_DRAFT_IDENTITY_OR_SIZE_MISMATCH")

    requested_bytes = 0
    returned_bytes = 0
    read_calls = 0
    chunks = []

    def read_at(amount, offset):
        nonlocal requested_bytes, returned_bytes, read_calls
        if read_calls >= max_read_calls:
            raise FileObservationDraftRefusal("FO_DRAFT_READ_CALL_CAP")
        if amount > max_total_requested_bytes - requested_bytes:
            raise FileObservationDraftRefusal("FO_DRAFT_REQUESTED_BYTE_CAP")
        read_calls += 1
        requested_bytes += amount
        journal.append(("READ_BEGIN", read_calls, offset, amount, requested_bytes))
        block = os.pread(fd, amount, offset)
        journal.append(("READ_RETURN", read_calls, block))
        if type(block) is not bytes or len(block) > amount:
            raise FileObservationDraftRefusal("FO_DRAFT_READ_RESULT_DOMAIN")
        returned_bytes += len(block)
        return block

    offset = 0
    while offset < expected_size:
        block = read_at(min(chunk_bytes, expected_size - offset), offset)
        if not block:
            raise FileObservationDraftRefusal("FO_DRAFT_EARLY_EOF")
        # The journal already retains this immutable returned block if append fails.
        chunks.append(block)
        offset += len(block)
    extent_probe = read_at(1, expected_size)
    if extent_probe:
        raise FileObservationDraftRefusal("FO_DRAFT_EXTRA_EXTENT")

    journal.append(("STAT_AFTER_BEGIN",))
    after = _draft_metadata(os.fstat(fd))
    journal.append(("STAT_AFTER_RETURN", after))
    if after != before:
        raise FileObservationDraftRefusal("FO_DRAFT_METADATA_CHANGED")
    journal.append(("COPY_JOIN_BEGIN",))
    copied_bytes = b"".join(chunks)
    if len(copied_bytes) != expected_size:
        raise FileObservationDraftRefusal("FO_DRAFT_COPY_LENGTH")
    journal.append(("COPY_JOIN_RETURN", copied_bytes))
    journal.append(("COPY_HASH_BEGIN",))
    copied_sha256 = hashlib.sha256(copied_bytes).hexdigest()
    journal.append(("COPY_HASH_RETURN", copied_sha256))
    return {
        "kind": "UNADMITTED_COPIED_FILE_FACTS_DRAFT_v1",
        "copied_bytes": copied_bytes,
        "copied_bytes_sha256": copied_sha256,
        "sampled_metadata_before": before,
        "sampled_metadata_after": after,
        "read_calls": read_calls,
        "requested_bytes": requested_bytes,
        "returned_bytes": returned_bytes,
        "actual_subject_or_source_control_join": None,
        "deployed_binary_build_ABI_backend_provider_join": None,
        "physical_owner_continuing_clock_or_complete_history_join": None,
        "atomic_snapshot_or_immutable_original_source_proven": False,
        "all_original_required_fresh_hashes_and_state_digest_completed": False,
        "durable_publication_shutdown_or_quiescence_proven": False,
        "resource_or_financial_fit_proven": False,
        "real_execution_authorized": False,
        "maximum_new_real_attempts": 0,
        "execution_binding": None,
        "target_approval": "HOLD_NOT_READY_NOT_REQUESTED",
        "research_admitted": False,
        "training_admitted": False,
    }
