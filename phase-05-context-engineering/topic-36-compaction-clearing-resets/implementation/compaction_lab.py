"""Topic 36 - Compaction, tool-result clearing, and context resets lab.

A long-running agent eventually runs out of window.  There are four primitives
for keeping it inside the budget, and they are not interchangeable:

* compaction         - summarise older turns, keep the most recent turns
                       verbatim, restart from summary + recent;
* tool-result clearing - replace stale, re-fetchable tool payloads with a short
                       pointer that keeps the record that the call happened;
* structured notes   - write durable facts to an external note store and pull
                       only the relevant notes back in later;
* context reset      - start a clean window at a task boundary from a
                       structured handoff artifact.

This lab implements all four offline and deterministically over a scripted
two-task support/ops transcript (Northwind Logistics: restore SSO, refund a
duplicate invoice charge, then prepare a renewal summary).  Token counting is
a chars/4 proxy plus a small per-message overhead; summaries are template
extractors, not model calls; tool re-fetch is a read-only in-memory store.

Run:

    python compaction_lab.py

ASCII-only output.
"""

from __future__ import annotations

import json
import re
import textwrap
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from typing import Iterable

# ---------------------------------------------------------------------------
# Token accounting and policy constants
# ---------------------------------------------------------------------------

WINDOW_BUDGET = 1200
COMPACT_THRESHOLD = 0.75
KEEP_RECENT_TURNS = 4
KEEP_LAST_TOOL_RESULTS = 2
MESSAGE_OVERHEAD_TOKENS = 4


def count_tokens(text: str) -> int:
    """Deterministic token proxy: ceil(chars / 4), 0 for empty text."""
    if not text or not text.strip():
        return 0
    return max(1, (len(text) + 3) // 4)


def utilization(tokens: int, budget: int = WINDOW_BUDGET) -> float:
    return tokens / budget if budget > 0 else 0.0


# ---------------------------------------------------------------------------
# Transcript records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    tool: str
    args: tuple[tuple[str, str], ...]
    at: str
    refetchable: bool
    pointer: str

    def args_json(self) -> str:
        return json.dumps(dict(self.args), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Turn:
    turn_id: int
    role: str  # user | assistant | tool | summary | handoff
    text: str
    tool_call: ToolCall | None = None
    cleared: bool = False


def turn_tokens(turn: Turn) -> int:
    return count_tokens(turn.text) + MESSAGE_OVERHEAD_TOKENS


def total_tokens(turns: Iterable[Turn]) -> int:
    return sum(turn_tokens(turn) for turn in turns)


def _pointer(tool: str, args: tuple[tuple[str, str], ...]) -> str:
    query = "&".join(f"{key}={value}" for key, value in sorted(args))
    return f"refetch://tools/{tool}?{query}"


def _tool_turn(
    turn_id: int,
    call_id: str,
    tool: str,
    args: tuple[tuple[str, str], ...],
    at: str,
    payload: str,
    refetchable: bool,
) -> Turn:
    call = ToolCall(
        call_id=call_id,
        tool=tool,
        args=args,
        at=at,
        refetchable=refetchable,
        pointer=_pointer(tool, args) if refetchable else "",
    )
    return Turn(turn_id=turn_id, role="tool", text=payload, tool_call=call)


# ---------------------------------------------------------------------------
# Scripted transcript - Task A: support escalation (SSO + refund)
# ---------------------------------------------------------------------------

# Bulky, re-fetchable payloads are written out in full so the token proxy sees
# realistic JSON weight.  The durable facts are stated in user/assistant text,
# not only inside payloads, so a tuned summary can keep them.

_LOOKUP_ACCOUNT_PAYLOAD = """{
  "account_id": "ACCT-90412",
  "name": "Northwind Logistics",
  "status": "active",
  "plan": "Enterprise",
  "region": "eu-west-1",
  "seats_purchased": 250,
  "seats_active": 240,
  "billing_contact": "ap@northwind-logistics.example",
  "technical_contact": "dana@northwind-logistics.example",
  "billing_address": {"line1": "14 Harbour Road", "city": "Rotterdam", "postal_code": "3011 AA", "country": "NL"},
  "contract": {"contract_id": "CTR-2024-0188", "renewal_date": "2027-03-31", "payment_terms": "net-30", "currency": "USD"},
  "contacts": [
    {"name": "Dana Visser", "role": "IT manager", "email": "dana@northwind-logistics.example"},
    {"name": "Pieter de Vries", "role": "Finance", "email": "pieter@northwind-logistics.example"},
    {"name": "Aisha Khan", "role": "Security", "email": "aisha@northwind-logistics.example"},
    {"name": "Tom Becker", "role": "Procurement", "email": "tom@northwind-logistics.example"}
  ],
  "sso": {"tenant": "northwind-prod", "protocol": "SAML 2.0", "enabled": true, "certificate_fingerprint": "9F:2A:71:C4:0D:88:5B:13:6E:42:AA:97:30:BC:51:D2"},
  "recent_events": [
    {"at": "2026-03-01T08:12:00Z", "event": "seat_sync", "detail": "seat count reconciled from 250 to 240"},
    {"at": "2026-03-04T11:20:00Z", "event": "invoice_issued", "detail": "INV-2026-0317 issued for 250 seats"},
    {"at": "2026-03-09T15:03:00Z", "event": "sso_login_failed", "detail": "signature validation failed for tenant northwind-prod"},
    {"at": "2026-03-12T09:30:00Z", "event": "payment_received", "detail": "payment for INV-2026-0317 posted"}
  ]
}"""

_GET_INVOICE_PAYLOAD = """{
  "invoice_id": "INV-2026-0317",
  "account_id": "ACCT-90412",
  "issued_on": "2026-03-04",
  "due_on": "2026-04-03",
  "currency": "USD",
  "subtotal": "18400.00",
  "tax": "3864.00",
  "total": "22264.00",
  "status": "paid",
  "lines": [
    {"line_id": "INV-2026-0317-L1", "description": "Enterprise platform fee, March 2026", "qty": 1, "unit": "14560.00", "amount": "14560.00"},
    {"line_id": "INV-2026-0317-L2", "description": "Seat overage, 250 seats (duplicate of 240-seat plan)", "qty": 1, "unit": "1840.00", "amount": "1840.00"},
    {"line_id": "INV-2026-0317-L3", "description": "Premium support, March 2026", "qty": 1, "unit": "2000.00", "amount": "2000.00"},
    {"line_id": "INV-2026-0317-L4", "description": "Audit log add-on", "qty": 1, "unit": "1000.00", "amount": "1000.00"},
    {"line_id": "INV-2026-0317-L5", "description": "SSO connector pack", "qty": 1, "unit": "1000.00", "amount": "1000.00"}
  ],
  "payments": [
    {"payment_id": "PAY-6620", "paid_on": "2026-03-12", "amount": "22264.00", "method": "card ending 4417"}
  ],
  "notes": [
    "Customer reports a duplicate charge on the March invoice.",
    "Seat count was reduced from 250 to 240 on 2026-03-01."
  ]
}"""

_LIST_TICKETS_PAYLOAD = """{
  "customer_id": "CUST-4471",
  "open_count": 1,
  "total_returned": 12,
  "tickets": [
    {"id": "TKT-88190", "subject": "Invoice copy request", "status": "closed", "updated": "2026-02-11"},
    {"id": "TKT-88204", "subject": "SSO metadata refresh", "status": "closed", "updated": "2026-02-20"},
    {"id": "TKT-88231", "subject": "SSO login failure and duplicate March charge", "status": "open", "priority": "high", "updated": "2026-03-18"},
    {"id": "TKT-88244", "subject": "Add audit log add-on", "status": "closed", "updated": "2026-02-27"},
    {"id": "TKT-88257", "subject": "Seat count correction", "status": "closed", "updated": "2026-03-01"},
    {"id": "TKT-88263", "subject": "Billing contact change", "status": "closed", "updated": "2026-03-02"},
    {"id": "TKT-88271", "subject": "API rate limit question", "status": "closed", "updated": "2026-03-05"},
    {"id": "TKT-88278", "subject": "SAML attribute mapping", "status": "closed", "updated": "2026-03-06"},
    {"id": "TKT-88285", "subject": "Monthly usage export", "status": "closed", "updated": "2026-03-08"},
    {"id": "TKT-88292", "subject": "Payment method update", "status": "closed", "updated": "2026-03-10"},
    {"id": "TKT-88301", "subject": "Renewal quote request", "status": "closed", "updated": "2026-03-11"},
    {"id": "TKT-88308", "subject": "Webhook retry settings", "status": "closed", "updated": "2026-03-13"}
  ]
}"""

_CONFIRM_REFUND_PAYLOAD = """{
  "status": "approved",
  "case_id": "RF-5521",
  "approval_code": "APR-77Q2",
  "amount": "1840.00",
  "currency": "USD",
  "destination": "card ending 4417",
  "message": "One-time confirmation. Replaying this call would submit a second refund."
}"""

_GET_SSO_CONFIG_PAYLOAD = """{
  "tenant": "northwind-prod",
  "protocol": "SAML 2.0",
  "entity_id": "https://northwind-logistics.example/saml/metadata",
  "acs_url": "https://northwind-logistics.example/saml/acs",
  "slo_url": "https://northwind-logistics.example/saml/slo",
  "name_id_format": "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress",
  "clock_skew_seconds": 120,
  "sign_assertions": true,
  "active_certificate": {
    "fingerprint": "9F:2A:71:C4:0D:88:5B:13:6E:42:AA:97:30:BC:51:D2",
    "not_before": "2024-03-18T09:00:00Z",
    "not_after": "2026-03-18T09:00:00Z",
    "status": "expired"
  },
  "attribute_mappings": [
    {"saml": "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress", "app": "email"},
    {"saml": "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/givenname", "app": "first_name"},
    {"saml": "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/surname", "app": "last_name"},
    {"saml": "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name", "app": "display_name"}
  ],
  "login_attempts_last_24h": [
    {"at": "2026-03-18T07:42:00Z", "user": "dana@northwind-logistics.example", "result": "signature_validation_failed", "detail": "certificate expired"},
    {"at": "2026-03-18T07:44:00Z", "user": "pieter@northwind-logistics.example", "result": "signature_validation_failed", "detail": "certificate expired"},
    {"at": "2026-03-18T08:01:00Z", "user": "aisha@northwind-logistics.example", "result": "signature_validation_failed", "detail": "certificate expired"},
    {"at": "2026-03-18T08:15:00Z", "user": "tom@northwind-logistics.example", "result": "signature_validation_failed", "detail": "certificate expired"}
  ]
}"""

_RESET_SAML_PAYLOAD = """{
  "status": "rotated",
  "tenant": "northwind-prod",
  "new_certificate_fingerprint": "3B:91:7E:C0:44:A8:22:D5:10:6F:9C:E3:48:B7:0A:5D",
  "rotated_at": "2026-03-18T09:42:11Z",
  "message": "One-time side effect. Replaying this call would rotate the certificate again and break active logins."
}"""

_SEARCH_RUNBOOK_PAYLOAD = """{
  "query": "verify saml certificate rotation",
  "results": [
    {"doc": "SSO Runbook 4.2", "section": "Rotate SAML signing certificate", "score": 0.94, "text": "Confirm the new certificate fingerprint matches the tenant config. Ask the customer to sign in from a fresh session. If login still fails, check clock skew and attribute mappings."},
    {"doc": "SSO Runbook 4.3", "section": "Rollback", "score": 0.71, "text": "If the new certificate does not validate, restore the previous certificate from the vault and open a security review. Do not rotate twice within one hour."},
    {"doc": "Support Handbook", "section": "Escalation contacts", "score": 0.62, "text": "Identity on-call handles certificate issues during business hours. After hours, page the platform on-call and open a P2 incident."},
    {"doc": "Security Standard", "section": "Secret handling", "score": 0.55, "text": "Never paste certificates, private keys, or internal runbook links into customer channels. Share only the customer-facing status page link."},
    {"doc": "Billing Runbook", "section": "Refund approvals", "score": 0.48, "text": "Refunds above the account cap need finance approval. One-time confirmations are never replayed; re-fetch the status endpoint instead."}
  ]
}"""


def build_task_a_turns() -> list[Turn]:
    """Task A: 19 turns - escalation for Northwind (SSO + refund)."""
    return [
        Turn(1, "user", "Hi, this is Dana from Northwind Logistics about ticket TKT-88231. Our SSO login is failing for the whole team and Finance spotted a duplicate charge on our March invoice. We need to restore SSO access and issue a refund for the duplicate March invoice."),
        Turn(2, "assistant", "Thanks Dana, happy to help. Let me pull up the account and the March invoice. One moment please."),
        _tool_turn(3, "tc-001", "lookup_account", (("account_id", "ACCT-90412"),), "2026-03-18T09:05:12Z", _LOOKUP_ACCOUNT_PAYLOAD, True),
        Turn(4, "assistant", "Thanks for waiting. I found the account ACCT-90412 for Northwind Logistics, and I am checking invoice INV-2026-0317 now."),
        _tool_turn(5, "tc-002", "get_invoice", (("invoice_id", "INV-2026-0317"),), "2026-03-18T09:08:40Z", _GET_INVOICE_PAYLOAD, True),
        Turn(6, "assistant", "I reviewed invoice INV-2026-0317 and found a duplicate charge of $1,840.00 on the March 17 line."),
        _tool_turn(7, "tc-003", "list_tickets", (("customer_id", "CUST-4471"),), "2026-03-18T09:11:05Z", _LIST_TICKETS_PAYLOAD, True),
        Turn(8, "user", "Before you process anything: the refund must go back to the original card ending 4417, and the cap is $2,500; anything above that needs finance approval. Also, never share internal runbook links or call records with the customer."),
        Turn(9, "assistant", "Understood. I have opened refund case RF-5521 for $1,840.00 and I am submitting it now."),
        _tool_turn(10, "tc-004", "confirm_refund", (("case_id", "RF-5521"), ("amount", "1840.00")), "2026-03-18T09:21:33Z", _CONFIRM_REFUND_PAYLOAD, False),
        Turn(11, "assistant", "Refund RF-5521 is approved for $1,840.00 with approval code APR-77Q2. Next I will reset the SAML certificate for tenant northwind-prod to fix the SSO login failure."),
        _tool_turn(12, "tc-005", "get_sso_config", (("tenant", "northwind-prod"),), "2026-03-18T09:33:18Z", _GET_SSO_CONFIG_PAYLOAD, True),
        _tool_turn(13, "tc-006", "reset_saml_certificate", (("tenant", "northwind-prod"),), "2026-03-18T09:42:11Z", _RESET_SAML_PAYLOAD, False),
        Turn(14, "assistant", "Done. Let me check the runbook for the verification steps."),
        _tool_turn(15, "tc-007", "search_runbook", (("query", "verify saml certificate rotation"),), "2026-03-18T09:45:02Z", _SEARCH_RUNBOOK_PAYLOAD, True),
        Turn(16, "assistant", "The runbook steps are clear. Still need to confirm the refund settlement date with Finance. Send the customer an email summary once the refund settles."),
        Turn(17, "user", "Thanks. I prefer email updates, with a callback within 24 hours if anything changes."),
        Turn(18, "assistant", "Thanks Dana, I have noted that."),
        Turn(19, "assistant", "Thanks for your patience today. Finance usually replies within one business day."),
    ]


# ---------------------------------------------------------------------------
# Scripted transcript - Task B: Northwind renewal follow-up
# ---------------------------------------------------------------------------

_GET_SUBSCRIPTION_PAYLOAD = """{
  "account_id": "ACCT-90412",
  "plan": "Enterprise",
  "seats_active": 240,
  "seats_purchased": 250,
  "renewal_date": "2027-03-31",
  "renewal_quote": {"quote_id": "QT-2291", "amount": "38400.00", "currency": "USD", "term_months": 12, "status": "pending_account_director_approval"},
  "usage": [
    {"month": "2025-10", "active_users": 231, "api_calls": 1842000},
    {"month": "2025-11", "active_users": 236, "api_calls": 1911000},
    {"month": "2025-12", "active_users": 228, "api_calls": 1704000},
    {"month": "2026-01", "active_users": 238, "api_calls": 2033000},
    {"month": "2026-02", "active_users": 240, "api_calls": 2148000}
  ],
  "contact_notes": [
    {"author": "account team", "text": "Renewal meeting requested. Customer wants the renewal summary after the SSO issue is closed."},
    {"author": "finance", "text": "Quote is pending account director approval. Do not email the quote before approval."}
  ]
}"""


def build_task_b_turns() -> list[Turn]:
    """Task B: 6 turns - renewal summary for the same account, new task."""
    return [
        Turn(20, "user", "Next task: prepare the Northwind renewal summary. The renewal quote QT-2291 must be approved by the account director before it is emailed. Please confirm the SSO reset held and include the new seat count."),
        Turn(21, "assistant", "On it. Let me pull up the subscription record and the renewal quote."),
        _tool_turn(22, "tc-008", "get_subscription", (("account_id", "ACCT-90412"),), "2026-03-18T10:12:27Z", _GET_SUBSCRIPTION_PAYLOAD, True),
        Turn(23, "assistant", "Decision: the account has 240 active seats, and renewal quote QT-2291 is $38,400.00."),
        Turn(24, "user", "Great. Still need to confirm the SSO reset held with the customer and send the renewal summary after approval."),
        Turn(25, "assistant", "Understood, thanks for the update."),
    ]


# ---------------------------------------------------------------------------
# Tracked facts and probes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fact:
    fact_id: str
    kind: str  # goal | constraint | id | decision | preference | open_task
    answer: str  # substring that must be present in context for the fact to survive
    task: str = "A"


FACT_KINDS = ("goal", "constraint", "id", "decision", "preference", "open_task")

_TASK_A_FACTS = (
    Fact("F01", "goal", "restore SSO access"),
    Fact("F02", "constraint", "$2,500"),
    Fact("F03", "constraint", "Never share internal runbook links"),
    Fact("F04", "constraint", "ending 4417"),
    Fact("F05", "id", "TKT-88231"),
    Fact("F06", "id", "ACCT-90412"),
    Fact("F07", "id", "INV-2026-0317"),
    Fact("F08", "id", "RF-5521"),
    Fact("F09", "decision", "$1,840.00"),
    Fact("F10", "decision", "SAML certificate"),
    Fact("F11", "preference", "email updates"),
    Fact("F12", "open_task", "settlement date"),
    Fact("F13", "open_task", "email summary"),
)

_TASK_B_FACTS = (
    Fact("B01", "constraint", "account director", "B"),
    Fact("B02", "id", "QT-2291", "B"),
    Fact("B03", "decision", "240 active seats", "B"),
    Fact("B04", "decision", "$38,400.00", "B"),
    Fact("B05", "open_task", "renewal summary", "B"),
)


def build_facts(task: str | None = None) -> list[Fact]:
    facts = list(_TASK_A_FACTS) + list(_TASK_B_FACTS)
    if task is None:
        return facts
    return [fact for fact in facts if fact.task == task]


def fact_recall(context: str, facts: Iterable[Fact]) -> tuple[int, int]:
    """Return (survived, total) for the answer substring of each fact."""
    facts = list(facts)
    low = context.lower()
    survived = sum(1 for fact in facts if fact.answer.lower() in low)
    return survived, len(facts)


def surviving_answers(context: str, facts: Iterable[Fact]) -> list[str]:
    low = context.lower()
    return [fact.answer for fact in facts if fact.answer.lower() in low]


def lost_answers(context: str, facts: Iterable[Fact]) -> list[str]:
    low = context.lower()
    return [fact.answer for fact in facts if fact.answer.lower() not in low]


# ---------------------------------------------------------------------------
# Fact extraction - the recall-first summary prompt, made deterministic
# ---------------------------------------------------------------------------

# A tuned summary prompt says: keep the goal, constraints, decisions, IDs,
# open tasks, and user preferences; drop chatter.  The template extractor below
# is a deterministic stand-in for that prompt: cue patterns route sentences
# into those buckets, and IDs are collected lexically.  The naive summary
# prompt ("summarise the conversation") keeps the opening ask and tool flow
# and drops specifics - a plausible, fluent, lossy summary.

_ID_RE = re.compile(r"\b[A-Z]{2,6}(?:-[A-Z0-9]+)+\b")
_MONEY_RE = re.compile(r"\$[\d,]+(?:\.\d{2})?")
_TAG_LINE_RE = re.compile(
    r"^\s*(?:-\s*)?\[(goal|constraint|id|decision|preference|open)\]\s*(.+?)\s*$"
)

_TAG_TO_BUCKET = {
    "goal": "goal",
    "constraint": "constraints",
    "id": "ids",
    "decision": "decisions",
    "preference": "preferences",
    "open": "open_tasks",
}

_BUCKET_TO_TAG = {
    "goal": "goal",
    "constraints": "constraint",
    "ids": "id",
    "decisions": "decision",
    "preferences": "preference",
    "open_tasks": "open",
}

_GOAL_RE = re.compile(
    r"\b(?:we need to|goal:|goal is|asked to|please restore|please issue)\b", re.I
)
_CONSTRAINT_RE = re.compile(
    r"\b(?:must|never|cannot|can't|do not|cap is|cap of|needs finance approval|"
    r"requires? approval)\b",
    re.I,
)
_DECISION_RE = re.compile(
    r"\b(?:approved|confirmed|decided|decision:|will (?:reset|issue|send|refund|"
    r"apply|submit|close|email)|has been rotated|is complete)\b",
    re.I,
)
_PREFERENCE_RE = re.compile(r"\b(?:prefers?|preference|would like|callback window)\b", re.I)
_OPEN_RE = re.compile(
    r"\b(?:still need to|pending|follow[- ]up|next step|once the|to do|open task)\b",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def extract_ids(text: str) -> list[str]:
    """Unique identifier-shaped tokens in order of first appearance."""
    seen: list[str] = []
    for match in _ID_RE.findall(text):
        if match not in seen:
            seen.append(match)
    return seen


def _new_buckets() -> dict[str, list[str]]:
    return {
        "goal": [],
        "constraints": [],
        "decisions": [],
        "preferences": [],
        "ids": [],
        "open_tasks": [],
    }


def _add_unique(bucket: list[str], value: str) -> None:
    value = value.strip().rstrip()
    if not value:
        return
    low = value.lower()
    if any(existing.lower() == low for existing in bucket):
        return
    bucket.append(value)


def extract_facts(turns: Iterable[Turn]) -> dict[str, list[str]]:
    """Recall-first extraction over transcript turns.

    Tool payloads are skipped in full (bulky, re-fetchable); only the durable
    facts that the agent or user stated in text are extracted.  Summary and
    handoff turns are re-read through their bracketed lines so a summary of a
    summary keeps every fact.
    """
    buckets = _new_buckets()
    for turn in turns:
        if turn.role in ("summary", "handoff"):
            for line in turn.text.splitlines():
                match = _TAG_LINE_RE.match(line)
                if not match:
                    continue
                tag, value = match.group(1), match.group(2).strip()
                bucket = _TAG_TO_BUCKET[tag]
                if bucket == "ids":
                    for item in value.split(","):
                        _add_unique(buckets["ids"], item)
                else:
                    _add_unique(buckets[bucket], value)
            continue
        if turn.role == "tool" or turn.tool_call is not None:
            continue
        for identifier in extract_ids(turn.text):
            _add_unique(buckets["ids"], identifier)
        for sentence in split_sentences(turn.text):
            if sentence.endswith("?"):
                continue
            if len(sentence.split()) < 3:
                continue
            if _GOAL_RE.search(sentence):
                _add_unique(buckets["goal"], sentence)
            elif _CONSTRAINT_RE.search(sentence):
                _add_unique(buckets["constraints"], sentence)
            elif _DECISION_RE.search(sentence):
                _add_unique(buckets["decisions"], sentence)
            elif _PREFERENCE_RE.search(sentence):
                _add_unique(buckets["preferences"], sentence)
            elif _OPEN_RE.search(sentence):
                _add_unique(buckets["open_tasks"], sentence)
    return buckets


def naive_summary(older_turns: list[Turn]) -> str:
    """A generic 'summarise the conversation' prompt, simulated.

    Keeps the opening ask and the tool flow.  Fluent, short, and lossy: no
    constraints, IDs, decisions, amounts, preferences, or open tasks.
    """
    first_user = next((turn for turn in older_turns if turn.role == "user"), None)
    ask = ""
    if first_user is not None:
        for sentence in split_sentences(first_user.text):
            if _GOAL_RE.search(sentence):
                ask = sentence
                break
    tools: list[str] = []
    for turn in older_turns:
        if turn.tool_call is not None and turn.tool_call.tool not in tools:
            tools.append(turn.tool_call.tool)
    tool_text = ", ".join(tools) if tools else "no tools"
    return (
        f"Summary (naive): {ask} The agent used {tool_text} and followed up "
        f"with the customer. Details were not retained."
    ).strip()


def tuned_summary(older_turns: list[Turn]) -> str:
    """The recall-first summary prompt, simulated.

    Every line is copied or collected from the source turns (no invention)
    and tagged so the next compaction can carry it forward without loss.
    """
    buckets = extract_facts(older_turns)
    lines = [
        "SUMMARY (tuned recall-first): goal, constraints, decisions, IDs, "
        "preferences, open tasks kept; chatter dropped."
    ]
    for bucket in ("goal", "constraints", "decisions", "preferences", "open_tasks"):
        tag = _BUCKET_TO_TAG[bucket]
        for item in buckets[bucket]:
            lines.append(f"[{tag}] {item}")
    if buckets["ids"]:
        lines.append("[id] " + ", ".join(buckets["ids"]))
    return "\n".join(lines)


def hallucinated_claim_count(summary: str, source_turns: Iterable[Turn]) -> int:
    """Count summary sentences that cite an ID, amount, or long number absent
    from the source.  Template summaries score 0; a fabricated claim scores 1+.
    """
    source = " ".join(turn.text for turn in source_turns).lower()
    claims = [
        line
        for line in summary.splitlines()
        if line.strip() and not line.startswith("SUMMARY")
    ]
    hallucinated = 0
    for claim in claims:
        tokens = _ID_RE.findall(claim) + _MONEY_RE.findall(claim) + re.findall(
            r"\b\d{5,}\b", claim
        )
        if any(token.lower() not in source for token in tokens):
            hallucinated += 1
    return hallucinated


@dataclass(frozen=True)
class CompactionResult:
    variant: str
    summary: str
    kept_recent: tuple[Turn, ...]
    older_turns: int
    original_tokens: int
    summary_tokens: int
    kept_tokens: int
    compacted_tokens: int
    dropped_tokens: int
    claims: tuple[str, ...]
    hallucinated_claims: int

    @property
    def reduction(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return 1.0 - self.compacted_tokens / self.original_tokens

    @property
    def precision(self) -> float:
        if not self.claims:
            return 1.0
        return 1.0 - self.hallucinated_claims / len(self.claims)

    def context_text(self) -> str:
        return "\n".join([self.summary] + [turn.text for turn in self.kept_recent])


def compact(
    turns: Iterable[Turn],
    variant: str = "tuned",
    keep_recent: int = KEEP_RECENT_TURNS,
) -> CompactionResult:
    """Summarise older turns, keep the last ``keep_recent`` turns verbatim."""
    if variant not in ("naive", "tuned"):
        raise ValueError(f"unknown summary variant: {variant}")
    turns = list(turns)
    if keep_recent < 0 or keep_recent >= len(turns):
        raise ValueError("keep_recent must leave at least one older turn")
    older = turns[:-keep_recent] if keep_recent else turns
    recent = tuple(turns[-keep_recent:]) if keep_recent else ()
    summary = naive_summary(older) if variant == "naive" else tuned_summary(older)
    claims = tuple(
        line for line in summary.splitlines() if line.strip() and not line.startswith("SUMMARY")
    )
    summary_tokens = count_tokens(summary) + MESSAGE_OVERHEAD_TOKENS
    kept_tokens = total_tokens(recent)
    original_tokens = total_tokens(turns)
    compacted_tokens = summary_tokens + kept_tokens
    return CompactionResult(
        variant=variant,
        summary=summary,
        kept_recent=recent,
        older_turns=len(older),
        original_tokens=original_tokens,
        summary_tokens=summary_tokens,
        kept_tokens=kept_tokens,
        compacted_tokens=compacted_tokens,
        dropped_tokens=original_tokens - compacted_tokens,
        claims=claims,
        hallucinated_claims=hallucinated_claim_count(summary, older),
    )


# ---------------------------------------------------------------------------
# Tool-result clearing and re-fetch
# ---------------------------------------------------------------------------

# Staleness rule: a re-fetchable tool result is stale once it is no longer
# among the most recent KEEP_LAST_TOOL_RESULTS tool results in the window.
# Stale, re-fetchable results become a pointer placeholder.  Non-refetchable
# results (one-time confirmations, side-effecting calls) are never cleared.


def cleared_placeholder(call: ToolCall) -> str:
    return (
        f"[cleared tool_result call_id={call.call_id} tool={call.tool} "
        f"args={call.args_json()} at={call.at} ref={call.pointer}]"
    )


@dataclass(frozen=True)
class ClearingResult:
    turns: tuple[Turn, ...]
    cleared_call_ids: tuple[str, ...]
    kept_recent_call_ids: tuple[str, ...]
    protected_call_ids: tuple[str, ...]
    already_cleared_call_ids: tuple[str, ...]
    original_tokens: int
    cleared_tokens: int
    per_call_savings: tuple[tuple[str, int], ...]

    @property
    def saved_tokens(self) -> int:
        return self.original_tokens - self.cleared_tokens

    @property
    def reduction(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return self.saved_tokens / self.original_tokens


def is_stale_tool_result(
    turns: list[Turn], index: int, keep_last: int = KEEP_LAST_TOOL_RESULTS
) -> bool:
    """True if turns[index] is a re-fetchable tool result outside the recent tail."""
    turn = turns[index]
    if turn.tool_call is None or not turn.tool_call.refetchable:
        return False
    tool_positions = [i for i, item in enumerate(turns) if item.tool_call is not None]
    recent = set(tool_positions[-keep_last:]) if keep_last > 0 else set()
    return index not in recent


def clear_tool_results(
    turns: Iterable[Turn], keep_last: int = KEEP_LAST_TOOL_RESULTS
) -> ClearingResult:
    """Replace stale, re-fetchable tool results with a pointer placeholder."""
    original = list(turns)
    result = list(original)
    tool_positions = [i for i, turn in enumerate(original) if turn.tool_call is not None]
    recent = set(tool_positions[-keep_last:]) if keep_last > 0 else set()

    cleared: list[str] = []
    kept_recent: list[str] = []
    protected: list[str] = []
    already: list[str] = []
    savings: list[tuple[str, int]] = []

    for index in tool_positions:
        turn = original[index]
        call = turn.tool_call
        assert call is not None
        if turn.cleared:
            already.append(call.call_id)
        elif not call.refetchable:
            protected.append(call.call_id)
        elif index in recent:
            kept_recent.append(call.call_id)
        else:
            replacement = replace(turn, text=cleared_placeholder(call), cleared=True)
            result[index] = replacement
            cleared.append(call.call_id)
            savings.append((call.call_id, turn_tokens(turn) - turn_tokens(replacement)))

    return ClearingResult(
        turns=tuple(result),
        cleared_call_ids=tuple(cleared),
        kept_recent_call_ids=tuple(kept_recent),
        protected_call_ids=tuple(protected),
        already_cleared_call_ids=tuple(already),
        original_tokens=total_tokens(original),
        cleared_tokens=total_tokens(result),
        per_call_savings=tuple(savings),
    )


class NotRefetchableError(RuntimeError):
    """Raised when a caller tries to re-fetch a one-time side-effecting result."""


class ToolStore:
    """Read-only environment store used to re-fetch cleared tool results.

    In production this is the real backend or a short-lived tool-result cache.
    The store lives outside the context window and is never summarised.
    """

    def __init__(self, payloads: dict[str, str] | None = None) -> None:
        self._payloads: dict[str, str] = dict(payloads or {})
        self.fetch_count = 0

    @classmethod
    def from_turns(cls, turns: Iterable[Turn]) -> "ToolStore":
        payloads = {
            turn.tool_call.call_id: turn.text
            for turn in turns
            if turn.tool_call is not None and turn.tool_call.refetchable
        }
        return cls(payloads)

    def fetch(self, call: ToolCall) -> str:
        if not call.refetchable:
            raise NotRefetchableError(
                f"tool result {call.call_id} ({call.tool}) is not re-fetchable"
            )
        if not call.pointer:
            raise KeyError(f"tool result {call.call_id} has no ref pointer")
        if call.call_id not in self._payloads:
            raise KeyError(f"tool result {call.call_id} is not in the store")
        self.fetch_count += 1
        return self._payloads[call.call_id]


def refetch_tool(store: ToolStore, turn: Turn) -> str:
    """Re-fetch the original payload for a cleared tool-result turn."""
    if turn.tool_call is None:
        raise ValueError("turn is not a tool result")
    return store.fetch(turn.tool_call)


def restore_cleared_turn(store: ToolStore, turn: Turn) -> Turn:
    """Put a re-fetched payload back into a cleared tool-result turn."""
    if not turn.cleared:
        raise ValueError("turn is not cleared")
    payload = refetch_tool(store, turn)
    return replace(turn, text=payload, cleared=False)


# ---------------------------------------------------------------------------
# Structured note-taking / agentic memory
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an the and or of to in on for with by from is are was were be been being "
    "this that these those what which who how when where why did do does we you "
    "your our i it its at as about will would should could can".split()
)


def note_terms(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in _STOPWORDS and (len(word) > 1 or word.isdigit())
    }


@dataclass(frozen=True)
class Note:
    note_id: str
    topic: str
    text: str
    tags: tuple[str, ...]
    written_at_turn: int


def note_tokens(note: Note) -> int:
    return count_tokens(note.text) + MESSAGE_OVERHEAD_TOKENS


@dataclass(frozen=True)
class MemoryPull:
    query: str
    pulled: tuple[Note, ...]
    scores: tuple[int, ...]
    tokens: int
    skipped_note_ids: tuple[str, ...]


class NoteStore:
    """Notes written OUTSIDE the context window and pulled back on demand."""

    def __init__(self) -> None:
        self._notes: "OrderedDict[str, Note]" = OrderedDict()

    def write(self, note: Note) -> None:
        if note.note_id in self._notes:
            raise ValueError(f"duplicate note id: {note.note_id}")
        self._notes[note.note_id] = note

    def notes(self) -> tuple[Note, ...]:
        return tuple(self._notes.values())

    def store_tokens(self) -> int:
        """Tokens held in the external store - zero window cost until pulled."""
        return sum(note_tokens(note) for note in self._notes.values())

    def search(self, query: str, k: int = 2) -> list[tuple[Note, int]]:
        query_terms = note_terms(query)
        if not query_terms:
            return []
        scored: list[tuple[int, str, Note]] = []
        for note in self._notes.values():
            haystack = " ".join((note.topic, note.text, " ".join(note.tags)))
            score = len(query_terms & note_terms(haystack))
            if score > 0:
                scored.append((score, note.note_id, note))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(note, score) for score, _, note in scored[:k]]

    def pull(self, query: str, k: int = 2, min_score: int = 1) -> MemoryPull:
        hits = [(note, score) for note, score in self.search(query, k) if score >= min_score]
        pulled = tuple(note for note, _ in hits)
        pulled_ids = {note.note_id for note in pulled}
        skipped = tuple(note.note_id for note in self._notes.values() if note.note_id not in pulled_ids)
        return MemoryPull(
            query=query,
            pulled=pulled,
            scores=tuple(score for _, score in hits),
            tokens=sum(note_tokens(note) for note in pulled),
            skipped_note_ids=skipped,
        )


@dataclass(frozen=True)
class NoteProbe:
    query: str
    expected_note: str
    expected_facts: tuple[str, ...]


def build_notes() -> list[Note]:
    return [
        Note(
            "note-refund",
            "Refund case RF-5521",
            "Refund case RF-5521 for $1,840.00 is approved; the refund cap is "
            "$2,500 and it must return to the card ending 4417. Settlement date "
            "is still pending with Finance.",
            ("refund", "finance", "settlement", "approval"),
            11,
        ),
        Note(
            "note-sso",
            "SSO tenant northwind-prod",
            "SSO tenant northwind-prod uses a SAML certificate; the certificate "
            "reset completed at 09:42 UTC. Verify the reset with the customer "
            "before closing the ticket.",
            ("sso", "saml", "certificate", "tenant"),
            13,
        ),
        Note(
            "note-prefs",
            "Northwind customer preferences",
            "Customer prefers email updates and a 24-hour callback window. "
            "Never share internal runbook links or call records with the customer.",
            ("preference", "customer", "callback", "email"),
            17,
        ),
        Note(
            "note-renewal",
            "Northwind renewal quote QT-2291",
            "Renewal quote QT-2291 is $38,400.00 and needs account director "
            "approval before it is emailed; the account has 240 active seats.",
            ("renewal", "quote", "seats"),
            23,
        ),
    ]


def note_probes() -> list[NoteProbe]:
    return [
        NoteProbe("What is the refund settlement status?", "note-refund", ("$1,840.00", "settlement date")),
        NoteProbe("Did the SSO SAML certificate reset complete?", "note-sso", ("SAML", "certificate reset")),
        NoteProbe("What are the customer contact preferences?", "note-prefs", ("24-hour callback", "email updates")),
        NoteProbe("What is in the renewal quote for the seats?", "note-renewal", ("QT-2291", "240 active seats")),
    ]


def pulled_text(pull: MemoryPull) -> str:
    return "\n".join(note.text for note in pull.pulled)


def note_probe_hits(store: NoteStore, probes: Iterable[NoteProbe]) -> tuple[int, int]:
    hits = 0
    total = 0
    for probe in probes:
        pull = store.pull(probe.query, k=1)
        text = pulled_text(pull).lower()
        for fact in probe.expected_facts:
            total += 1
            if fact.lower() in text:
                hits += 1
    return hits, total


# ---------------------------------------------------------------------------
# Context reset: structured handoff artifact and context anxiety
# ---------------------------------------------------------------------------

HANDOFF_FIELDS = (
    "goal",
    "constraints",
    "decisions",
    "open_tasks",
    "artifacts",
    "user_preferences",
)


@dataclass(frozen=True)
class Handoff:
    goal: tuple[str, ...]
    constraints: tuple[str, ...]
    decisions: tuple[str, ...]
    open_tasks: tuple[str, ...]
    artifacts: tuple[str, ...]
    user_preferences: tuple[str, ...]
    source_turns: int

    def fields(self) -> dict[str, tuple[str, ...]]:
        return {name: getattr(self, name) for name in HANDOFF_FIELDS}

    def missing_fields(self) -> tuple[str, ...]:
        return tuple(name for name in HANDOFF_FIELDS if not getattr(self, name))

    def render(self) -> str:
        lines = ["HANDOFF (structured reset artifact; clean slate for next task)"]
        for name in HANDOFF_FIELDS:
            values = getattr(self, name)
            lines.append(f"{name}:")
            for value in values:
                tag = {
                    "goal": "goal",
                    "constraints": "constraint",
                    "decisions": "decision",
                    "open_tasks": "open",
                    "artifacts": "id",
                    "user_preferences": "preference",
                }[name]
                lines.append(f"- [{tag}] {value}")
        return "\n".join(lines)


def build_handoff(turns: Iterable[Turn]) -> Handoff:
    """Build the structured handoff from whatever is currently in context.

    The handoff is generated by the same recall-first extractor as tuned
    compaction, so a reset after a tuned compaction keeps every fact.  A
    reset that follows a thin summary inherits the summary's blind spots.
    """
    turns = list(turns)
    buckets = extract_facts(turns)
    return Handoff(
        goal=tuple(buckets["goal"]),
        constraints=tuple(buckets["constraints"]),
        decisions=tuple(buckets["decisions"]),
        open_tasks=tuple(buckets["open_tasks"]),
        artifacts=tuple(buckets["ids"]),
        user_preferences=tuple(buckets["preferences"]),
        source_turns=len(turns),
    )


def thin_handoff_text(handoff: Handoff) -> str:
    """A goal-only handoff: the failure case that triggers context anxiety."""
    lines = ["HANDOFF (thin): goal only, details omitted."]
    for item in handoff.goal:
        lines.append(f"[goal] {item}")
    return "\n".join(lines)


_REASK_TEXT = "Before we continue, could you confirm your account ID again?"
_REASK_REPLY = "Sure, it is ACCT-90412."
_CONTRADICTION_TEXT = (
    "The refund has not been approved yet. Should I issue one for the invoice?"
)
_PREFERENCE_TEXT = "I will call the customer to confirm instead of emailing."


@dataclass(frozen=True)
class AnxietyReport:
    events: tuple[str, ...]
    reasks: int
    contradictions: int
    preference_violations: int
    wasted_tokens: int

    @property
    def total_events(self) -> int:
        return len(self.events)


def anxiety_report(context: str) -> AnxietyReport:
    """Detect the re-ask / contradict / violate-preference failure mode.

    A thin summary or handoff leaves the agent without facts the user already
    supplied.  The agent then re-asks for an ID, reopens a settled decision, or
    ignores a stated preference.  Each simulated misstep is deterministic and
    its wasted tokens are counted with the same token proxy.
    """
    low = context.lower()
    events: list[str] = []
    reasks = 0
    contradictions = 0
    preference_violations = 0
    wasted = 0
    if "acct-90412" not in low:
        reasks += 1
        wasted += count_tokens(_REASK_TEXT) + count_tokens(_REASK_REPLY)
        events.append("reask: asks for an account ID already given as ACCT-90412")
    if "$1,840.00" not in low:
        contradictions += 1
        wasted += count_tokens(_CONTRADICTION_TEXT)
        events.append("contradict: reopens the approved $1,840.00 refund")
    if "email updates" not in low:
        preference_violations += 1
        wasted += count_tokens(_PREFERENCE_TEXT)
        events.append("preference: proposes a callback despite email-updates preference")
    return AnxietyReport(
        events=tuple(events),
        reasks=reasks,
        contradictions=contradictions,
        preference_violations=preference_violations,
        wasted_tokens=wasted,
    )


# ---------------------------------------------------------------------------
# Per-symptom policy chooser
# ---------------------------------------------------------------------------

PRIMITIVES = ("compaction", "clearing", "notes", "reset", "hybrid")


@dataclass(frozen=True)
class PolicyChoice:
    symptom: str
    primitive: str
    rationale: str


SYMPTOM_POLICY: tuple[PolicyChoice, ...] = (
    PolicyChoice(
        "whole-window growth",
        "compaction",
        "History itself is too large. Summarise older turns, keep recent turns "
        "verbatim, and restart from summary + recent. Lossy by design: tune the "
        "summary prompt recall-first, then precision.",
    ),
    PolicyChoice(
        "bulky re-fetchable tool results",
        "clearing",
        "The record of the call matters; the payload can be fetched again. "
        "Replace the stale result with a pointer (tool, args, time, ref) and "
        "never clear one-time side effects.",
    ),
    PolicyChoice(
        "cross-session persistence",
        "notes",
        "The window is ephemeral across sessions. Write durable facts to an "
        "external note store and pull only the relevant notes back in.",
    ),
    PolicyChoice(
        "stale failed attempts",
        "clearing",
        "Dead-end attempts and superseded results crowd the window and invite "
        "repeats. Replace them with a one-line record of what failed and why.",
    ),
    PolicyChoice(
        "task boundary",
        "reset",
        "A finished task leaves stale details behind. Start a clean window from "
        "a structured handoff: goal, constraints, decisions, open tasks, "
        "artifacts, user preferences.",
    ),
    PolicyChoice(
        "sustained growth across tasks",
        "hybrid",
        "No single primitive holds over a long session. Clear stale tool "
        "results every step, compact near the threshold, and reset at task "
        "boundaries with a handoff.",
    ),
)


def _normalise_symptom(symptom: str) -> str:
    return " ".join(symptom.strip().lower().replace("-", " ").split())


_SYMPTOM_INDEX = {_normalise_symptom(choice.symptom): choice for choice in SYMPTOM_POLICY}
_SYMPTOM_ALIASES = {
    "window growth": "whole window growth",
    "context growth": "whole window growth",
    "bulky tool results": "bulky re fetchable tool results",
    "re fetchable tool results": "bulky re fetchable tool results",
    "memory": "cross session persistence",
    "agentic memory": "cross session persistence",
    "failed attempts": "stale failed attempts",
    "hybrid": "sustained growth across tasks",
    "long multi task session": "sustained growth across tasks",
}


def choose_primitive(symptom: str) -> PolicyChoice:
    key = _normalise_symptom(symptom)
    key = _SYMPTOM_ALIASES.get(key, key)
    if key not in _SYMPTOM_INDEX:
        known = ", ".join(choice.symptom for choice in SYMPTOM_POLICY)
        raise ValueError(f"unknown symptom {symptom!r}; known symptoms: {known}")
    return _SYMPTOM_INDEX[key]


def policy_table() -> list[PolicyChoice]:
    return list(SYMPTOM_POLICY)


# ---------------------------------------------------------------------------
# Hybrid policy simulation over the two-task run
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridConfig:
    window_budget: int = WINDOW_BUDGET
    compact_threshold: float = COMPACT_THRESHOLD
    keep_recent: int = KEEP_RECENT_TURNS
    keep_last_tool_results: int = KEEP_LAST_TOOL_RESULTS


@dataclass(frozen=True)
class StepRecord:
    step: int
    task: str
    turn_id: int
    role: str
    events: tuple[str, ...]
    tokens: int
    utilization: float
    over_budget: bool


@dataclass
class HybridRun:
    policy: str
    config: HybridConfig
    steps: list[StepRecord]
    final_turns: list[Turn]
    resets: int
    compactions: int
    cleared_results: int
    max_tokens: int
    max_utilization: float
    overflow_steps: int
    final_tokens: int
    boundary_tokens_before_reset: int
    handoff_tokens: int

    def final_text(self) -> str:
        return "\n".join(turn.text for turn in self.final_turns)


def simulate_run(
    policy: str,
    turns_a: Iterable[Turn] | None = None,
    turns_b: Iterable[Turn] | None = None,
    config: HybridConfig | None = None,
) -> HybridRun:
    """Play Task A then Task B through the window under a policy.

    policy="none"   : append everything, never clear, compact, or reset.
    policy="hybrid" : every step clear stale re-fetchable tool results; when
                      utilization exceeds the threshold run tuned compaction
                      (keep recent turns verbatim); before Task B build a
                      handoff and reset to a clean window.
    """
    if policy not in ("none", "hybrid"):
        raise ValueError(f"unknown policy: {policy}")
    config = config or HybridConfig()
    task_turns = {
        "A": list(turns_a) if turns_a is not None else build_task_a_turns(),
        "B": list(turns_b) if turns_b is not None else build_task_b_turns(),
    }

    context: list[Turn] = []
    steps: list[StepRecord] = []
    resets = 0
    compactions = 0
    cleared_results = 0
    summary_counter = 0
    boundary_tokens = 0
    handoff_tokens = 0

    for task in ("A", "B"):
        boundary_events: list[str] = []
        if task == "B":
            if policy == "hybrid" and context:
                boundary_tokens = total_tokens(context)
                handoff = build_handoff(context)
                handoff_tokens = count_tokens(handoff.render()) + MESSAGE_OVERHEAD_TOKENS
                context = [Turn(9000, "handoff", handoff.render())]
                resets += 1
                boundary_events.append(
                    f"reset:prev={boundary_tokens},handoff={handoff_tokens}"
                )
            else:
                boundary_events.append("task-boundary")

        for position, turn in enumerate(task_turns[task]):
            context.append(turn)
            events: list[str] = []
            if position == 0:
                events.extend(boundary_events)

            if policy == "hybrid":
                clearing = clear_tool_results(context, config.keep_last_tool_results)
                if clearing.cleared_call_ids:
                    context = list(clearing.turns)
                    cleared_results += len(clearing.cleared_call_ids)
                    events.append("clear:" + ",".join(clearing.cleared_call_ids))
                if total_tokens(context) > config.compact_threshold * config.window_budget:
                    compaction = compact(context, variant="tuned", keep_recent=config.keep_recent)
                    summary_counter += 1
                    summary_turn = Turn(9100 + summary_counter, "summary", compaction.summary)
                    context = [summary_turn] + list(compaction.kept_recent)
                    compactions += 1
                    events.append(
                        f"compact:{compaction.original_tokens}->{compaction.compacted_tokens}"
                    )

            tokens_now = total_tokens(context)
            steps.append(
                StepRecord(
                    step=len(steps) + 1,
                    task=task,
                    turn_id=turn.turn_id,
                    role=turn.role,
                    events=tuple(events),
                    tokens=tokens_now,
                    utilization=utilization(tokens_now, config.window_budget),
                    over_budget=tokens_now > config.window_budget,
                )
            )

    return HybridRun(
        policy=policy,
        config=config,
        steps=steps,
        final_turns=list(context),
        resets=resets,
        compactions=compactions,
        cleared_results=cleared_results,
        max_tokens=max(step.tokens for step in steps),
        max_utilization=max(step.utilization for step in steps),
        overflow_steps=sum(1 for step in steps if step.over_budget),
        final_tokens=total_tokens(context),
        boundary_tokens_before_reset=boundary_tokens,
        handoff_tokens=handoff_tokens,
    )


# ---------------------------------------------------------------------------
# Lab report
# ---------------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _fmt_ratio(numerator: int, denominator: int) -> str:
    pct = 100.0 * numerator / denominator if denominator else 0.0
    return f"{numerator}/{denominator} ({pct:.1f}%)"


def run_lab() -> dict[str, object]:
    turns_a = build_task_a_turns()
    turns_b = build_task_b_turns()
    facts_a = build_facts("A")
    facts_b = build_facts("B")
    facts_all = facts_a + facts_b

    raw_a_tokens = total_tokens(turns_a)
    raw_b_tokens = total_tokens(turns_b)
    raw_total_tokens = raw_a_tokens + raw_b_tokens
    role_counts = Counter(turn.role for turn in turns_a + turns_b)
    kind_counts = Counter(fact.kind for fact in facts_all)
    tool_turns = [turn for turn in turns_a + turns_b if turn.tool_call is not None]
    refetchable_count = sum(1 for turn in tool_turns if turn.tool_call.refetchable)
    non_refetchable_count = len(tool_turns) - refetchable_count

    # --- compaction -------------------------------------------------------
    naive = compact(turns_a, "naive")
    tuned = compact(turns_a, "tuned")
    naive_ctx = naive.context_text()
    tuned_ctx = tuned.context_text()
    naive_survived, total_facts_a = fact_recall(naive_ctx, facts_a)
    tuned_survived, _ = fact_recall(tuned_ctx, facts_a)
    lost_naive = lost_answers(naive_ctx, facts_a)
    chatter_probe = "One moment please"
    chatter_present_tuned = chatter_probe.lower() in tuned_ctx.lower()
    recent_chatter_present = "Thanks for your patience today" in tuned_ctx
    by_kind: dict[str, dict[str, int]] = {}
    for kind in FACT_KINDS:
        kind_facts = [fact for fact in facts_a if fact.kind == kind]
        by_kind[kind] = {
            "total": len(kind_facts),
            "naive": fact_recall(naive_ctx, kind_facts)[0],
            "tuned": fact_recall(tuned_ctx, kind_facts)[0],
        }

    # --- clearing and re-fetch -------------------------------------------
    clearing = clear_tool_results(turns_a, KEEP_LAST_TOOL_RESULTS)
    tool_rows: list[dict[str, object]] = []
    for original, after in zip(turns_a, clearing.turns):
        if original.tool_call is None:
            continue
        call = original.tool_call
        if call.call_id in clearing.cleared_call_ids:
            action = "cleared"
        elif call.call_id in clearing.protected_call_ids:
            action = "protected"
        elif call.call_id in clearing.kept_recent_call_ids:
            action = "kept-recent"
        else:
            action = "unchanged"
        tool_rows.append(
            {
                "call_id": call.call_id,
                "tool": call.tool,
                "refetchable": call.refetchable,
                "action": action,
                "before": turn_tokens(original),
                "after": turn_tokens(after),
                "saved": turn_tokens(original) - turn_tokens(after),
            }
        )

    tool_store = ToolStore.from_turns(turns_a)
    cleared_tool_turns = [turn for turn in clearing.turns if turn.cleared]
    refetch_turn = next(
        turn for turn in cleared_tool_turns if turn.tool_call.tool == "get_invoice"
    )
    original_refetch_turn = next(
        turn for turn in turns_a if turn.turn_id == refetch_turn.turn_id
    )
    refetch_payload = refetch_tool(tool_store, refetch_turn)
    restored_turn = restore_cleared_turn(tool_store, refetch_turn)
    refetch_exact = refetch_payload == original_refetch_turn.text
    placeholder_preview = cleared_placeholder(refetch_turn.tool_call)
    non_refetchable_turns = [
        turn for turn in turns_a if turn.tool_call is not None and not turn.tool_call.refetchable
    ]
    try:
        refetch_tool(tool_store, non_refetchable_turns[0])
        refused = False
    except NotRefetchableError:
        refused = True

    # --- notes / agentic memory ------------------------------------------
    note_store = NoteStore()
    for note in build_notes():
        note_store.write(note)
    probes = note_probes()
    note_pull_rows: list[dict[str, object]] = []
    for probe in probes:
        pull = note_store.pull(probe.query, k=1)
        text = pulled_text(pull).lower()
        hits = sum(1 for fact in probe.expected_facts if fact.lower() in text)
        note_pull_rows.append(
            {"probe": probe, "pull": pull, "hits": hits, "total": len(probe.expected_facts)}
        )
    irrelevant_query = "What should we order for lunch?"
    irrelevant_pull = note_store.pull(irrelevant_query, k=1)
    note_hits, note_total = note_probe_hits(note_store, probes)
    note_pulled_tokens = sum(row["pull"].tokens for row in note_pull_rows)

    # --- reset vs compaction, context anxiety ----------------------------
    handoff = build_handoff(turns_a)
    handoff_text = handoff.render()
    handoff_tokens = count_tokens(handoff_text) + MESSAGE_OVERHEAD_TOKENS
    thin_text = thin_handoff_text(handoff)
    thin_tokens = count_tokens(thin_text) + MESSAGE_OVERHEAD_TOKENS
    raw_a_text = "\n".join(turn.text for turn in turns_a)
    strategy_specs = [
        ("raw transcript", raw_a_text, raw_a_tokens, "verbatim history"),
        ("compaction naive", naive_ctx, naive.compacted_tokens, "summary + 4 recent turns"),
        ("compaction tuned", tuned_ctx, tuned.compacted_tokens, "summary + 4 recent turns"),
        ("reset + handoff", handoff_text, handoff_tokens, "handoff only (clean slate)"),
        ("reset + thin handoff", thin_text, thin_tokens, "goal only (clean slate)"),
    ]
    reset_rows: list[dict[str, object]] = []
    for name, text, tokens, continuity in strategy_specs:
        survived, total = fact_recall(text, facts_a)
        report = anxiety_report(text)
        reset_rows.append(
            {
                "strategy": name,
                "tokens": tokens,
                "survived": survived,
                "total": total,
                "report": report,
                "continuity": continuity,
            }
        )
    reset_by_name = {row["strategy"]: row for row in reset_rows}
    handoff_field_counts = {name: len(values) for name, values in handoff.fields().items()}
    handoff_missing = handoff.missing_fields()

    # --- per-symptom policy table ----------------------------------------
    policy = policy_table()

    # --- hybrid policy run ------------------------------------------------
    config = HybridConfig()
    run_none = simulate_run("none", turns_a, turns_b, config)
    run_hybrid = simulate_run("hybrid", turns_a, turns_b, config)
    none_facts_survived = fact_recall(run_none.final_text(), facts_all)[0]
    hybrid_facts_survived = fact_recall(run_hybrid.final_text(), facts_all)[0]
    overflow_limit = int(config.compact_threshold * config.window_budget)

    print("=" * 78)
    print("TOPIC 36 - COMPACTION, TOOL-RESULT CLEARING, AND CONTEXT RESETS LAB")
    print("=" * 78)
    print()

    print("1. Transcript and token accounting")
    print(f"   turns: {len(turns_a)} (task A) + {len(turns_b)} (task B) = {len(turns_a) + len(turns_b)}")
    print(f"   roles: {dict(role_counts)}")
    print(f"   tracked facts: {len(facts_all)} (task A={len(facts_a)}, task B={len(facts_b)})")
    print(f"   fact kinds: {dict(kind_counts)}")
    print(
        f"   tool results: {len(tool_turns)} (refetchable {refetchable_count}, "
        f"non-refetchable {non_refetchable_count})"
    )
    print(f"   raw tokens: task A={raw_a_tokens}, task B={raw_b_tokens}, full run={raw_total_tokens}")
    print(
        f"   window budget: {WINDOW_BUDGET} tokens; compact threshold: "
        f"{config.compact_threshold:.2f} ({overflow_limit} tokens)"
    )
    print(
        f"   raw utilization: task A={_pct(raw_a_tokens / WINDOW_BUDGET)}, "
        f"full run={_pct(raw_total_tokens / WINDOW_BUDGET)}"
    )
    print("   token proxy: ceil(chars/4) per message text + 4 tokens per message")
    print()

    print("2. Compaction: naive vs tuned recall-first summary (task A)")
    print("   variant    tokens   saved  reduction  facts  recall  precision  hallucinated")
    print(
        f"   {'raw':<8}{raw_a_tokens:>8}{0:>8}  {_pct(0.0):>8}  "
        f"{total_facts_a:>2}/{total_facts_a:<2}  {1.0:>6.2f}  {'n/a':>9}  {0:>12}"
    )
    for label, result, survived in (
        ("naive", naive, naive_survived),
        ("tuned", tuned, tuned_survived),
    ):
        recall = survived / total_facts_a
        print(
            f"   {label:<8}{result.compacted_tokens:>8}{result.dropped_tokens:>8}  "
            f"{_pct(result.reduction):>8}  {survived:>2}/{total_facts_a:<2}  "
            f"{recall:>6.2f}  {result.precision:>9.2f}  {result.hallucinated_claims:>12}"
        )
    print(
        f"   naive compacted = summary {naive.summary_tokens} tok + "
        f"{len(naive.kept_recent)} recent turns {naive.kept_tokens} tok"
    )
    print(
        f"   tuned compacted = summary {tuned.summary_tokens} tok + "
        f"{len(tuned.kept_recent)} recent turns {tuned.kept_tokens} tok"
    )
    print(
        f"   tuned dropped {tuned.dropped_tokens} of {tuned.original_tokens} tokens "
        f"({_pct(tuned.reduction)}); older chatter kept: {chatter_present_tuned}; "
        f"recent-turn chatter kept: {recent_chatter_present}"
    )
    print(f"   lost under naive ({len(lost_naive)} facts): {', '.join(lost_naive)}")
    print("   survival by kind:")
    print("      kind        facts  naive  tuned")
    for kind in FACT_KINDS:
        row = by_kind[kind]
        print(f"      {kind:<10}  {row['total']:>5}  {row['naive']:>5}  {row['tuned']:>5}")
    print("   tuned summary text:")
    for line in tuned.summary.splitlines():
        print(f"      {line}")
    print()

    print("3. Tool-result clearing and re-fetch (task A)")
    print("   call    tool                    refetch  action       before  after  saved")
    for row in tool_rows:
        flag = "yes" if row["refetchable"] else "no"
        print(
            f"   {row['call_id']:<8}{row['tool']:<24}{flag:<9}{row['action']:<12}"
            f"{row['before']:>6}{row['after']:>7}{row['saved']:>7}"
        )
    print(
        f"   totals: {clearing.original_tokens} -> {clearing.cleared_tokens} tokens, "
        f"saved {clearing.saved_tokens} ({_pct(clearing.reduction)})"
    )
    print(f"   cleared: {', '.join(clearing.cleared_call_ids)}")
    print(f"   kept recent refetchable: {', '.join(clearing.kept_recent_call_ids)}")
    print(f"   protected non-refetchable: {', '.join(clearing.protected_call_ids)}")
    print(f"   placeholder: {placeholder_preview[:96]}...")
    print(
        f"   re-fetch {refetch_turn.tool_call.call_id} ({refetch_turn.tool_call.tool}): "
        f"placeholder {turn_tokens(refetch_turn)} tok -> restored {turn_tokens(restored_turn)} tok; "
        f"exact payload match: {refetch_exact}"
    )
    print(
        "   non-refetchable preserved verbatim: "
        + ", ".join(f"{t.tool_call.call_id} ({t.tool_call.tool})" for t in non_refetchable_turns)
        + f"; re-fetch refused: {refused}"
    )
    print()

    print("4. Structured note-taking / agentic memory")
    print(
        f"   notes in external store: {len(note_store.notes())}; store tokens: "
        f"{note_store.store_tokens()}; window cost while stored: 0"
    )
    print("   query                                         pulled note     tokens  facts hit")
    for row in note_pull_rows:
        probe = row["probe"]
        pull = row["pull"]
        ids = ",".join(note.note_id for note in pull.pulled) or "-"
        print(
            f"   {probe.query:<45}{ids:<16}{pull.tokens:>6}  "
            f"{row['hits']}/{row['total']}"
        )
    print(
        f"   irrelevant query \"{irrelevant_query}\": pulled "
        f"{len(irrelevant_pull.pulled)} notes, {irrelevant_pull.tokens} tokens"
    )
    print(
        f"   hard reset (empty window): without notes 0/{note_total} facts; "
        f"with notes {note_hits}/{note_total} facts at {note_pulled_tokens} pulled tokens"
    )
    print()

    print("5. Context reset vs compaction, and context anxiety (task A)")
    print("   strategy             tokens  facts  reasks  contradict  pref_viol  events  continuity")
    for row in reset_rows:
        report: AnxietyReport = row["report"]
        print(
            f"   {row['strategy']:<20}{row['tokens']:>7}  "
            f"{row['survived']:>2}/{row['total']:<2}  {report.reasks:>6}  "
            f"{report.contradictions:>10}  {report.preference_violations:>9}  "
            f"{report.total_events:>6}  {row['continuity']}"
        )
    print(
        f"   handoff fields: {handoff_field_counts}; missing: "
        f"{list(handoff_missing) or 'none'}; handoff tokens: {handoff_tokens}"
    )
    print(f"   handoff vs tuned compaction tokens: {handoff_tokens} vs {tuned.compacted_tokens}")
    for name in ("compaction naive", "reset + thin handoff"):
        report = reset_by_name[name]["report"]
        print(
            f"   anxiety [{name}] wasted_tokens={report.wasted_tokens}, "
            f"events={list(report.events)}"
        )
    print()

    print("6. Symptom-to-primitive policy chooser")
    for choice in policy:
        lines = textwrap.wrap(choice.rationale, width=62)
        print(f"   {choice.symptom:<29} -> {choice.primitive:<10} {lines[0]}")
        for line in lines[1:]:
            print(f"   {'':<29}    {'':<10} {line}")
    print()

    print("7. Hybrid policy over the scripted two-task run")
    print(
        f"   config: budget={config.window_budget}, threshold={config.compact_threshold:.2f} "
        f"({overflow_limit} tokens), keep_recent={config.keep_recent}, "
        f"keep_last_tool_results={config.keep_last_tool_results}, reset at task boundary"
    )
    print("   step task turn role        no-policy      over   hybrid         events")
    print("                                    tokens   util         tokens   util")
    for none_step, hybrid_step in zip(run_none.steps, run_hybrid.steps):
        over = "OVER" if none_step.over_budget else "ok"
        events = ",".join(hybrid_step.events)
        print(
            f"   {none_step.step:>4} {none_step.task:<4} {none_step.turn_id:>4} "
            f"{none_step.role:<10}{none_step.tokens:>6} {_pct(none_step.utilization):>6}  "
            f"{over:<5}{hybrid_step.tokens:>6} {_pct(hybrid_step.utilization):>6}  {events}"
        )
    none_final = run_none.final_tokens
    hybrid_final = run_hybrid.final_tokens
    final_saving = 1.0 - hybrid_final / none_final if none_final else 0.0
    print(
        f"   no-policy: max {run_none.max_tokens} tokens ({_pct(run_none.max_utilization)}), "
        f"overflow steps {run_none.overflow_steps}/{len(run_none.steps)}, final {none_final}, "
        f"compactions {run_none.compactions}, resets {run_none.resets}, "
        f"cleared {run_none.cleared_results}, facts {none_facts_survived}/{len(facts_all)}"
    )
    print(
        f"   hybrid:    max {run_hybrid.max_tokens} tokens ({_pct(run_hybrid.max_utilization)}), "
        f"overflow steps {run_hybrid.overflow_steps}/{len(run_hybrid.steps)}, final {hybrid_final} "
        f"({_pct(run_hybrid.final_tokens / config.window_budget)} of budget), "
        f"compactions {run_hybrid.compactions}, resets {run_hybrid.resets}, "
        f"cleared {run_hybrid.cleared_results}, facts {hybrid_facts_survived}/{len(facts_all)}"
    )
    print(
        f"   reset at task boundary: {run_hybrid.boundary_tokens_before_reset} tokens before "
        f"-> {run_hybrid.handoff_tokens} token handoff; hybrid final vs no-policy final: "
        f"{hybrid_final} vs {none_final} tokens (-{_pct(final_saving)})"
    )
    print()
    print("   Rule of thumb: clear stale re-fetchable results first, compact when the window")
    print("   itself grows, reset at task boundaries with a structured handoff, and keep")
    print("   cross-session facts in notes so they survive any reset.")
    print()
    print("=" * 78)

    return {
        "turns_a": turns_a,
        "turns_b": turns_b,
        "facts_a": facts_a,
        "facts_b": facts_b,
        "raw_a_tokens": raw_a_tokens,
        "raw_b_tokens": raw_b_tokens,
        "raw_total_tokens": raw_total_tokens,
        "budget": WINDOW_BUDGET,
        "threshold": config.compact_threshold,
        "overflow_limit": overflow_limit,
        "naive": naive,
        "tuned": tuned,
        "naive_recall": (naive_survived, total_facts_a),
        "tuned_recall": (tuned_survived, total_facts_a),
        "by_kind": by_kind,
        "lost_naive": lost_naive,
        "clearing": clearing,
        "tool_rows": tool_rows,
        "refetch": {
            "call_id": refetch_turn.tool_call.call_id,
            "tool": refetch_turn.tool_call.tool,
            "payload": refetch_payload,
            "exact": refetch_exact,
            "placeholder_tokens": turn_tokens(refetch_turn),
            "restored_tokens": turn_tokens(restored_turn),
            "non_refetchable_refused": refused,
        },
        "note_store": note_store,
        "note_pull_rows": note_pull_rows,
        "irrelevant_pull": irrelevant_pull,
        "note_probe_hits": (note_hits, note_total),
        "note_pulled_tokens": note_pulled_tokens,
        "handoff": handoff,
        "handoff_tokens": handoff_tokens,
        "thin_handoff_tokens": thin_tokens,
        "reset_rows": reset_rows,
        "policy": policy,
        "config": config,
        "run_none": run_none,
        "run_hybrid": run_hybrid,
        "none_facts_survived": none_facts_survived,
        "hybrid_facts_survived": hybrid_facts_survived,
        "chatter_present_tuned": chatter_present_tuned,
        "recent_chatter_present": recent_chatter_present,
    }


def main() -> None:
    run_lab()


if __name__ == "__main__":
    main()
