# Topic 11 — Structured output

Structured output turns free-form model text into a validated object. The schema is the contract; a
repair attempt is a second chance, not permission to accept invalid JSON.

## 1. Schema first

Define the fields and their constraints before writing the prompt. A model that returns an extra field
should fail validation rather than silently changing the caller's data.

## 2. Shared retrieval paragraph

The near-duplicate paragraph is shared with another fixture note: retrieval quality depends on the
embedding profile, the chunk boundaries, and the candidate list size.

## 3. Repair once

If the first response is invalid, send one repair request with the validation error. If the repair is
also invalid, abstain with `invalid_model_output` instead of inventing a result.

## 4. Validation checklist

- Required fields are present.
- Types match the schema.
- Unknown fields are rejected.
- Citation markers are contiguous.
