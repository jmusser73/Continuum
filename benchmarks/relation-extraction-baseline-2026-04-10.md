# Relation Extraction Baseline 2026-04-10

This benchmark tracks the fact-layer person extraction slices separately:

- roles
- person-to-person relationships
- authority signals

Runner:

```bash
.venv/bin/python evaluate_fact_relations.py
```

Current seeded result:

- roles: `precision=1.000 recall=1.000 f1=1.000`
- relationships: `precision=1.000 recall=0.000 f1=0.000`
- authority: `precision=1.000 recall=1.000 f1=1.000`

Interpretation:

- Role extraction is currently strong on the seeded relation dataset.
- Authority extraction is currently strong on the seeded relation dataset.
- Relationship extraction is still the active gap.

Important architectural note:

- Fact bundles now record `source_document.metadata.relationship_extraction`
- Person query payloads now surface `context_payload.relationship_extraction`

That means an empty `relationship_attributes` list is no longer ambiguous. The system can now distinguish:

- no relationship extracted
- relation extraction unavailable
- relation extraction backend failure
