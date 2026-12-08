# Fixed encounter workflow graph

```mermaid
flowchart TD
    A[Intake and cutoff validation] --> B[Vitals screening]
    A --> C[Labs stub]
    A --> D[Complaint concept parser]
    A --> E[Strictly prior history]
    A --> F[Frozen S3 GBT prediction]
    B --> G[Rule-table coordinator]
    C --> G
    D --> G
    E --> G
    F --> G
    G --> H{Verifier enabled?}
    H -->|No| J[Template and JSON reporting]
    H -->|Yes| I[Provenance, timeline, missingness, consistency, uncertainty]
    I -->|At most 2 bounded checks| B
    I -->|At most 2 bounded checks| D
    I -->|Complete| J
```

The graph is deterministic and rule-based. Optional local explanation is disabled
by default, accepts only retrieved evidence items, and cannot produce or modify
scores. Screening thresholds are not diagnoses. FULL per-stay results remain local;
the workflow evaluation report contains aggregate metrics only.
