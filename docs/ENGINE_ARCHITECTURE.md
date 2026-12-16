# SkellMind — ten-engine architecture / R8

Each engine is a responsibility boundary, not a claim of a finished service.
Reuse existing verified implementations across repositories rather than duplicate.

| Engine | Existing evidence | Next independent gate |
| --- | --- | --- |
| SkellAwaken | Native sufficient-statistics learning; synthetic neural rehearsal R5 | Open-model adaptation with frozen retention tests |
| SkellEvolution | Native projection selection; R8 experiment runner | Larger predeclared independent workloads, persisted experiment records |
| SkellGenesis | SkellLang verified affine and arithmetic synthesis | Unseen problem families, exact certificates, optimized baselines |
| SkellSoul | Local source-identified retrieval; private phrase packs; R8 lexical research | Persistent consent-scoped semantic index, embeddings and provenance |
| SkellReason | R5.1 exact arithmetic routing; live hybrid app | New problem families and direct pinned SkellLang integration |
| SkellVision | No qualified implementation in Mind | Licensed image model, independent visual tests |
| SkellEars | Related ecosystem DSP; no qualified Mind multimodal model | Licensed audio encoder and real-audio tests |
| SkellVoice | Private Skellenese phrase mode (written only) | Pronunciation authority, speech inference, independent listening tests |
| SkellCompute | Existing SkellLang artifact replay, not distributed Mind | Authenticated job protocol, replay protection and device qualification |
| SkellGuardian | Explicit local policy and validation; R8 activation/rollback | Durable authenticated registry, isolation, external security audit |

R8 adds a bounded generic offline evaluation API. Candidate configurations
are JSON data, not executable plugins. Separate validation and holdout sets
have unique IDs and distinct input fingerprints. Candidate selection occurs
only on validation; a selected candidate is evaluated once on holdout. Require
strict improvement and no individually regressing baseline successes. Reports
bind dataset fingerprints and metrics. Explicit caller approval is necessary
for in-memory activation; rollback retains the earlier configuration. Report
digest is not a signature or authorization mechanism. Caller controls trust,
independence, and persistent storage. No automatic self-modification.

Synthetic retrieval experiment: 16 documents, 18 validation and 18 holdout
queries; exact, single-character substitutions, unknown and tied cases.
Two candidates compare with token overlap. IDF+one-edit selected on
validation: 10/18 to 18/18; holdout: 10/18 to 18/18, zero regressions.
Four local unit tests pass (selection, deliberately regressing candidate,
approval/rollback, abstention). The fixture is intentionally narrow; no
learned embeddings, large-scale retrieval or natural-language quality claims.
The selected configuration is NOT automatically deployed to the application.
Prior live Qwen raw quality gates remain enforced. Private Skellenese content
and canon expansion remain deferred. No public private-data upload.
