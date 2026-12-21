# Inference method source contracts

These references describe published algorithms, inspected source revisions,
implementation boundaries and explicit adaptations. They contain reusable method
documentation; private checkpoint choices, trial histories, measurements and
installation receipts stay in ignored local records.

| Method | Reference | Scope |
| --- | --- | --- |
| Runtime scheduling | [Inference contract](../inference.md) | Request admission, timeline alignment and composition |
| RTC | [XPolicyLab contract](../deployment/xpolicylab.md#rtc-contract) | Inference-time Pi-guided conditioning |
| AAC | [AAC equations](aac.md), [Pi05 integration](aac-pi05.md) | Candidate sampling, entropy and execution length |
| ACT | [Runtime composition](../inference.md#optional-algorithm-composition) | Temporal aggregation of overlapping predictions |
| PAINT | [PAINT algorithm](paint-pi05.md) | Initial-noise prefix repainting |
| AutoHorizon | [AutoHorizon algorithm](autohorizon-pi05.md) | Attention selection and selected-prefix execution |
| BID backward-only | [Backward criterion](bid-backward.md) | Partial method: no forward contrast or weak policy |
| ChunkTrust | [AHS and RTC+AHS](../chunktrust.md) | Frozen PI-family selector and runtime adaptation |

For a new method, record its official source and commit, input/output semantics,
equations, update order, defaults, ownership and every deliberate difference.
Classify each comparison as exact, an equivalent adaptation, different or unverified.
Use [the template](TEMPLATE.md) for local validation records. Source conformity,
real-weight inference and physical task results are separate evidence levels; do
not mark an algorithm qualified from a menu entry or a finite fake output.
