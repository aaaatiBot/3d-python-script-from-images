# Mode Selection Matrix

Choose the generation mode **before** writing `build_<asset>.py`:

| Question | Mode A: Parametric Procedural | Mode B: Silhouette / Visual Hull | Mode C: Hybrid Reference-Projected |
| :--- | :--- | :--- | :--- |
| Clean geometric/cylindrical/beveled parts? | **Yes (Best)** | Overkill | Unnecessary |
| Front + Side organic silhouettes available? | Hard | **Yes (Best)** | Optional |
| Character or richly painted surface details? | Poor fit | Loses painted detail | **Yes (Best)** |
| Needs facial rig / animation? | No | No | **Yes** |
| Editability of exact dimensions | **Highest** | Medium | Medium-High |

## Escalation Rule
- Start with **Mode A** for hard-surface props, tools, vessels, plants with stems/nodes, and architectural pieces.
- Move to **Mode B** when organic curved contours dominate and front + side views exist.
- Move to **Mode C** when fidelity requires exact artwork/illustration colors, clothing patterns, or expressive characters.
