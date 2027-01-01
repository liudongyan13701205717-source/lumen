## What & why

<!-- One logical change. What problem does this fix, and how was it found? -->

## How it was verified

- [ ] `pytest tests/ -q` passes locally
- [ ] `ruff check src/ tests/` passes
- [ ] If ranking behaviour changed: before/after numbers from `lumen eval`
      (paste the summary table; state which query set)

```
<paste eval summary or test output>
```

## Honest-claims checklist

Lumen's docs only claim measured things. If this PR touches quality, latency,
or compatibility:

- [ ] Numbers cited are from the query sets in `src/lumen/eval/`, not cherry-picked
- [ ] Any new limitation is stated in the README's honest-limits section
- [ ] No new API-key or server requirement in the default path
