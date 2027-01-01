## Summary

<!-- Describe what this PR changes and why. -->

Fixes #

## Type of Change

- [ ] Bug fix
- [ ] New feature / enhancement
- [ ] New driver (`smallerlm/drivers/{operations,compute,serving}/<driver_id>/`)
- [ ] Documentation / tests / CI

## Checklist

- [ ] **Zero host dependencies preserved**: Code in `smallerlm/` imports only Python 3.10+ standard library or `smallerlm.*`
- [ ] **Offline tests pass**: `python -m unittest discover -s tests -v`
- [ ] **Mock smoke check passes**: `python main.py --mock hardware --json`
- [ ] **Driver conformance** (if adding/editing a driver): `manifest.json`, `driver.py`, and `test_driver.py` are self-contained per `CONTRIBUTING_DRIVERS.md`
- [ ] **Docs updated** (if user-facing behavior, CLI flags, or drivers changed)
