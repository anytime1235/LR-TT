# Tests

The test suite of aihwkit and the LR-TT smoke test run with pytest (`pip install pytest parameterized`). From the repository root:

```
make pytest                                   # full suite
python -m pytest tests/test_lrtt_smoke.py     # LR-TT smoke test
pytest -v -s tests/test_presets.py            # one file
```

CUDA tests are skipped when the package is built without CUDA (or with `SKIP_CUDA_TESTS` set).
