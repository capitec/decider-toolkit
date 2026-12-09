# Numeric and numba traps

Kept from the old project CLAUDE.md.

- No generated source: fused kernels are built in-process from LLVM IR, and
  user steps use numba's disk cache with the key extended by content
  (`fingerprint` plus `SALT`). Key compiled code by content, never by path or
  name.
- Serving kernels are `nogil=True`. `fastmath` is off by default.
- Kernels use CPython-equal `round(x, n)` and `x ** n` (an int ** int is an exact int64 power: a negative exponent or a result beyond int64 raises, where Python gives a float or a big int); other int64 arithmetic still wraps silently. Money
  is `Currency` / `Decimal[p, s]`: an int64 mantissa with the scale in the type, half-even
  operators, `decikit.types.decimal.round` for other modes. Running totals accumulate in float64.
- Compile-time failures and steps compiled engines refuse fall back to Python per
  step (with a warning; `FusedEngine(strict_compile=True)` raises). Runtime errors
  always propagate.
- Nested polymorphic pydantic fields need `SerializeAsAny`, or subclass fields
  are silently dropped on dump.
- Single-record calls take a dict, not keyword arguments. Cache converted params
  bundles; conversion costs more than validation.
- Each git worktree has its own numba cache, so the first test run in a fresh
  worktree is slow.
