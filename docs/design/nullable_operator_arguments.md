# Nullable operator arguments

An operator argument can accept `None` without having a default value. Use
`nullable: true` in the operator YAML to express this independently of `default`:

```yaml
args:
  to:
    dtype: int
    nullable: true
```

The caller must supply `to`, and its value may be an integer or `None`. The
PyBoost parser signature contains `int? to`, and C++ receives an optional integer.
Graph argument matching accepts `None`, while the default-value dictionary does
not acquire a `to` entry. Missing arguments therefore remain errors in both modes.

| Definition | May be omitted | Accepts None |
| --- | --- | --- |
| `dtype: int` | No | No |
| `dtype: int`, `nullable: true` | No | Yes |
| `dtype: int`, `default: 0` | Yes | No |
| `dtype: int`, `nullable: true`, `default: 0` | Yes | Yes |
| `dtype: int`, `default: None` | Yes | Yes |

Existing `default: None` declarations retain their behavior and generated parser
signatures. `nullable` defaults to false; `default: None` continues to imply that
None is accepted. The nullable flag must be a YAML boolean. Supported nullable
argument types use the existing optional conversion functions; this change does
not add new scalar or container types.

Run the generation regressions without initializing a device:

```bash
python tests/ut/python/ops_generate/test_nullable_arguments.py
```

A consuming operator must also test the generated runtime binding: passing None,
omitting a required argument, ordinary values, keyword arguments and overload
selection. Generation tests alone do not validate the C++ runtime parser.
