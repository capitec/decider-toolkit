"""Structured decision tracing: capture per-event evidence from a run.

Examples
--------
```python
from decikit.lab.trace import Kind, TraceSink

sink = TraceSink()
pipeline.compile("fused").run(df, trace=sink)
steps = [e for e in sink.events() if e.kind is Kind.STEP]
```
"""
from decikit.pipeline._engine.trace import Adapter, Kind, PassThroughAdapter, TraceEvent, TraceLossError, TraceSink

__all__ = ["Adapter", "Kind", "PassThroughAdapter", "TraceEvent", "TraceLossError", "TraceSink"]
