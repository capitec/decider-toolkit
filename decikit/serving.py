"""Serving a pipeline over HTTP: `RequestHandler` reads a request, runs the pipeline and writes the answer.

Examples
--------
```python
from decikit.serving import RequestHandler


class Handler(RequestHandler):
    def output_fn(self, output, accept):
        ...
```
"""
from decikit._tooling.serving import RequestHandler

__all__ = ["RequestHandler"]
