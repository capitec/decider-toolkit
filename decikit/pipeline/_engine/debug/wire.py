from __future__ import annotations

from typing import Annotated

from pydantic import Field, TypeAdapter

from decikit.pipeline._engine.debug.events import Event

EVENT = TypeAdapter(Annotated[Event, Field(discriminator="kind")])
"""JSON for one event.

Examples
--------
```python
EVENT.validate_json(EVENT.dump_json(event)) == event
```
"""

EVENT_LOG = TypeAdapter(list[Annotated[Event, Field(discriminator="kind")]])
"""JSON for a list of events, such as `session.events`.

Examples
--------
```python
EVENT_LOG.validate_json(EVENT_LOG.dump_json(session.events)) == session.events
```
"""
