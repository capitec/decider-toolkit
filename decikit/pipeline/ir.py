"""The intermediate representation of a flow: declarations, nodes and origins.

Examples
--------
```python
from decikit.pipeline.ir import iter_nodes, to_ir
paths = [node.origin.path for node in iter_nodes(to_ir(pipeline))]
```
"""
from decikit.pipeline._engine.ir.absent import has_optional_key, without_absent
from decikit.pipeline._engine.ir.context import IRContext, step_map, to_ir
from decikit.pipeline._engine.ir.decls import Input, NullPolicy, Output, ParamDecl, base_annotation
from decikit.pipeline._engine.ir.nodes import (BranchNode, CallNode, IRNode, LoopNode, ScatterGatherNode, SequenceNode,
                                               iter_nodes)
from decikit.pipeline._engine.ir.origin import Origin, check_id, check_name
from decikit.pipeline._engine.types import decimal_info

__all__ = [
    "BranchNode", "CallNode", "IRContext", "IRNode", "Input", "LoopNode", "NullPolicy",
    "Origin", "Output", "ParamDecl", "ScatterGatherNode", "SequenceNode", "base_annotation", "check_id", "check_name",
    "decimal_info", "has_optional_key", "iter_nodes", "step_map", "to_ir", "without_absent",
]
