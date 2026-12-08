"""The intermediate representation of a flow: declarations, nodes and origins.

Examples
--------
```python
from decikit.pipeline.ir import iter_nodes, to_ir
paths = [node.path for node in iter_nodes(to_ir(pipeline))]
```
"""
from decikit.pipeline._engine.ir import (BranchNode, CallNode, Input, IRContext, IRNode, LoopNode, NullPolicy, Origin, Output,
                                ParamDecl, SequenceNode)
from decikit.pipeline._engine.ir.context import step_map, to_ir
from decikit.pipeline._engine.ir.absent import has_optional_key, without_absent
from decikit.pipeline._engine.ir.decls import base_annotation
from decikit.pipeline._engine.ir.nodes import FiniteStateMachineNode, ScatterGatherNode, iter_nodes
from decikit.pipeline._engine.ir.origin import check_id, check_name
from decikit.pipeline._engine.types import decimal_info, pydantic_ready

__all__ = [
    "BranchNode", "CallNode", "FiniteStateMachineNode", "IRContext", "IRNode", "Input", "LoopNode", "NullPolicy",
    "Origin", "Output", "ParamDecl", "ScatterGatherNode", "SequenceNode", "base_annotation", "check_id", "check_name",
    "decimal_info", "has_optional_key", "iter_nodes", "pydantic_ready", "step_map", "to_ir", "without_absent",
]
