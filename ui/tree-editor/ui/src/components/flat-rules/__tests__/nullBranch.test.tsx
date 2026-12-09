import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen } from '@testing-library/react';

vi.mock('@/lib/live-ops', () => {
  const unloaded = () => { throw new Error('merge-core wasm is not loaded'); };
  return { diff: unloaded, apply: unloaded, loadLiveOps: unloaded, liveOpsLoaded: () => false };
});
vi.mock('../api', () => ({ flatRuleApi: { updateProject: vi.fn() } }));
vi.mock('@/hooks/use-toast', () => ({ toast: vi.fn(), useToast: () => ({ toast: vi.fn() }) }));
vi.mock('@/lib/background-token-refresh', () => ({ subscribeToStoreActivity: vi.fn() }));

import { useFlatRuleStore, buildDocument } from '../useFlatRuleStore';
import { copyWithNewIds } from '../copyNode';
import { NodeBlock } from '../NodeBlock';

const state = () => useFlatRuleStore.getState();
const cases = (): any => ({
  id: 'c', type: 'cases', op: 'ranges', feature: 'x', strict: false,
  conditions: [{ when: { min: null, max: 5 }, then: 1 }],
  branches: [null, { id: 'b1', type: 'leaf', result_idx: 0 }],
  otherwise: 1,
});
const data = () => ({
  type: 'prioritized_flat_rule', input_schema: [['x', 'Float64']], parameters: {}, mode: 'first_match',
  output: { dtypes: [['Action', 'String']], type_defs: {}, data: [{ Action: 'A' }], default: { Action: 'D' } },
  rules: [{ meta: { name: 'R' }, rule: cases() }],
});
const open = () => state().initializeFromProject({ id: 'p', name: 'P', version: 1, project_data: data() } as any);

describe('a cases rule with a null branch', () => {
  it('is copied with the null branch kept', () => {
    expect((copyWithNewIds(cases()) as any).branches[0]).toBeNull();
  });

  it('opens, takes an edit to a condition and builds back with the null branch', () => {
    open();
    const treeId = state().trees[0].id;
    state().updateNodeValue(treeId, 'b1', 'result_idx', 0);
    state().updateConditionInGroup(treeId, 'none', 0, {});
    state().updateNodeValue(treeId, 'c', 'feature', 'y');

    const rule: any = buildDocument(state()).rules[0].rule;
    expect(rule.feature).toBe('y');
    expect(rule.branches).toEqual([null, expect.objectContaining({ id: 'b1' })]);
  });

  it('is shown as a branch with no rule', () => {
    open();
    render(
      <NodeBlock
        node={state().trees[0].rootNode}
        treeId={state().trees[0].id}
        availableParameters={[]}
        onDragStart={vi.fn()} onDragOver={vi.fn()} onDrop={vi.fn()} onCopyNode={vi.fn()}
        onDeleteBranch={vi.fn()} onAddBranch={vi.fn()} onAddOtherwiseBranch={vi.fn()}
      />,
    );
    expect(screen.getByText(/no rule/i)).toBeTruthy();
  });
});
