import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';

vi.mock('@/api', () => ({ getProjectApiV1ProjectsProjectIdGet: vi.fn(), updateProjectApiV1ProjectsProjectIdPut: vi.fn() }));
vi.mock('@/hooks/use-toast', () => ({ toast: vi.fn(), useToast: () => ({ toast: vi.fn() }) }));
vi.mock('@/lib/background-token-refresh', () => ({ subscribeToStoreActivity: vi.fn() }));

import { useEditorStore } from '@/components/editor/useEditorStore';
import { FeaturesTab } from '../FeaturesTab';

const state = () => useEditorStore.getState();
const at = (x = 0) => ({ x, y: 0 });
const cases = (id: string, feature: any) => ({ id, position: at(), data: { type: 'cases', op: 'ranges', feature, conditions: [{ min: null, max: 5 }] } });
const unary = (id: string, feature: string) => ({ id, position: at(), data: { type: 'unary', condition: { op: '<', feature, threshold: 3 } } });
const composite = (id: string, feature: string) => ({
  id, position: at(),
  data: { type: 'composite', conditions: [{ op: '<', feature, threshold: 3 }, { op: 'or', conditions: [{ op: '>', feature, threshold: 9 }] }] },
});
const data = (id: string) => state().nodes.find((n) => n.id === id)!.data as any;

function open(nodes: any[], schema: any[]) {
  state().reset();
  useEditorStore.setState({ projectId: 'p' });
  state().initializeFromProject({
    id: 'p', name: 'P', description: null, version: 1, validation_errors: [],
    project_data: {
      type: 'ui-tree', formatVersion: 3, nodes, edges: [], subtrees: [], input_schema: schema, parameters: {},
      output: { dtypes: [['d', 'String']], type_defs: {}, data: [{ d: 'a' }], default: { d: 'x' } },
    },
  } as any);
  render(<FeaturesTab />);
  fireEvent.click(screen.getByText('Edit Features'));
}
const rename = (index: number, name: string) =>
  fireEvent.change(screen.getAllByPlaceholderText('Field name')[index], { target: { value: name } });

describe('FeaturesTab schema edits', () => {
  it('keeps a computed feature when an unrelated field is renamed', () => {
    open([cases('c', { type: 'computed', expression: 'a + b' })], [['a', 'Float64'], ['b', 'Float64']]);
    rename(1, 'b2');
    expect(data('c').feature).toEqual({ type: 'computed', expression: 'a + b' });
  });

  it('still blanks a cases node whose field is removed', () => {
    open([cases('c', 'a')], [['a', 'Float64'], ['b', 'Float64']]);
    fireEvent.click(screen.getAllByRole('button').find((b) => b.querySelector('.lucide-trash-2, .lucide-trash, .lucide-x'))!);
    expect(data('c').feature).toBe('');
  });
});
