import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';

vi.mock('@/api', () => ({ getProjectApiV1ProjectsProjectIdGet: vi.fn(), updateProjectApiV1ProjectsProjectIdPut: vi.fn() }));
vi.mock('@/hooks/use-toast', () => ({ toast: vi.fn(), useToast: () => ({ toast: vi.fn() }) }));
vi.mock('@/lib/background-token-refresh', () => ({ subscribeToStoreActivity: vi.fn() }));

import { useEditorStore } from '@/components/editor/useEditorStore';
import { NumericalTestNodeEditor } from '../node-editors/NumericalTestNodeEditor';

const state = () => useEditorStore.getState();
const threshold = () => (state().nodes.find((n) => n.id === 'u')!.data as any).condition.threshold;

function open(start: number) {
  state().reset();
  useEditorStore.setState({ projectId: 'p' });
  state().initializeFromProject({
    id: 'p', name: 'P', description: null, version: 1, validation_errors: [],
    project_data: {
      type: 'ui-tree', formatVersion: 3, edges: [], subtrees: [], input_schema: [['amount', 'Float64']], parameters: {},
      nodes: [{ id: 'u', position: { x: 0, y: 0 }, data: { type: 'unary', condition: { op: '<', feature: 'amount', threshold: start } } }],
      output: { dtypes: [['d', 'String']], type_defs: {}, data: [{ d: 'a' }], default: { d: 'x' } },
    },
  } as any);
  const Live = () => {
    const node = useEditorStore((s) => s.nodes.find((n) => n.id === 'u'))!;
    return <NumericalTestNodeEditor node={node as any} />;
  };
  render(<Live />);
  return screen.getByPlaceholderText('0.0 (supports inf, nan)') as HTMLInputElement;
}

describe('NumericalTestNodeEditor threshold', () => {
  it.each([[5, 'inf'], [0, 'inf'], [0, '-inf'], [5, 'nan']])('from %s, typing "%s" stores it and keeps showing it', (start, text) => {
    const box = open(start);
    fireEvent.change(box, { target: { value: text } });
    expect(threshold()).toBe(text);
    expect(box.value).toBe(text);
  });
});
