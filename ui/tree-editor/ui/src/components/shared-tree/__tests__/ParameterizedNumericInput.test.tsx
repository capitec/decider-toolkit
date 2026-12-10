import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { ParameterizedNumericInput } from '../ParameterizedNumericInput';

function typed(text: string, allowEmpty: boolean) {
  const onChange = vi.fn();
  render(
    <ParameterizedNumericInput value={5} allowEmpty={allowEmpty} allowInfinity allowNaN showLabel={false} onChange={onChange} />
  );
  fireEvent.change(screen.getByRole('textbox'), { target: { value: text } });
  return onChange.mock.lastCall?.[0];
}

describe('ParameterizedNumericInput special values', () => {
  it.each(['inf', '-inf', 'nan'])('a threshold keeps "%s"', (text) => {
    expect(typed(text, false)).toBe(text);
  });

  it.each(['inf', '-inf', 'nan'])('a range bound keeps "%s"', (text) => {
    expect(typed(text, true)).toBe(text);
  });

  it('a range bound still opens when emptied', () => {
    expect(typed('', true)).toBeNull();
  });

  it('shows a stored special value', () => {
    render(<ParameterizedNumericInput value={'-inf' as any} allowInfinity showLabel={false} onChange={() => {}} />);
    expect((screen.getByRole('textbox') as HTMLInputElement).value).toBe('-inf');
  });
});
