import { Node } from './types';

/**
 * Helper to extract feature name from v3 Feature type (string | ComputedFeature)
 */
function getFeatureName(feature: any): string | null {
  if (typeof feature === 'string') return feature;
  if (feature && typeof feature === 'object' && 'expression' in feature) {
    return feature.expression;
  }
  return null;
}

/**
 * `schema` with every column the nodes read that it lacks appended, typed as decikit reads it: a string match makes
 * a String, an is_true/is_false a Boolean, anything else a Float64. A computed feature is not a column.
 */
export function withNodeFeatures(schema: [string, any][], nodes: Node[]): [string, any][] {
  const known = new Set(schema.map(([name]) => name));
  const found = new Map<string, string>();
  const read = (feature: unknown, op?: string) => {
    if (typeof feature !== 'string' || !feature || known.has(feature)) return;
    const dtype = op === 'string_match' ? 'String' : op === 'is_true' || op === 'is_false' ? 'Boolean' : 'Float64';
    if (!found.has(feature) || dtype !== 'Float64') found.set(feature, dtype);
  };
  const readCondition = (c: any) => (c?.conditions ? c.conditions.forEach(readCondition) : read(c?.feature, c?.op));
  for (const node of nodes) {
    const data: any = node.data;
    if (data.type === 'unary') read(data.condition?.feature, data.condition?.op);
    else if (data.type === 'cases') read(data.feature, data.op);
    else if (data.type === 'composite') data.conditions?.forEach(readCondition);
  }
  return found.size ? [...schema, ...found] : schema;
}

/** `nodes` with every plain-string feature they read (cases, unary and nested composite conditions) passed through `fn`. */
function mapFeatures(nodes: Node[], fn: (feature: string) => string): Node[] {
  const one = (feature: unknown) => (typeof feature === 'string' ? fn(feature) : feature);
  const condition = (c: any): any => (c?.conditions ? { ...c, conditions: c.conditions.map(condition) } : c && 'feature' in c ? { ...c, feature: one(c.feature) } : c);
  return nodes.map((node) => {
    const data: any = node.data;
    if (data.type === 'unary') return { ...node, data: { ...data, condition: condition(data.condition) } } as Node;
    if (data.type === 'cases') return { ...node, data: { ...data, feature: one(data.feature) } } as Node;
    if (data.type === 'composite') return { ...node, data: { ...data, conditions: data.conditions?.map(condition) } } as Node;
    return node;
  });
}

/**
 * Rename a feature across all nodes (v3). A computed feature is left alone.
 */
export function renameFeature(
  nodes: Node[],
  oldName: string,
  newName: string
): Node[] {
  return mapFeatures(nodes, (f) => (f === oldName ? newName : f));
}

/**
 * The nodes after the input schema changed from `oldSchema` to `newSchema`. Renaming one field (same position, a name
 * neither schema had) renames it in every node; afterwards a cases node whose plain feature is not a field is reset
 * to blank. A computed feature is kept.
 */
export function remapNodeFeatures(nodes: Node[], oldSchema: [string, any][], newSchema: [string, any][]): Node[] {
  const oldNames = oldSchema.map(([name]) => name);
  const newNames = newSchema.map(([name]) => name);
  const changed = newNames.flatMap((name, i) => (oldNames.length === newNames.length && name !== oldNames[i] ? [i] : []));
  let out = nodes;
  if (changed.length === 1) {
    const [from, to] = [oldNames[changed[0]], newNames[changed[0]]];
    if (from && !newNames.includes(from) && !oldNames.includes(to)) out = renameFeature(out, from, to);
  }
  return out.map((node) => {
    const data: any = node.data;
    return data.type === 'cases' && typeof data.feature === 'string' && data.feature && !newNames.includes(data.feature)
      ? ({ ...node, data: { ...data, feature: '' } } as Node)
      : node;
  });
}

/**
 * Get all nodes that use a specific feature (v3).
 */
export function getNodesUsingFeature(
  nodes: Node[],
  featureName: string
): Node[] {
  return nodes.filter(node => {
    if ('feature' in node.data) {
      const name = getFeatureName(node.data.feature);
      if (name === featureName) return true;
    }
    // For unary nodes, check condition.feature
    if (node.data.type === 'unary' && 'condition' in node.data) {
      const name = getFeatureName(node.data.condition.feature);
      if (name === featureName) return true;
    }
    return false;
  });
}

/**
 * Validate a feature name.
 * Returns error message if invalid, null if valid.
 */
export function validateFeatureName(name: string): string | null {
  if (!name.trim()) {
    return 'Feature name cannot be empty';
  }
  if (!/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(name)) {
    return 'Must be a valid identifier (letters, numbers, underscores, cannot start with number)';
  }
  return null;
}
