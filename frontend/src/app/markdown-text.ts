/** Handle a conservatively detected extra JSON-string layer from local models. */
export function markdownText(value: string): string {
  if (value.includes('\n') || !value.includes('\\n```')) return value;
  const blocks = [...value.matchAll(/```[\w+-]*\\n([\s\S]*?)```/g)];
  // Never decode code string literals or ordinary backslash sequences. If the
  // formatting is ambiguous, display the model's original text unchanged.
  if (!blocks.length || blocks.some(block => /['"]/.test(block[1]))) return value;
  try {
    const decoded: unknown = JSON.parse('"' + value + '"');
    return typeof decoded === 'string' ? decoded : value;
  } catch { return value; }
}
