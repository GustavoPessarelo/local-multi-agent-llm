const assert = require('node:assert/strict');
const fs = require('node:fs');
const ts = require('typescript');
const vm = require('node:vm');
const source = fs.readFileSync('src/app/execution-tree.ts', 'utf8');
const compiled = ts.transpileModule(source, {compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022}}).outputText;
const sandbox = {exports: {}};
vm.runInNewContext(compiled, sandbox);
const {buildExecutionTree, mergeEvents} = sandbox.exports;
const e = (id, type, invocationId, parentInvocationId, extra = {}) => ({id, type, invocationId, parentInvocationId, at: '2026-12-09T12:00:00Z', ...extra});
const events = [
  e(1, 'agent_started', 'root-1', null, {agentId:'root', agentName:'Root', objective:'Task'}),
  e(2, 'assistant_response', 'root-1', null, {message:{role:'assistant',content:null,tool_calls:[{id:'call-1',function:{name:'call_agent',arguments:'{"agent_id":"analyst"}'}}]}}),
  e(3, 'agent_started', 'analyst-1', 'root-1', {agentId:'analyst', agentName:'Analyst', objective:'First task'}),
  e(4, 'agent_completed', 'analyst-1', 'root-1', {result:'Actual first answer',status:'completed',durationMs:100}),
  e(5, 'agent_resumed', 'root-1', null, {childInvocationId:'analyst-1',childStatus:'completed'}),
  e(6, 'agent_started', 'analyst-2', 'root-1', {agentId:'analyst', agentName:'Analyst', objective:'Revision'}),
  e(7, 'agent_started', 'reviewer-1', 'analyst-2', {agentId:'reviewer', agentName:'Reviewer'}),
  e(8, 'inference_metrics', 'reviewer-1', 'analyst-2', {metrics:{model:{precision:'bfloat16'}}}),
  e(9, 'agent_completed', 'reviewer-1', 'analyst-2', {result:'Actual review', status:'completed'}),
  e(10, 'agent_completed', 'analyst-2', 'root-1', {result:'Actual revision',status:'completed'}),
  e(11, 'agent_completed', 'root-1', null, {result:'Root synthesis',status:'completed'})
];
const roots = buildExecutionTree(events);
assert.equal(roots.length,1);
const children = roots[0].entries.filter(e => e.child).map(e => e.child);
assert.equal(children.length,2);
assert.notEqual(children[0].id, children[1].id);
assert.equal(children[0].task,'First task');
assert.equal(children[1].entries.find(e => e.child).child.precision,'bfloat16');
assert.equal(roots[0].status,'completed');
assert.equal(mergeEvents(events.slice(0,5), events.slice(3)).length,11);
assert.equal(buildExecutionTree(mergeEvents(events,events))[0].entries.length, roots[0].entries.length);
assert.equal(buildExecutionTree([{id:1,type:'agent_started',agentId:'legacy'}]).length,0);
console.log('Execution tree: nested/repeated invocations, returns, precision and reconnect deduplication passed.');
const markdownSource = fs.readFileSync('src/app/markdown-text.ts', 'utf8');
const markdownExports = {exports: {}};
vm.runInNewContext(ts.transpileModule(markdownSource, {compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}}).outputText, markdownExports);
const {markdownText} = markdownExports.exports;
assert.equal(markdownText('Answer\\n```python\\ndef f():\\n    return 410\\n```'), 'Answer\n```python\ndef f():\n    return 410\n```');
assert.equal(markdownText('```python\nprint("\\n")\n```'), '```python\nprint("\\n")\n```');
assert.equal(markdownText("Answer\\n```python\\nprint('\\n')\\n```"), "Answer\\n```python\\nprint('\\n')\\n```");
assert.equal(markdownText('A literal \\n in ordinary text.'), 'A literal \\n in ordinary text.');
console.log('Markdown: escaped fenced output and code literal preservation passed.');
