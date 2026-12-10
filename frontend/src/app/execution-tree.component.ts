import { CommonModule } from '@angular/common';
import { Component, Input, OnChanges } from '@angular/core';
import { RunEvent } from './api.service';
import { buildExecutionTree, Invocation } from './execution-tree';
import { MarkdownPipe } from './markdown.pipe';

@Component({selector: 'lap-execution-tree', standalone: true, imports: [CommonModule, MarkdownPipe],
  templateUrl: './execution-tree.component.html', styleUrl: './execution-tree.component.css'})
export class ExecutionTreeComponent implements OnChanges {
  @Input() events: RunEvent[] = [];
  @Input() status = '';
  roots: Invocation[] = [];
  collapsed = new Set<string>();
  ngOnChanges() {
    this.roots = buildExecutionTree(this.events);
    if (['failed', 'cancelled', 'awaiting_approval'].includes(this.status)) {
      const visit = (node: Invocation) => {
        if (node.status === 'running') node.status = this.status;
        node.entries.forEach(e => { if (e.child) visit(e.child); });
      };
      this.roots.forEach(visit);
    }
  }
  trackId(_: number, node: Invocation) { return node.id; }
  trackEntry(_: number, entry: {key: string}) { return entry.key; }
  toggle(node: Invocation, event: Event) {
    const details = event.target as HTMLDetailsElement;
    if (details.open) this.collapsed.delete(node.id); else this.collapsed.add(node.id);
  }
  text(value: unknown) { return typeof value === 'string' ? value : JSON.stringify(value, null, 2); }
  toolDuration(value: unknown) { return this.duration((value as {duration_ms?: number})?.duration_ms); }
  answer(event: RunEvent) { return typeof event.result === 'string' ? event.result : ''; }
  duration(ms?: number) { return ms === undefined ? '' : `${(ms / 1000).toFixed(2)} s`; }
}
