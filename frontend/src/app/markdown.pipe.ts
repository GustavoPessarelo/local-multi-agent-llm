import { Pipe, PipeTransform } from '@angular/core';
import { marked } from 'marked';
import { markdownText } from './markdown-text';

@Pipe({name: 'markdown', standalone: true, pure: true})
export class MarkdownPipe implements PipeTransform {
  transform(value: string | null | undefined): string {
    // Return a string, never bypass Angular's HTML/URL sanitization.
    return marked.parse(markdownText(value ?? ''), {async: false, gfm: true});
  }
}
