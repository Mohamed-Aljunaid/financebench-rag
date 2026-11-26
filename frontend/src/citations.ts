import type { Chunk } from './api'

/** A piece of answer text, or a citation of one or more pages. */
export type Segment = { text: string } | { labels: string[] }

/** Split an answer into text and citations, such as "[3M 2018 10K, p. 60; 3M 2018 10K, p. 61]".
 *
 * Only brackets whose every label belongs to a verified citation become citations, so other
 * text in brackets stays as it is.
 */
export function splitCitations(answer: string, labels: Set<string>): Segment[] {
  const segments: Segment[] = []
  let last = 0
  for (const match of answer.matchAll(/\[([^[\]]+)\]/g)) {
    const parts = match[1].split('; ')
    if (!parts.every((part) => labels.has(part))) continue
    if (match.index > last) segments.push({ text: answer.slice(last, match.index) })
    segments.push({ labels: parts })
    last = match.index + match[0].length
  }
  if (last < answer.length) segments.push({ text: answer.slice(last) })
  return segments
}

/** A retrieved page: its label and its chunks in order. */
export interface Page {
  label: string
  chunks: Chunk[]
}

/** Group chunks by page, keeping the order in which pages were retrieved. */
export function groupByPage(chunks: Chunk[]): Page[] {
  const pages = new Map<string, Page>()
  for (const chunk of chunks) {
    const page = pages.get(chunk.label) ?? { label: chunk.label, chunks: [] }
    page.chunks.push(chunk)
    pages.set(chunk.label, page)
  }
  return [...pages.values()]
}

/** Turn a label into a safe element ID. */
export function pageId(label: string): string {
  return 'page-' + label.replace(/[^A-Za-z0-9]+/g, '-')
}
