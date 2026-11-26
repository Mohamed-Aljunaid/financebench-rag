import { describe, expect, it } from 'vitest'
import type { Chunk } from './api'
import { groupByPage, pageId, splitCitations } from './citations'

const LABELS = new Set(['3M 2018 10K, p. 60', '3M 2018 10K, p. 61'])

describe('splitCitations', () => {
  it('turns verified citations into segments and keeps the text around them', () => {
    expect(
      splitCitations('Capex was $1,577 [3M 2018 10K, p. 60]. Up [3M 2018 10K, p. 60; 3M 2018 10K, p. 61]', LABELS),
    ).toEqual([
      { text: 'Capex was $1,577 ' },
      { labels: ['3M 2018 10K, p. 60'] },
      { text: '. Up ' },
      { labels: ['3M 2018 10K, p. 60', '3M 2018 10K, p. 61'] },
    ])
  })

  it('leaves other brackets as text', () => {
    expect(splitCitations('It [the firm] grew [1] [3M 2018 10K, p. 99].', LABELS)).toEqual([
      { text: 'It [the firm] grew [1] [3M 2018 10K, p. 99].' },
    ])
  })

  it('handles a citation alone, and an empty answer', () => {
    expect(splitCitations('[3M 2018 10K, p. 61]', LABELS)).toEqual([{ labels: ['3M 2018 10K, p. 61'] }])
    expect(splitCitations('', LABELS)).toEqual([])
  })
})

function chunk(id: string, label: string): Chunk {
  return { chunk_id: id, label, company: '3M', fiscal_year: 2018, doc_type: '10k', doc_name: 'A', page: 1, text: id }
}

describe('groupByPage', () => {
  it('keeps the order of retrieval and the pieces of each page', () => {
    const pages = groupByPage([chunk('a1', 'A'), chunk('b1', 'B'), chunk('a2', 'A')])
    expect(pages.map((page) => [page.label, page.chunks.map((c) => c.chunk_id)])).toEqual([
      ['A', ['a1', 'a2']],
      ['B', ['b1']],
    ])
  })
})

describe('pageId', () => {
  it('makes a safe and readable element ID', () => {
    expect(pageId('Johnson & Johnson 2023 8K, p. 4')).toBe('page-Johnson-Johnson-2023-8K-p-4')
  })
})
