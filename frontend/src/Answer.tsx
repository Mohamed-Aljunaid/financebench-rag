import { useEffect, useState } from 'react'
import type { AskResult } from './api'
import { groupByPage, pageId, splitCitations } from './citations'

/** The answer with clickable citations, its sources, and every retrieved page. */
export default function Answer({ result }: { result: AskResult }) {
  const cited = new Set(result.citations.map((c) => c.label))
  const pages = groupByPage(result.chunks)
  const [open, setOpen] = useState<Set<string>>(new Set())
  const [shown, setShown] = useState('') // the page last opened from a citation
  const [clicks, setClicks] = useState(0) // so a second click on the same citation scrolls again

  useEffect(() => {
    if (shown) document.getElementById(pageId(shown))?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [shown, clicks])

  function show(label: string) {
    setOpen((before) => new Set(before).add(label))
    setShown(label)
    setClicks((n) => n + 1)
  }

  function toggle(label: string, isOpen: boolean) {
    setOpen((before) => {
      const after = new Set(before)
      if (isOpen) after.add(label)
      else after.delete(label)
      return after
    })
  }

  return (
    <article>
      <h2>
        Answer <span className="note">({result.mode})</span>
      </h2>
      <p className="answer">
        {splitCitations(result.answer, cited).map((segment, i) =>
          'text' in segment ? (
            <span key={i}>{segment.text}</span>
          ) : (
            <span key={i} className="citation">
              [
              {segment.labels.map((label, j) => (
                <span key={label}>
                  {j > 0 && '; '}
                  <button type="button" className="link" onClick={() => show(label)}>
                    {label}
                  </button>
                </span>
              ))}
              ]
            </span>
          ),
        )}
      </p>

      {cited.size > 0 && (
        <>
          <h3>Sources</h3>
          <ul>
            {[...cited].map((label) => (
              <li key={label}>
                <button type="button" className="link" onClick={() => show(label)}>
                  {label}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
      {result.dropped.length > 0 && (
        <p className="note">
          {result.dropped.length} citation(s) to pages that were not retrieved were removed from the answer.
        </p>
      )}

      <h3>Retrieved pages ({pages.length})</h3>
      <p className="note">What the model was given. Pages cited in the answer are marked.</p>
      {pages.map((page) => (
        <details
          key={page.label}
          id={pageId(page.label)}
          className={page.label === shown ? 'page shown' : 'page'}
          open={open.has(page.label)}
          onToggle={(event) => toggle(page.label, event.currentTarget.open)}
        >
          <summary>
            {page.label}
            {cited.has(page.label) && <strong> · cited</strong>}
          </summary>
          {page.chunks.map((chunk) => (
            <pre key={chunk.chunk_id}>{chunk.text}</pre>
          ))}
        </details>
      ))}
    </article>
  )
}
