import { useEffect, useState, type FormEvent } from 'react'
import Answer from './Answer'
import { API_URL, ask, isApiUp, type AskResult, type Mode } from './api'

const MAX_LENGTH = 1000 // the API refuses longer questions

const MODES: { value: Mode; name: string; description: string }[] = [
  { value: 'baseline', name: 'Baseline', description: 'one search and one answer; fast, 1 Gemini request' },
  {
    value: 'agent',
    name: 'Agent',
    description: 'plans the search, looks again if evidence is missing, calculates in code; slower, 3–5 requests',
  },
]

export default function App() {
  const [apiUp, setApiUp] = useState<boolean | null>(null)
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<Mode>('baseline')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<AskResult | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    isApiUp().then(setApiUp)
  }, [])

  async function submit(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text || loading) return
    setLoading(true)
    setError('')
    setResult(null)
    try {
      setResult(await ask(text, mode))
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure))
    } finally {
      setLoading(false)
    }
  }

  return (
    <main>
      <h1>FinanceBench RAG Assistant</h1>
      <p>Ask about the annual and quarterly reports of 10 US companies. Every answer cites its pages.</p>
      {apiUp === false && (
        <p role="alert" className="error">
          The API at {API_URL} is not reachable. Start it with: uv run uvicorn api.main:app
        </p>
      )}

      <form onSubmit={submit}>
        <label htmlFor="question">Question</label>
        <textarea
          id="question"
          rows={3}
          maxLength={MAX_LENGTH}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            // Enter sends, Shift+Enter adds a line; not while an input method is composing.
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) submit(event)
          }}
          placeholder="What is the FY2018 capital expenditure amount for 3M?"
        />
        <fieldset disabled={loading}>
          <legend>Mode</legend>
          {MODES.map((option) => (
            <label key={option.value} className="mode">
              <input
                type="radio"
                name="mode"
                value={option.value}
                checked={mode === option.value}
                onChange={() => setMode(option.value)}
              />
              <strong>{option.name}</strong>: {option.description}
            </label>
          ))}
        </fieldset>
        <button type="submit" disabled={loading || !question.trim()}>
          {loading ? 'Answering…' : 'Ask'}
        </button>
      </form>

      <section aria-live="polite" aria-busy={loading}>
        {loading && (
          <p>
            Searching the filings and writing the answer. {mode === 'agent' ? 'The agent can take a minute or more.' : 'This can take up to a minute.'}
          </p>
        )}
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
        {result && <Answer result={result} />}
      </section>
    </main>
  )
}
