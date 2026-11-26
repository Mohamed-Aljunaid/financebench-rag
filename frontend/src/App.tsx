import { useEffect, useState } from 'react'
import { API_URL, isApiUp } from './api'

export default function App() {
  const [apiUp, setApiUp] = useState<boolean | null>(null)

  useEffect(() => {
    isApiUp().then(setApiUp)
  }, [])

  return (
    <main>
      <h1>FinanceBench RAG Assistant</h1>
      <p>Questions about company filings, answered with cited pages.</p>
      <p role="status">
        {apiUp === null && 'Checking the API…'}
        {apiUp === true && `API connected at ${API_URL}.`}
        {apiUp === false && `The API at ${API_URL} is not reachable. Start it with: uv run uvicorn api.main:app`}
      </p>
    </main>
  )
}
