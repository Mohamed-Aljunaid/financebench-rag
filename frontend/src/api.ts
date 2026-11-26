// Address of the FastAPI backend; set VITE_API_URL in frontend/.env.local to change it.
export const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

export type Mode = 'baseline' | 'agent'

export interface Chunk {
  chunk_id: string
  company: string
  fiscal_year: number
  doc_type: string
  doc_name: string
  page: number
  label: string
  text: string
}

export interface AskResult {
  answer: string
  mode: Mode
  citations: Chunk[]
  dropped: string[]
  chunks: Chunk[]
}

/** Tell whether the backend answers its health check. */
export async function isApiUp(): Promise<boolean> {
  try {
    const response = await fetch(`${API_URL}/health`)
    return response.ok
  } catch {
    return false
  }
}

/** Ask a question. Throws an Error with a readable message if it fails. */
export async function ask(question: string, mode: Mode): Promise<AskResult> {
  let response: Response
  try {
    response = await fetch(`${API_URL}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, mode }),
    })
  } catch {
    throw new Error(`The API at ${API_URL} is not reachable.`)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    // FastAPI sends a string for our errors and a list for invalid requests.
    const detail = typeof body?.detail === 'string' ? body.detail : 'The request was not accepted.'
    throw new Error(detail)
  }
  return response.json()
}
