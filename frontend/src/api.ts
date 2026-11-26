// Address of the FastAPI backend; set VITE_API_URL in frontend/.env.local to change it.
export const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

/** Tell whether the backend answers its health check. */
export async function isApiUp(): Promise<boolean> {
  try {
    const response = await fetch(`${API_URL}/health`)
    return response.ok
  } catch {
    return false
  }
}
