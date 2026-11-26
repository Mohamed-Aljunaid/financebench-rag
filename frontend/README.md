# Frontend

React + TypeScript app, built with Vite. It talks to the FastAPI backend at
`http://127.0.0.1:8000` (set `VITE_API_URL` in `frontend/.env.local` to change it).

```
npm install
npm run dev      # http://localhost:5173
npm run build
npm run lint
npm test         # Vitest
```

Start the backend first, from the project root: `uv run uvicorn api.main:app`.
