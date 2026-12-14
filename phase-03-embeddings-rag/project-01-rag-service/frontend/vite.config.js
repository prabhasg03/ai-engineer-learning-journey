import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The production build is served by FastAPI from ../static, so the app and the API
// share an origin. The dev server proxies /v1 to the local API instead.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/v1': 'http://127.0.0.1:8000',
    },
  },
  build: {
    outDir: '../static',
    emptyOutDir: true,
  },
})
