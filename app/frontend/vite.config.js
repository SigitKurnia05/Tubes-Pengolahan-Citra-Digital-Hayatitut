import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Konfigurasi dasar Vite untuk frontend React
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
});
