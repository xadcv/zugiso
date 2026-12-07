import { cp, mkdir } from 'node:fs/promises'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const runtimeFolders = ['Assets', 'ThirdParty', 'Widgets', 'Workers']
const source = new URL('./node_modules/cesium/Build/Cesium/', import.meta.url)

export default defineConfig({
  plugins: [
    react(),
    {
      name: 'cesium-runtime',
      configureServer(server) {
        server.middlewares.use('/cesium', (request, response, next) => {
          request.url = '/node_modules/cesium/Build/Cesium' + request.url
          next()
        })
      },
      async closeBundle() {
        const target = new URL('./dist/cesium/', import.meta.url)
        await mkdir(target, { recursive: true })
        await Promise.all(runtimeFolders.map(folder =>
          cp(new URL(folder, source), new URL(folder, target), { recursive: true })
        ))
      },
    },
  ],
  define: { CESIUM_BASE_URL: JSON.stringify('/cesium/') },
})
