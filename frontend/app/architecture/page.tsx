import React from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'

export default function ArchitecturePage() {
  return (
    <div className="min-h-screen bg-background">
      <div className="container mx-auto py-8 px-4">
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold mb-4 bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
            RAG Web Service Architecture
          </h1>
          <p className="text-xl text-muted-foreground max-w-3xl mx-auto">
            Enterprise-grade Retrieval-Augmented Generation system built with modern cloud-native technologies
          </p>
        </div>

        <Card className="mb-12">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <div className="w-2 h-2 bg-blue-500 rounded-full"></div>
              System Architecture Overview
            </CardTitle>
            <CardDescription>
              High-level architecture showing the interaction between frontend, backend, and external services
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="bg-gradient-to-br from-slate-50 to-slate-100 dark:from-slate-900 dark:to-slate-800 p-8 rounded-lg">
              <div className="text-center text-lg font-semibold mb-4">RAG Web Service Architecture</div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <div className="bg-blue-100 dark:bg-blue-900 p-4 rounded-lg">
                  <h3 className="font-semibold text-blue-800 dark:text-blue-200 mb-2">Frontend Layer</h3>
                  <div className="space-y-1 text-sm">
                    <div>Next.js 14</div>
                    <div>React + TypeScript</div>
                    <div>Tailwind CSS</div>
                    <div>Vercel AI SDK</div>
                  </div>
                </div>
                <div className="bg-red-100 dark:bg-red-900 p-4 rounded-lg">
                  <h3 className="font-semibold text-red-800 dark:text-red-200 mb-2">Backend Layer</h3>
                  <div className="space-y-1 text-sm">
                    <div>FastAPI</div>
                    <div>LangChain</div>
                    <div>Python 3.11+</div>
                    <div>WebSocket</div>
                  </div>
                </div>
                <div className="bg-green-100 dark:bg-green-900 p-4 rounded-lg">
                  <h3 className="font-semibold text-green-800 dark:text-green-200 mb-2">Storage Layer</h3>
                  <div className="space-y-1 text-sm">
                    <div>Qdrant Vector DB</div>
                    <div>Redis Cache</div>
                    <div>File Storage</div>
                    <div>OpenAI API</div>
                  </div>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>

        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6 mb-12">
          <Card>
            <CardHeader>
              <CardTitle className="text-lg flex items-center gap-2">
                <div className="w-3 h-3 bg-blue-500 rounded-full"></div>
                Frontend
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              <Badge variant="secondary" className="mr-2 mb-2">Next.js 14</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">TypeScript</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Tailwind CSS</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">shadcn/ui</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Vercel AI SDK</Badge>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-lg flex items-center gap-2">
                <div className="w-3 h-3 bg-red-500 rounded-full"></div>
                Backend
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              <Badge variant="secondary" className="mr-2 mb-2">FastAPI</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Python 3.11+</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">LangChain</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Pydantic</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Uvicorn</Badge>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-lg flex items-center gap-2">
                <div className="w-3 h-3 bg-green-500 rounded-full"></div>
                Storage
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              <Badge variant="secondary" className="mr-2 mb-2">Qdrant</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Redis</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Vector DB</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Embeddings</Badge>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-lg flex items-center gap-2">
                <div className="w-3 h-3 bg-purple-500 rounded-full"></div>
                Infrastructure
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              <Badge variant="secondary" className="mr-2 mb-2">Docker</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Docker Compose</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">Prometheus</Badge>
              <Badge variant="secondary" className="mr-2 mb-2">OpenAI API</Badge>
            </CardContent>
          </Card>
        </div>

        <Card className="mb-12">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <div className="w-2 h-2 bg-purple-500 rounded-full"></div>
              RAG Pipeline Data Flow
            </CardTitle>
            <CardDescription>
              Step-by-step process of how documents are processed and queries are answered
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-6">
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-blue-100 dark:bg-blue-900 rounded-full flex items-center justify-center text-blue-600 dark:text-blue-400 font-semibold text-sm">1</div>
                <div>
                  <h4 className="font-semibold">Document Ingestion</h4>
                  <p className="text-sm text-muted-foreground">Users upload documents (PDF, TXT, DOCX, MD) through the web interface</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-green-100 dark:bg-green-900 rounded-full flex items-center justify-center text-green-600 dark:text-green-400 font-semibold text-sm">2</div>
                <div>
                  <h4 className="font-semibold">Text Processing & Chunking</h4>
                  <p className="text-sm text-muted-foreground">Documents are parsed, cleaned, and split into semantic chunks using LangChain</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-purple-100 dark:bg-purple-900 rounded-full flex items-center justify-center text-purple-600 dark:text-purple-400 font-semibold text-sm">3</div>
                <div>
                  <h4 className="font-semibold">Vector Embedding</h4>
                  <p className="text-sm text-muted-foreground">Text chunks are converted to 1536-dimensional vectors using OpenAI embeddings</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-orange-100 dark:bg-orange-900 rounded-full flex items-center justify-center text-orange-600 dark:text-orange-400 font-semibold text-sm">4</div>
                <div>
                  <h4 className="font-semibold">Vector Storage</h4>
                  <p className="text-sm text-muted-foreground">Embeddings are stored in Qdrant vector database with metadata for fast similarity search</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-red-100 dark:bg-red-900 rounded-full flex items-center justify-center text-red-600 dark:text-red-400 font-semibold text-sm">5</div>
                <div>
                  <h4 className="font-semibold">Query Processing</h4>
                  <p className="text-sm text-muted-foreground">User queries are embedded and used to search for relevant document chunks</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-cyan-100 dark:bg-cyan-900 rounded-full flex items-center justify-center text-cyan-600 dark:text-cyan-400 font-semibold text-sm">6</div>
                <div>
                  <h4 className="font-semibold">Context Retrieval</h4>
                  <p className="text-sm text-muted-foreground">Top-k most similar chunks are retrieved and ranked by relevance score</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-indigo-100 dark:bg-indigo-900 rounded-full flex items-center justify-center text-indigo-600 dark:text-indigo-400 font-semibold text-sm">7</div>
                <div>
                  <h4 className="font-semibold">Response Generation</h4>
                  <p className="text-sm text-muted-foreground">GPT-4.1-nano generates contextual responses using retrieved chunks as context</p>
                </div>
              </div>
              
              <div className="flex items-center gap-4">
                <div className="w-8 h-8 bg-pink-100 dark:bg-pink-900 rounded-full flex items-center justify-center text-pink-600 dark:text-pink-400 font-semibold text-sm">8</div>
                <div>
                  <h4 className="font-semibold">Streaming Response</h4>
                  <p className="text-sm text-muted-foreground">Responses are streamed in real-time to the frontend with source citations</p>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>

        <div className="grid md:grid-cols-2 gap-6 mb-12">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <div className="w-2 h-2 bg-green-500 rounded-full"></div>
                Performance Metrics
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex justify-between items-center">
                <span className="text-sm">Vector Search Response</span>
                <Badge variant="outline">~14ms</Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm">API Response Time</span>
                <Badge variant="outline">&lt; 200ms</Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm">Embedding Dimensions</span>
                <Badge variant="outline">1536D</Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm">Concurrent Users</span>
                <Badge variant="outline">100+</Badge>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <div className="w-2 h-2 bg-blue-500 rounded-full"></div>
                Security & Compliance
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex justify-between items-center">
                <span className="text-sm">Transport Security</span>
                <Badge variant="outline">HTTPS/TLS</Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm">Authentication</span>
                <Badge variant="outline">JWT</Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm">Data Encryption</span>
                <Badge variant="outline">At Rest</Badge>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-sm">API Security</span>
                <Badge variant="outline">Rate Limiting</Badge>
              </div>
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <div className="w-2 h-2 bg-orange-500 rounded-full"></div>
              Deployment Architecture
            </CardTitle>
            <CardDescription>
              Container-based deployment with Docker Compose orchestration
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid md:grid-cols-3 gap-6">
              <div className="space-y-4">
                <h4 className="font-semibold text-blue-600">Development Environment</h4>
                <div className="space-y-2 text-sm">
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-blue-400 rounded-full"></div>
                    <span>Hot reload enabled</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-blue-400 rounded-full"></div>
                    <span>Local file mounting</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-blue-400 rounded-full"></div>
                    <span>Debug logging</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-blue-400 rounded-full"></div>
                    <span>CORS enabled</span>
                  </div>
                </div>
              </div>
              
              <div className="space-y-4">
                <h4 className="font-semibold text-green-600">Production Environment</h4>
                <div className="space-y-2 text-sm">
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                    <span>Optimized builds</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                    <span>Security hardening</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                    <span>Health checks</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                    <span>Resource limits</span>
                  </div>
                </div>
              </div>
              
              <div className="space-y-4">
                <h4 className="font-semibold text-purple-600">Monitoring & Observability</h4>
                <div className="space-y-2 text-sm">
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-purple-400 rounded-full"></div>
                    <span>Prometheus metrics</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-purple-400 rounded-full"></div>
                    <span>Structured logging</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-purple-400 rounded-full"></div>
                    <span>Error tracking</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-2 h-2 bg-purple-400 rounded-full"></div>
                    <span>Performance alerts</span>
                  </div>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}