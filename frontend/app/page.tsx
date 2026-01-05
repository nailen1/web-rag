import Link from 'next/link'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'

export default function Home() {
  return (
    <main className="min-h-screen bg-background">
      <div className="container mx-auto py-16 px-4">
        {/* Hero Section */}
        <div className="text-center mb-16">
          <h1 className="text-5xl font-bold mb-6 bg-gradient-to-r from-blue-600 to-purple-600 bg-clip-text text-transparent">
            RAG Web Service
          </h1>
          <p className="text-xl text-muted-foreground max-w-3xl mx-auto mb-8">
            Enterprise-grade Retrieval-Augmented Generation system that combines document retrieval 
            with AI-powered response generation to deliver contextually relevant answers.
          </p>
          <div className="flex flex-col sm:flex-row gap-4 justify-center">
            <Link 
              href="/rag" 
              className="inline-flex items-center justify-center rounded-md bg-primary px-8 py-3 text-sm font-medium text-primary-foreground shadow transition-colors hover:bg-primary/90 focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              Start Chatting
            </Link>
            <Link 
              href="/architecture" 
              className="inline-flex items-center justify-center rounded-md border border-input bg-background px-8 py-3 text-sm font-medium shadow-sm transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              View Architecture
            </Link>
          </div>
        </div>

        {/* Features Grid */}
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-8 mb-16">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <div className="w-3 h-3 bg-blue-500 rounded-full"></div>
                Knowledge Base Q&A
              </CardTitle>
              <CardDescription>
                Query your knowledge base and receive AI-generated responses with source citations
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-2">
                <Badge variant="secondary">Semantic Search</Badge>
                <Badge variant="secondary">Source Citations</Badge>
                <Badge variant="secondary">Real-time Responses</Badge>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <div className="w-3 h-3 bg-green-500 rounded-full"></div>
                Document Processing
              </CardTitle>
              <CardDescription>
                Upload and process documents with automatic chunking and vectorization
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-2">
                <Badge variant="secondary">PDF, TXT, DOCX, MD</Badge>
                <Badge variant="secondary">Auto Chunking</Badge>
                <Badge variant="secondary">Vector Embeddings</Badge>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <div className="w-3 h-3 bg-purple-500 rounded-full"></div>
                Modern Interface
              </CardTitle>
              <CardDescription>
                Clean, responsive web interface with streaming responses and real-time updates
              </CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-2">
                <Badge variant="secondary">Streaming Chat</Badge>
                <Badge variant="secondary">Responsive Design</Badge>
                <Badge variant="secondary">Real-time Updates</Badge>
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Technology Stack */}
        <Card className="mb-16">
          <CardHeader>
            <CardTitle className="text-center">Built with Modern Technologies</CardTitle>
            <CardDescription className="text-center">
              Leveraging the latest in AI, web development, and cloud infrastructure
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-8 text-center">
              <div>
                <h4 className="font-semibold mb-2 text-blue-600">Frontend</h4>
                <div className="space-y-1 text-sm text-muted-foreground">
                  <div>Next.js 14</div>
                  <div>TypeScript</div>
                  <div>Tailwind CSS</div>
                </div>
              </div>
              <div>
                <h4 className="font-semibold mb-2 text-red-600">Backend</h4>
                <div className="space-y-1 text-sm text-muted-foreground">
                  <div>FastAPI</div>
                  <div>LangChain</div>
                  <div>Python 3.11+</div>
                </div>
              </div>
              <div>
                <h4 className="font-semibold mb-2 text-green-600">AI & ML</h4>
                <div className="space-y-1 text-sm text-muted-foreground">
                  <div>OpenAI GPT-4.1</div>
                  <div>Vector Embeddings</div>
                  <div>Semantic Search</div>
                </div>
              </div>
              <div>
                <h4 className="font-semibold mb-2 text-purple-600">Infrastructure</h4>
                <div className="space-y-1 text-sm text-muted-foreground">
                  <div>Docker</div>
                  <div>Qdrant</div>
                  <div>Redis</div>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Quick Start */}
        <Card>
          <CardHeader>
            <CardTitle className="text-center">Quick Start</CardTitle>
            <CardDescription className="text-center">
              Get started with the RAG Web Service in three simple steps
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid md:grid-cols-3 gap-8">
              <div className="text-center">
                <div className="w-12 h-12 bg-blue-100 dark:bg-blue-900 rounded-full flex items-center justify-center text-blue-600 dark:text-blue-400 font-bold text-lg mx-auto mb-4">1</div>
                <h4 className="font-semibold mb-2">Upload Documents</h4>
                <p className="text-sm text-muted-foreground">
                  Upload your documents (PDF, TXT, DOCX, MD) to build your knowledge base
                </p>
              </div>
              <div className="text-center">
                <div className="w-12 h-12 bg-green-100 dark:bg-green-900 rounded-full flex items-center justify-center text-green-600 dark:text-green-400 font-bold text-lg mx-auto mb-4">2</div>
                <h4 className="font-semibold mb-2">Ask Questions</h4>
                <p className="text-sm text-muted-foreground">
                  Use the chat interface to ask questions about your documents
                </p>
              </div>
              <div className="text-center">
                <div className="w-12 h-12 bg-purple-100 dark:bg-purple-900 rounded-full flex items-center justify-center text-purple-600 dark:text-purple-400 font-bold text-lg mx-auto mb-4">3</div>
                <h4 className="font-semibold mb-2">Get Answers</h4>
                <p className="text-sm text-muted-foreground">
                  Receive AI-generated responses with relevant source citations
                </p>
              </div>
            </div>
            <div className="text-center mt-8">
              <Link 
                href="/rag" 
                className="inline-flex items-center justify-center rounded-md bg-primary px-6 py-2 text-sm font-medium text-primary-foreground shadow transition-colors hover:bg-primary/90"
              >
                Try it Now →
              </Link>
            </div>
          </CardContent>
        </Card>
      </div>
    </main>
  )
}