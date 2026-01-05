import { ChatInterface } from '@/components/chat-interface'

export default function RAGPage() {
  return (
    <main className="min-h-screen bg-background">
      <div className="container mx-auto py-8 px-4">
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold mb-4">RAG Chat Interface</h1>
          <p className="text-xl text-muted-foreground">
            Ask questions about your documents using AI-powered search
          </p>
        </div>
        
        <div className="h-[600px] border rounded-lg">
          <ChatInterface />
        </div>
      </div>
    </main>
  )
}