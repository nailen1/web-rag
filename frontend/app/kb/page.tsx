'use client'

import { useState, useEffect } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'

interface DocumentChunk {
  id: string
  content: string
  embedding_preview: number[]
  source: string
  file_path: string
  created_at: string
  document_title: string
  chunk_index: number
  embedding_dimensions: number
  score?: number
}

interface PaginationInfo {
  current_page: number
  total_pages: number
  page_size: number
  total_items: number
}

interface KnowledgeBaseResponse {
  chunks: DocumentChunk[]
  pagination: PaginationInfo
  total_count: number
}

export default function KnowledgeBasePage() {
  const [data, setData] = useState<KnowledgeBaseResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [currentPage, setCurrentPage] = useState(1)
  const [searchTerm, setSearchTerm] = useState('')
  const [fullEmbedding, setFullEmbedding] = useState<{[key: string]: number[]} | null>(null)
  const [loadingEmbedding, setLoadingEmbedding] = useState<string | null>(null)

  const fetchFullEmbedding = async (chunkId: string) => {
    if (fullEmbedding && fullEmbedding[chunkId]) {
      return // Already loaded
    }
    
    try {
      setLoadingEmbedding(chunkId)
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/documents/knowledge-base/${chunkId}`)
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      
      const chunkData: DocumentChunk = await response.json()
      setFullEmbedding(prev => ({
        ...prev,
        [chunkId]: chunkData.embedding_preview // This will be the full embedding from the API
      }))
    } catch (err) {
      console.error('Error fetching full embedding:', err)
    } finally {
      setLoadingEmbedding(null)
    }
  }

  const fetchKnowledgeBase = async (page: number = 1, search: string = '') => {
    try {
      setLoading(true)
      const params = new URLSearchParams({
        page: page.toString(),
        page_size: '10'
      })
      
      if (search && search.trim()) {
        params.append('search', search.trim())
      }

      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/documents/knowledge-base?${params}`)
      
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      
      const result: KnowledgeBaseResponse = await response.json()
      setData(result)
      setError(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch knowledge base')
      console.error('Error fetching knowledge base:', err)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchKnowledgeBase(currentPage, searchTerm)
  }, [currentPage, searchTerm])

  const handleSearch = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const formData = new FormData(e.currentTarget)
    const search = formData.get('search') as string
    const trimmedSearch = search?.trim() || ''
    setSearchTerm(trimmedSearch)
    setCurrentPage(1)
  }

  const handleClearSearch = () => {
    setSearchTerm('')
    setCurrentPage(1)
    // Reset the form input
    const form = document.querySelector('form') as HTMLFormElement
    if (form) {
      form.reset()
    }
  }

  const truncateText = (text: string, maxLength: number = 200) => {
    if (text.length <= maxLength) return text
    return text.substring(0, maxLength) + '...'
  }

  const formatDate = (dateString: string) => {
    try {
      return new Date(dateString).toLocaleString()
    } catch {
      return dateString
    }
  }

  if (loading && !data) {
    return (
      <main className="min-h-screen bg-background">
        <div className="container mx-auto py-8 px-4">
          <div className="text-center">
            <h1 className="text-4xl font-bold mb-4">Knowledge Base</h1>
            <p className="text-xl text-muted-foreground mb-8">Loading...</p>
          </div>
        </div>
      </main>
    )
  }

  if (error) {
    return (
      <main className="min-h-screen bg-background">
        <div className="container mx-auto py-8 px-4">
          <div className="text-center">
            <h1 className="text-4xl font-bold mb-4">Knowledge Base</h1>
            <div className="text-red-500 mb-4">Error: {error}</div>
            <button 
              onClick={() => fetchKnowledgeBase(currentPage, searchTerm)}
              className="px-4 py-2 bg-primary text-primary-foreground rounded-md hover:bg-primary/90"
            >
              Retry
            </button>
          </div>
        </div>
      </main>
    )
  }

  return (
    <main className="min-h-screen bg-background">
      <div className="container mx-auto py-8 px-4">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold mb-4">Knowledge Base</h1>
          <p className="text-xl text-muted-foreground">
            Browse and search through your document chunks and embeddings
          </p>
        </div>

        {/* Search */}
        <Card className="mb-8">
          <CardHeader>
            <CardTitle>Semantic Search</CardTitle>
            <CardDescription>
              Search using natural language - find documents by meaning, not just keywords
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSearch} className="flex gap-4">
              <input
                name="search"
                type="text"
                placeholder="예: '통계청장의 경력', '야구 관련 내용', '테니스에 대한 언급'..."
                className="flex-1 px-3 py-2 border border-input bg-background rounded-md text-sm ring-offset-background placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
              />
              <button
                type="submit"
                disabled={loading}
                className="px-4 py-2 bg-primary text-primary-foreground rounded-md hover:bg-primary/90 text-sm font-medium disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {loading ? 'Searching...' : 'Vector Search'}
              </button>
              {searchTerm && (
                <button
                  type="button"
                  onClick={handleClearSearch}
                  className="px-4 py-2 border border-input bg-background rounded-md hover:bg-accent hover:text-accent-foreground text-sm font-medium"
                >
                  Clear
                </button>
              )}
            </form>
            {searchTerm && (
              <div className="mt-3 text-sm text-muted-foreground">
                Searching for: <span className="font-medium">"{searchTerm}"</span>
                {data && data.total_count > 0 && (
                  <span className="ml-2">
                    • Found {data.total_count} semantically similar results
                  </span>
                )}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Statistics */}
        {data && (
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
            <Card>
              <CardContent className="p-4">
                <div className="text-2xl font-bold">{data.total_count}</div>
                <div className="text-sm text-muted-foreground">Total Chunks</div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4">
                <div className="text-2xl font-bold">{data.pagination.current_page}</div>
                <div className="text-sm text-muted-foreground">Current Page</div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4">
                <div className="text-2xl font-bold">{data.pagination.total_pages}</div>
                <div className="text-sm text-muted-foreground">Total Pages</div>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="p-4">
                <div className="text-2xl font-bold">{data.chunks.length}</div>
                <div className="text-sm text-muted-foreground">This Page</div>
              </CardContent>
            </Card>
          </div>
        )}

        {/* Document Chunks */}
        <div className="space-y-6">
          {data?.chunks.map((chunk) => (
            <Card key={chunk.id}>
              <CardHeader>
                <div className="flex justify-between items-start">
                  <div>
                    <CardTitle className="text-lg">{chunk.document_title}</CardTitle>
                    <CardDescription>
                      Chunk {chunk.chunk_index + 1} • {formatDate(chunk.created_at)}
                      {chunk.score && (
                        <span className="ml-2">
                          • Similarity: {(chunk.score * 100).toFixed(1)}%
                        </span>
                      )}
                    </CardDescription>
                  </div>
                  <div className="flex gap-2">
                    <Badge variant="outline">{chunk.source}</Badge>
                    <Badge variant="secondary">{chunk.embedding_dimensions}D</Badge>
                    {chunk.score && (
                      <Badge variant={chunk.score > 0.8 ? "default" : chunk.score > 0.6 ? "secondary" : "outline"}>
                        {(chunk.score * 100).toFixed(0)}%
                      </Badge>
                    )}
                  </div>
                </div>
              </CardHeader>
              <CardContent>
                <div className="space-y-4">
                  {/* Content */}
                  <div>
                    <Dialog>
                      <DialogTrigger asChild>
                        <h4 className="font-semibold mb-2 cursor-pointer hover:text-primary transition-colors">
                          Content
                        </h4>
                      </DialogTrigger>
                      <DialogContent className="max-w-4xl max-h-[80vh] overflow-hidden">
                        <DialogHeader>
                          <DialogTitle>전체 문서 내용</DialogTitle>
                          <DialogDescription>
                            {chunk.document_title} - Chunk {chunk.chunk_index + 1}
                          </DialogDescription>
                        </DialogHeader>
                        <div className="mt-4 max-h-[60vh] overflow-y-auto">
                          <div className="p-4 bg-muted rounded-md text-sm whitespace-pre-wrap">
                            {chunk.content}
                          </div>
                        </div>
                      </DialogContent>
                    </Dialog>
                    <Dialog>
                      <DialogTrigger asChild>
                        <div className="p-3 bg-muted rounded-md text-sm cursor-pointer hover:bg-muted/80 transition-colors">
                          {truncateText(chunk.content)}
                        </div>
                      </DialogTrigger>
                      <DialogContent className="max-w-4xl max-h-[80vh] overflow-hidden">
                        <DialogHeader>
                          <DialogTitle>전체 문서 내용</DialogTitle>
                          <DialogDescription>
                            {chunk.document_title} - Chunk {chunk.chunk_index + 1}
                          </DialogDescription>
                        </DialogHeader>
                        <div className="mt-4 max-h-[60vh] overflow-y-auto">
                          <div className="p-4 bg-muted rounded-md text-sm whitespace-pre-wrap">
                            {chunk.content}
                          </div>
                        </div>
                      </DialogContent>
                    </Dialog>
                  </div>

                  {/* Metadata */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
                    <div>
                      <h4 className="font-semibold mb-1">File Path</h4>
                      <div className="text-muted-foreground font-mono text-xs">
                        {chunk.file_path || 'N/A'}
                      </div>
                    </div>
                    <div>
                      <h4 className="font-semibold mb-1">Document ID</h4>
                      <div className="text-muted-foreground font-mono text-xs">
                        {chunk.id}
                      </div>
                    </div>
                  </div>

                  {/* Embedding */}
                  <div>
                    <Dialog>
                      <DialogTrigger asChild>
                        <h4 className="font-semibold mb-2 cursor-pointer hover:text-primary transition-colors">
                          Embedding ({chunk.embedding_dimensions}D)
                        </h4>
                      </DialogTrigger>
                      <DialogContent className="max-w-6xl max-h-[80vh] overflow-hidden">
                        <DialogHeader>
                          <DialogTitle>전체 임베딩 벡터</DialogTitle>
                          <DialogDescription>
                            {chunk.document_title} - {chunk.embedding_dimensions}차원 벡터
                          </DialogDescription>
                        </DialogHeader>
                        <div className="mt-4 max-h-[60vh] overflow-y-auto">
                          <div className="p-4 bg-muted rounded-md">
                            {loadingEmbedding === chunk.id ? (
                              <div className="text-center py-8">
                                <div className="text-sm text-muted-foreground">전체 임베딩을 로딩 중...</div>
                              </div>
                            ) : (
                              <div className="grid grid-cols-8 gap-2 text-xs font-mono">
                                {(fullEmbedding?.[chunk.id] || chunk.embedding_preview).map((value, index) => (
                                  <div key={index} className="p-2 bg-background rounded text-center">
                                    <div>{value.toFixed(6)}</div>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        </div>
                      </DialogContent>
                    </Dialog>
                    <Dialog>
                      <DialogTrigger asChild>
                        <div 
                          className="p-3 bg-muted rounded-md cursor-pointer hover:bg-muted/80 transition-colors" 
                          onClick={() => fetchFullEmbedding(chunk.id)}
                        >
                          <div className="flex flex-wrap gap-1">
                            {chunk.embedding_preview.map((value, index) => (
                              <span
                                key={index}
                                className="px-2 py-1 bg-background rounded text-xs font-mono"
                              >
                                {value.toFixed(4)}
                              </span>
                            ))}
                            {chunk.embedding_dimensions > 10 && (
                              <span className="px-2 py-1 text-muted-foreground text-xs">
                                ... +{chunk.embedding_dimensions - 10} more
                              </span>
                            )}
                          </div>
                        </div>
                      </DialogTrigger>
                      <DialogContent className="max-w-6xl max-h-[80vh] overflow-hidden">
                        <DialogHeader>
                          <DialogTitle>전체 임베딩 벡터</DialogTitle>
                          <DialogDescription>
                            {chunk.document_title} - {chunk.embedding_dimensions}차원 벡터
                          </DialogDescription>
                        </DialogHeader>
                        <div className="mt-4 max-h-[60vh] overflow-y-auto">
                          <div className="p-4 bg-muted rounded-md">
                            {loadingEmbedding === chunk.id ? (
                              <div className="text-center py-8">
                                <div className="text-sm text-muted-foreground">전체 임베딩을 로딩 중...</div>
                              </div>
                            ) : (
                              <div className="grid grid-cols-8 gap-2 text-xs font-mono">
                                {(fullEmbedding?.[chunk.id] || chunk.embedding_preview).map((value, index) => (
                                  <div key={index} className="p-2 bg-background rounded text-center">
                                    <div>{value.toFixed(6)}</div>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        </div>
                      </DialogContent>
                    </Dialog>
                  </div>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>

        {/* Pagination */}
        {data && data.pagination.total_pages > 1 && (
          <div className="flex justify-center items-center gap-4 mt-8">
            <button
              onClick={() => setCurrentPage(Math.max(1, currentPage - 1))}
              disabled={currentPage === 1 || loading}
              className="px-4 py-2 border border-input bg-background rounded-md hover:bg-accent hover:text-accent-foreground disabled:opacity-50 disabled:cursor-not-allowed text-sm font-medium"
            >
              Previous
            </button>
            
            <span className="text-sm text-muted-foreground">
              Page {data.pagination.current_page} of {data.pagination.total_pages}
            </span>
            
            <button
              onClick={() => setCurrentPage(Math.min(data.pagination.total_pages, currentPage + 1))}
              disabled={currentPage === data.pagination.total_pages || loading}
              className="px-4 py-2 border border-input bg-background rounded-md hover:bg-accent hover:text-accent-foreground disabled:opacity-50 disabled:cursor-not-allowed text-sm font-medium"
            >
              Next
            </button>
          </div>
        )}

        {/* Empty State */}
        {data && data.chunks.length === 0 && (
          <Card>
            <CardContent className="p-8 text-center">
              <div className="text-muted-foreground mb-4">
                {searchTerm ? 'No chunks found matching your search.' : 'No document chunks found.'}
              </div>
              {searchTerm ? (
                <button
                  onClick={handleClearSearch}
                  className="px-4 py-2 bg-primary text-primary-foreground rounded-md hover:bg-primary/90 text-sm font-medium"
                >
                  Clear Search
                </button>
              ) : (
                <div className="text-sm text-muted-foreground">
                  Upload some documents to get started.
                </div>
              )}
            </CardContent>
          </Card>
        )}
      </div>
    </main>
  )
}