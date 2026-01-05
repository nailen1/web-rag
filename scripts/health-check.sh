#!/bin/bash

# Health Check Script for RAG Web Service

echo "🔍 Checking RAG Web Service health..."

# Check backend health
echo "Checking backend (http://localhost:8000/health)..."
if curl -f -s http://localhost:8000/health > /dev/null; then
    echo "✅ Backend is healthy"
else
    echo "❌ Backend is not responding"
fi

# Check frontend
echo "Checking frontend (http://localhost:3000)..."
if curl -f -s http://localhost:3000 > /dev/null; then
    echo "✅ Frontend is healthy"
else
    echo "❌ Frontend is not responding"
fi

# Check Qdrant
echo "Checking Qdrant (http://localhost:6333)..."
if curl -f -s http://localhost:6333 > /dev/null; then
    echo "✅ Qdrant is healthy"
else
    echo "❌ Qdrant is not responding"
fi

# Check Redis
echo "Checking Redis (localhost:6379)..."
if redis-cli -h localhost -p 6379 ping > /dev/null 2>&1; then
    echo "✅ Redis is healthy"
else
    echo "❌ Redis is not responding"
fi

echo "🏁 Health check completed!"