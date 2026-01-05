#!/bin/bash

# Validation Script for RAG Web Service Setup

echo "🔍 Validating RAG Web Service setup..."

# Check if required files exist
echo "Checking required files..."

required_files=(
    "backend/main.py"
    "backend/config.py"
    "backend/requirements.txt"
    "backend/Dockerfile"
    "frontend/package.json"
    "frontend/next.config.js"
    "frontend/app/layout.tsx"
    "docker-compose.yml"
    "docker-compose.dev.yml"
    ".env.example"
    "README.md"
)

for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        echo "✅ $file exists"
    else
        echo "❌ $file is missing"
        exit 1
    fi
done

# Check Python configuration
echo "Checking backend configuration..."
cd backend
if python -c "from config import settings; print('✅ Backend configuration is valid')" 2>/dev/null; then
    echo "✅ Backend configuration loaded successfully"
else
    echo "❌ Backend configuration failed to load"
    echo "Make sure to create backend/.env file with required variables"
fi
cd ..

# Check Node.js configuration
echo "Checking frontend configuration..."
cd frontend
if node -e "const config = require('./next.config.js'); console.log('✅ Frontend configuration is valid')" 2>/dev/null; then
    echo "✅ Frontend configuration loaded successfully"
else
    echo "❌ Frontend configuration failed to load"
fi
cd ..

# Check Docker Compose configuration
echo "Checking Docker Compose configuration..."
if docker compose config --quiet 2>/dev/null; then
    echo "✅ Docker Compose configuration is valid"
else
    echo "❌ Docker Compose configuration is invalid"
fi

echo "🏁 Setup validation completed!"
echo ""
echo "Next steps:"
echo "1. Copy .env.example to .env and add your OpenAI API key"
echo "2. Run 'make dev' to start the development environment"
echo "3. Visit http://localhost:3000 for the frontend"