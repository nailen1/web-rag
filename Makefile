.PHONY: help dev build up down logs clean install test

# Default target
help:
	@echo "Available commands:"
	@echo "  dev      - Start development environment with hot reload"
	@echo "  build    - Build all Docker images"
	@echo "  up       - Start production environment"
	@echo "  down     - Stop all services"
	@echo "  logs     - Show logs from all services"
	@echo "  clean    - Clean up Docker resources"
	@echo "  install  - Install dependencies locally"
	@echo "  test     - Run tests"

# Development environment
dev:
	docker-compose -f docker-compose.dev.yml up --build

dev-d:
	docker-compose -f docker-compose.dev.yml up -d --build

# Production environment
build:
	docker-compose build

up:
	docker-compose up -d --build

# Stop services
down:
	docker-compose down
	docker-compose -f docker-compose.dev.yml down

# Show logs
logs:
	docker-compose logs -f

logs-backend:
	docker-compose logs -f backend

logs-frontend:
	docker-compose logs -f frontend

# Clean up
clean:
	docker-compose down -v
	docker-compose -f docker-compose.dev.yml down -v
	docker system prune -f

# Local development setup
install:
	cd backend && pip install -r requirements.txt
	cd frontend && npm install

# Run tests
test:
	cd backend && python -m pytest
	cd frontend && npm test

# Database operations
db-reset:
	docker-compose down -v qdrant redis
	docker-compose up -d qdrant redis