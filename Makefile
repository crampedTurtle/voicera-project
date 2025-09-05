# Multimodal Transformer Demo Makefile

.PHONY: help install run test lint fmt clean docker-build docker-run docker-stop data-dirs

# Default target
help:
	@echo "Available targets:"
	@echo "  install      - Install Python dependencies"
	@echo "  run          - Run the application locally"
	@echo "  test         - Run tests"
	@echo "  lint         - Run linting"
	@echo "  fmt          - Format code"
	@echo "  clean        - Clean up temporary files"
	@echo "  docker-build - Build Docker image"
	@echo "  docker-run   - Run with Docker Compose"
	@echo "  docker-stop  - Stop Docker containers"
	@echo "  data-dirs    - Create data directories"

# Install dependencies
install:
	pip install -r requirements.txt

# Run locally
run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Run tests
test:
	pytest tests/ -v

# Run linting
lint:
	@echo "Running linting..."
	@if command -v ruff >/dev/null 2>&1; then \
		ruff check app/ tests/; \
	else \
		echo "ruff not installed, skipping linting"; \
	fi

# Format code
fmt:
	@echo "Formatting code..."
	@if command -v black >/dev/null 2>&1; then \
		black app/ tests/; \
	else \
		echo "black not installed, skipping formatting"; \
	fi
	@if command -v ruff >/dev/null 2>&1; then \
		ruff check --fix app/ tests/; \
	else \
		echo "ruff not installed, skipping auto-fix"; \
	fi

# Clean up
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/

# Create data directories
data-dirs:
	mkdir -p data/uploads data/meta data/labels data/gold
	@echo "Data directories created"

# Docker commands
docker-build:
	docker build -t multimodal-transformer-demo .

docker-run:
	docker-compose up -d

docker-run-dev:
	docker-compose --profile dev up -d multimodal-demo-dev

docker-stop:
	docker-compose down

docker-logs:
	docker-compose logs -f

# Development setup
dev-setup: install data-dirs
	@echo "Development environment setup complete"
	@echo "Run 'make run' to start the development server"

# Production setup
prod-setup: docker-build data-dirs
	@echo "Production environment setup complete"
	@echo "Run 'make docker-run' to start with Docker"

# Full test suite
test-full: lint test
	@echo "Full test suite completed"

# Quick start
quick-start: data-dirs
	@echo "Starting multimodal transformer demo..."
	@echo "Visit http://localhost:8000 after the server starts"
	$(MAKE) run
