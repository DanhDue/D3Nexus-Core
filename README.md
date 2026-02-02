# D3Nexus-Core

**AI Brain Backend** for the D3Nexus Voice Assistant Ecosystem.

A modular FastAPI backend providing wake-word model training, AI orchestration, and real-time audio processing capabilities.

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip or uv package manager

### Installation

```bash
# Clone the repository (if not already a submodule)
cd D3Nexus-Core

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
# Edit .env with your configuration
```

### Running the Server

```bash
# Development mode with auto-reload
rav run dev

# Or using uvicorn directly
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Or using Python directly
python main.py
```

### Available Scripts (rav)

Run `rav` to see all available commands:

| Command | Description |
|---------|-------------|
| `rav run dev` | Start dev server with auto-reload |
| `rav run lint` | Run ruff linter |
| `rav run format` | Format code with black |
| `rav run test` | Run pytest |
| `rav run docker-build` | Build Docker image |
| `rav run clean` | Clean up cache files |

### Docker

```bash
# Build image
docker build -t d3nexus-core .

# Run container
docker run -p 8000:8000 --env-file .env d3nexus-core
```

## 📚 API Documentation

Once running, access the interactive API docs:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## 🛠️ Project Structure

```
D3Nexus-Core/
├── main.py                 # Application entry point
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker build configuration
├── .env.example            # Environment variables template
├── src/
│   ├── api/
│   │   └── v1/
│   │       ├── router.py           # Main v1 router
│   │       └── endpoints/
│   │           ├── health.py       # Health check endpoint
│   │           ├── model_training.py  # Training endpoints
│   │           └── websocket.py    # WebSocket for audio
│   ├── core/
│   │   ├── config.py       # Application settings
│   │   └── security.py     # Authentication utilities
│   ├── models/
│   │   ├── schemas.py      # Pydantic schemas
│   │   └── database.py     # SQLAlchemy models
│   ├── services/
│   │   ├── ai_orchestrator.py  # Gemini API integration
│   │   └── audio_processor.py  # Audio feature extraction
│   ├── trainers/
│   │   └── wakeword_trainer.py # Wake-word model training
│   └── middlewares/
│       └── logging.py      # Request/response logging
└── README.md
```

## 🔌 API Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

### Start Model Training

```bash
curl -X POST http://localhost:8000/v1/model/train \
  -H "Content-Type: application/json" \
  -d '{"keyword": "hey_due", "epochs": 50}'
```

### Check Training Status

```bash
curl http://localhost:8000/v1/model/train/{job_id}
```

### WebSocket Audio Stream

Connect to `ws://localhost:8000/ws/audio` for real-time audio streaming.

## ⚙️ Configuration

Key environment variables (see `.env.example`):

| Variable | Description | Default |
|----------|-------------|---------|
| `APP_ENV` | Environment mode | `development` |
| `DEBUG` | Enable debug mode | `false` |
| `DATABASE_URL` | Database connection | `sqlite:///./d3nexus.db` |
| `REDIS_URL` | Redis connection | `redis://localhost:6379/0` |
| `GEMINI_API_KEY` | Google Gemini API key | - |
| `ALLOWED_ORIGINS` | CORS allowed origins | `http://localhost:3000` |

## 🧪 Testing

```bash
# Install dev dependencies
pip install pytest pytest-asyncio

# Run tests
pytest
```

## 📝 License

MIT License - See LICENSE file for details.
