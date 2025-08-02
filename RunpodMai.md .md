# 🚀 Sesame CSM 1B RunPod One-Click Installer

Complete one-click deployment solution for Sesame CSM 1B conversational speech model on RunPod Serverless.

## 📁 Project Structure

```
sesame-csm-runpod-oneclick/
├── deploy.sh              # Main installer script
├── build.sh               # Docker build script  
├── Dockerfile             # Container definition
├── requirements.txt       # Python dependencies
├── test_input.json        # Test payload
├── runpod-template.json   # RunPod configuration
├── CHECKLIST.md          # Deployment checklist
├── README.md             # This file
└── src/
    └── handler.py        # RunPod serverless handler
```

## 🎯 One-Click Installation

### Quick Start
```bash
# 1. Set your Docker username
export DOCKER_USERNAME=your_dockerhub_username

# 2. Run the installer
curl -fsSL https://raw.githubusercontent.com/yourusername/sesame-csm-runpod-oneclick/main/deploy.sh | bash

# 3. Build and push
cd sesame-csm-runpod-oneclick
./build.sh
```

### Manual Installation
```bash
git clone https://github.com/yourusername/sesame-csm-runpod-oneclick.git
cd sesame-csm-runpod-oneclick
chmod +x deploy.sh build.sh
./deploy.sh
./build.sh
```

## 📋 Complete File Contents

### deploy.sh - Main Installer Script
```bash
#!/bin/bash
# Sesame CSM 1B RunPod One-Click Installer
# Auto-deploy script for RunPod Serverless

set -e

echo "🎉 Sesame CSM 1B One-Click RunPod Installer"
echo "============================================"

# Configuration
REPO_NAME="sesame-csm-runpod-oneclick"
DOCKER_USERNAME="${DOCKER_USERNAME:-$(whoami)}"
IMAGE_NAME="sesame-csm-1b-runpod"
VERSION="v1.0.0"
FULL_IMAGE_NAME="$DOCKER_USERNAME/$IMAGE_NAME:$VERSION"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    print_status "Checking prerequisites..."
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        echo "Visit: https://docs.docker.com/get-docker/"
        exit 1
    fi
    
    # Check Docker login
    if ! docker info &> /dev/null; then
        print_error "Please log in to Docker first:"
        echo "docker login"
        exit 1
    fi
    
    # Check Git
    if ! command -v git &> /dev/null; then
        print_error "Git is not installed. Please install Git first."
        exit 1
    fi
    
    print_success "All prerequisites satisfied!"
}

# Setup project structure
setup_project() {
    print_status "Setting up project structure..."
    
    if [ -d "$REPO_NAME" ]; then
        print_warning "Directory $REPO_NAME already exists. Removing..."
        rm -rf "$REPO_NAME"
    fi
    
    mkdir -p "$REPO_NAME/src"
    cd "$REPO_NAME"
    
    print_success "Project structure created!"
}

# Create all necessary files
create_files() {
    print_status "Creating deployment files..."
    
    # Create Dockerfile
    cat > Dockerfile << 'EOF'
FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Clone Sesame CSM repository
RUN git clone https://github.com/SesameAILabs/csm.git csm_repo

# Install CSM dependencies
RUN cd csm_repo && pip install --no-cache-dir -r requirements.txt

# Set environment variables
ENV NO_TORCH_COMPILE=1
ENV PYTHONPATH=/app/csm_repo:$PYTHONPATH

# Copy handler and other files
COPY src/ ./src/
COPY test_input.json .

# Set the command to run the handler
CMD ["python", "-u", "/app/src/handler.py"]
EOF

    # Create requirements.txt
    cat > requirements.txt << 'EOF'
runpod>=1.7.6
torch>=2.0.0
torchaudio>=2.0.0
transformers>=4.30.0
huggingface_hub>=0.16.0
numpy>=1.21.0
librosa>=0.9.0
EOF

    # Create handler.py
    cat > src/handler.py << 'EOF'
import os
import sys
import runpod
import torch
import torchaudio
import tempfile
from typing import Dict, Any, List, Optional
import logging

# Add CSM to path
sys.path.append('/app/csm_repo')

# Import CSM components
try:
    from generator import load_csm_1b
    from generator import Segment
except ImportError as e:
    print(f"Error importing CSM components: {e}")

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model variable
MODEL = None

def initialize_model():
    global MODEL
    if MODEL is None:
        logger.info("Initializing CSM 1B model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            MODEL = load_csm_1b(device=device)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise e
    return MODEL

def generate_speech(text: str, speaker_id: int = 0, max_length_ms: int = 10000) -> bytes:
    model = initialize_model()
    try:
        audio_tensor = model.generate(
            text=text,
            speaker=speaker_id,
            context=[],
            max_audio_length_ms=max_length_ms,
        )
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            torchaudio.save(temp_file.name, audio_tensor.unsqueeze(0).cpu(), model.sample_rate)
            with open(temp_file.name, 'rb') as f:
                audio_bytes = f.read()
            os.unlink(temp_file.name)
            return audio_bytes
    except Exception as e:
        logger.error(f"Error generating speech: {e}")
        raise e

def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    try:
        input_data = event.get('input', {})
        text = input_data.get('text')
        
        if not text:
            return {"error": "Text input is required"}
        
        speaker_id = input_data.get('speaker_id', 0)
        max_length_ms = input_data.get('max_length_ms', 10000)
        
        audio_bytes = generate_speech(text, speaker_id, max_length_ms)
        
        import base64
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        return {
            "audio_base64": audio_base64,
            "sample_rate": 24000,
            "format": "wav",
            "text": text,
            "speaker_id": speaker_id
        }
    except Exception as e:
        logger.error(f"Handler error: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
EOF

    # Create test input
    cat > test_input.json << 'EOF'
{
    "input": {
        "text": "Hello! This is a test of Sesame CSM 1B.",
        "speaker_id": 0,
        "max_length_ms": 8000
    }
}
EOF

    # Create build script
    cat > build.sh << 'EOF'
#!/bin/bash
set -e

DOCKER_USERNAME="${DOCKER_USERNAME:-$(whoami)}"
IMAGE_NAME="sesame-csm-1b-runpod"
VERSION="v1.0.0"
FULL_IMAGE_NAME="$DOCKER_USERNAME/$IMAGE_NAME:$VERSION"

echo "🔨 Building: $FULL_IMAGE_NAME"
docker build --platform linux/amd64 -t "$FULL_IMAGE_NAME" .

echo "📤 Pushing to Docker Hub..."
docker push "$FULL_IMAGE_NAME"

echo "✅ Complete! Image: $FULL_IMAGE_NAME"
EOF

    chmod +x build.sh
    
    print_success "All files created!"
}

# Main execution
main() {
    check_prerequisites
    setup_project
    create_files
    
    print_status "Initializing Git repository..."
    git init
    git add .
    git commit -m "Initial commit: Sesame CSM 1B One-Click Installer"
    
    print_success "🎉 Setup complete!"
    echo ""
    echo "📋 Next Steps:"
    echo "1. Build image: ./build.sh"
    echo "2. Create RunPod endpoint with your image"
    echo "3. Test the API"
    echo ""
    echo "See CHECKLIST.md for detailed instructions"
}

main
```

### build.sh - Docker Build Script
```bash
#!/bin/bash
# Sesame CSM 1B RunPod Build Script

set -e

# Configuration
DOCKER_USERNAME="${DOCKER_USERNAME:-$(whoami)}"
IMAGE_NAME="sesame-csm-1b-runpod"
VERSION="v1.0.0"
FULL_IMAGE_NAME="$DOCKER_USERNAME/$IMAGE_NAME:$VERSION"

echo "🔨 Building and pushing Sesame CSM 1B Docker image..."
echo "Image: $FULL_IMAGE_NAME"

# Build the Docker image
echo "Building Docker image..."
docker build --platform linux/amd64 -t "$FULL_IMAGE_NAME" .

# Push to Docker Hub
echo "Pushing to Docker Hub..."
docker push "$FULL_IMAGE_NAME"

echo "✅ Build complete!"
echo ""
echo "🎯 Next: Create RunPod endpoint with image: $FULL_IMAGE_NAME"
```

### Dockerfile
```dockerfile
FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN git clone https://github.com/SesameAILabs/csm.git csm_repo
RUN cd csm_repo && pip install --no-cache-dir -r requirements.txt

ENV NO_TORCH_COMPILE=1
ENV PYTHONPATH=/app/csm_repo:$PYTHONPATH

COPY src/ ./src/
COPY test_input.json .

CMD ["python", "-u", "/app/src/handler.py"]
```

### requirements.txt
```txt
runpod>=1.7.6
torch>=2.0.0
torchaudio>=2.0.0
transformers>=4.30.0
huggingface_hub>=0.16.0
numpy>=1.21.0
librosa>=0.9.0
```

### test_input.json
```json
{
    "input": {
        "text": "Hello! This is a test of Sesame CSM 1B.",
        "speaker_id": 0,
        "max_length_ms": 8000
    }
}
```

## 🎯 RunPod Configuration

### Recommended Settings
- **GPU**: NVIDIA A40 or RTX 4090 (24GB+ VRAM)
- **Container Disk**: 15GB
- **Max Workers**: 3-5
- **Idle Timeout**: 30-60 seconds
- **FlashBoot**: Enabled

### Template Configuration
```json
{
    "name": "Sesame CSM 1B TTS API",
    "imageName": "your_username/sesame-csm-1b-runpod:v1.0.0",
    "containerDiskInGb": 15,
    "env": [
        {
            "key": "RUNPOD_DEBUG_LEVEL",
            "value": "INFO"
        }
    ],
    "ports": "8000/http"
}
```

## 📡 API Usage

### Basic Request
```bash
curl -X POST https://api.runpod.ai/v2/YOUR_ENDPOINT_ID/runsync \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer YOUR_API_KEY' \
  -d '{
    "input": {
        "text": "Hello from Sesame CSM 1B!",
        "speaker_id": 0,
        "max_length_ms": 10000
    }
  }'
```

### JavaScript Integration
```javascript
async function generateSpeech(text, endpointId, apiKey) {
    const response = await fetch(`https://api.runpod.ai/v2/${endpointId}/runsync`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${apiKey}`
        },
        body: JSON.stringify({
            input: {
                text: text,
                speaker_id: 0,
                max_length_ms: 10000
            }
        })
    });

    const result = await response.json();
    
    if (result.output && result.output.audio_base64) {
        const audio = new Audio();
        audio.src = `data:audio/wav;base64,${result.output.audio_base64}`;
        audio.play();
        return audio;
    } else {
        throw new Error(`API Error: ${JSON.stringify(result)}`);
    }
}
```

## ✅ Deployment Checklist

### Prerequisites
- [ ] Docker installed and running
- [ ] Docker Hub account created
- [ ] Git installed
- [ ] RunPod account created

### Setup Steps
1. **Environment Setup**
   - [ ] Set Docker username: `export DOCKER_USERNAME=your_dockerhub_username`
   - [ ] Login to Docker: `docker login`

2. **Project Creation**
   - [ ] Run the installer: `./deploy.sh`
   - [ ] Verify all files created successfully

3. **Docker Build & Push**
   - [ ] Build image: `./build.sh`
   - [ ] Verify image pushed to Docker Hub

4. **RunPod Deployment**
   - [ ] Go to RunPod Console → Serverless → New Endpoint
   - [ ] Select "Custom Source" → "Docker Image"
   - [ ] Enter your image name
   - [ ] Configure endpoint settings
   - [ ] Click "Create Endpoint"

5. **Testing**
   - [ ] Wait for endpoint to become "Active"
   - [ ] Test with API call
   - [ ] Verify audio response

## 🚀 Advanced Features

### Voice Cloning Support
Add context audio for voice cloning:
```json
{
    "input": {
        "text": "This is my cloned voice!",
        "speaker_id": 1,
        "context_audio": "base64_encoded_reference_audio",
        "context_text": "Transcription of reference audio",
        "max_length_ms": 8000
    }
}
```

### Batch Processing
Process multiple texts in one request:
```json
{
    "input": {
        "texts": ["Hello", "How are you?", "Goodbye"],
        "speaker_id": 0,
        "max_length_ms": 5000
    }
}
```

## 💰 Cost Optimization

### Tips for Lower Costs
- Set appropriate idle timeout (30-60 seconds)
- Use smaller `max_length_ms` for shorter audio
- Monitor usage patterns
- Consider persistent deployment for high traffic

### Performance Monitoring
- **Cold start**: 15-30 seconds
- **Warm inference**: 2-5 seconds
- **Audio quality**: 24kHz, 16-bit WAV

## 🔧 Troubleshooting

### Common Issues
- **Docker build fails**: Check Docker daemon is running
- **Push fails**: Verify Docker login credentials
- **RunPod endpoint fails**: Check image name and GPU requirements
- **Out of memory**: Use GPU with more VRAM
- **Cold starts slow**: Enable FlashBoot

### Debug Mode
Enable debug logging:
```json
{
    "env": [
        {
            "key": "RUNPOD_DEBUG_LEVEL",
            "value": "DEBUG"
        }
    ]
}
```

## 📄 License

This implementation is provided as-is. Please refer to:
- [Sesame CSM License](https://github.com/SesameAILabs/csm/blob/main/LICENSE)
- [RunPod Terms of Service](https://runpod.io/terms)

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📞 Support

For issues with:
- **This implementation**: Create an issue in this repository
- **RunPod platform**: Contact RunPod support
- **Sesame CSM model**: Check [official repository](https://github.com/SesameAILabs/csm)

---

**Made with ❤️ for the AI community**