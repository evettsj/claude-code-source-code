#!/usr/bin/env bash
set -e

echo "============================================"
echo "  OrchestratedAGI — One-Click Installer"
echo "============================================"
echo ""

# Check Python version
python3 -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10+ required'" 2>/dev/null || {
    echo "ERROR: Python 3.10 or higher is required."
    echo "Current version: $(python3 --version 2>&1)"
    exit 1
}
echo "✓ Python $(python3 --version | cut -d' ' -f2) detected"

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "→ Creating virtual environment..."
    python3 -m venv .venv
    echo "✓ Virtual environment created at .venv/"
else
    echo "✓ Virtual environment already exists at .venv/"
fi

# Activate and install
echo "→ Installing dependencies (this may take a few minutes on first run)..."
source .venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
pip install -e . --quiet
echo "✓ All dependencies installed"

# Create required directories
mkdir -p workspace .agi_memory/chroma
echo "✓ Created workspace/ and .agi_memory/ directories"

echo ""
echo "============================================"
echo "  Installation Complete!"
echo "============================================"
echo ""
echo "Next steps:"
echo ""
echo "  1. Activate the virtual environment:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Set your API key:"
echo "     export ANTHROPIC_API_KEY='your-key-here'   # for Anthropic (default)"
echo "     export OPENAI_API_KEY='your-key-here'      # for OpenAI"
echo "     export GROQ_API_KEY='your-key-here'        # for Groq (free tier available)"
echo ""
echo "  3. (Optional) Edit config.yaml to change provider/model"
echo ""
echo "  4. Run your first task:"
echo "     agi run 'Search for the latest Python version and summarize its features'"
echo ""
echo "  5. Or try the examples:"
echo "     python examples/research_task.py"
echo "     python examples/multi_agent_demo.py"
echo ""
echo "  6. Start the API server:"
echo "     agi serve"
echo ""
