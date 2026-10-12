# Amane (天音)

A Windows-first, local-first personal AI assistant.

## Foundation Setup (Windows)

Amane uses [Pixi](https://pixi.sh) for reproducible environment and dependency management.

### Prerequisites

- Windows 10/11
- Git
- Pixi (`>= 0.40.0`)
- Local Ollama runtime (for Phase 2+)

### Getting Started

Install dependencies and solve environment:
```powershell
pixi install
```

Run test suite:
```powershell
pixi run test
# or
pixi run pytest -v
```

Verify package import:
```powershell
pixi run python -c "import amane; print(amane.__version__)"
```
