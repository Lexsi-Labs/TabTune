# Contributing: Development Setup

## Prerequisites
- Python 3.10+
- Git

## Setup
```bash
git clone <your-fork>
cd TabTune
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev,docs]"
```

## Running docs locally
```bash
mkdocs serve
```
