@'
# Vault

A local knowledge-base pipeline for WikEM and iFixit ZIM archives.

## Goals

- Extract articles from ZIM archives.
- Remove navigation and boilerplate.
- Preserve headings, lists, article paths, licenses, and image references.
- Create validated, section-aware JSONL chunks.
- Build a local index for retrieval.

## Requirements

- Python 3.11 or newer
- uv
- Git

## Setup

```powershell
uv sync