# Contributing

Thanks for helping improve Eric Color Correction for ComfyUI.

## Development Setup

1. Install Python 3.10+.
2. Clone into ComfyUI/custom_nodes.
3. Install dependencies:
   - pip install -r requirements.txt
4. Restart ComfyUI after code changes that impact imports.

## Pull Request Guidelines

- Keep PRs focused and small where possible.
- Include a clear summary of behavior changes.
- Add before/after screenshots when UI or output quality is affected.
- Update README.md and CHANGELOG.md when introducing user-facing changes.
- Do not commit local runtime files, model caches, secrets, or large generated outputs.

## Style

- Follow existing code style and naming conventions.
- Prefer explicit, readable processing steps for image operations.
- Keep node interfaces stable when possible to avoid breaking workflows.

## License and Attribution

By contributing, you agree your contributions are provided under this repository's dual-license model in LICENSE.
