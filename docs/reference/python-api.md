# Python API

Import job requests, events, model profiles, source spans, workspace drafts,
release metadata and their ports from `ai_tutor_content_agent`. The package
root lists those exports in `__all__`. See the
[offline Python quickstart](../quickstart.md#run-and-publish-an-offline-python-job)
for runtime composition and publication.

Run `uv run ai-tutor-content-agent export-griffe` from the repository root to
regenerate `contracts/griffe-baseline.json`. The snapshot contains the full
package tree. Compatibility checks also preserve `__all__` and reject removed
fields or newly required fields on exported Pydantic models.

::: ai_tutor_content_agent
    options:
      filters: public
