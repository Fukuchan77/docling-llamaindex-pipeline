# Security Decision Ledger

Records triaged security advisories and user decisions across periodic dependency/security refreshes.

| ID (aliases) | Package / file | Affected range or location | Decision | Evidence | Decided (who, date) | Recheck when |
|--------------|----------------|----------------------------|----------|----------|---------------------|--------------|
| CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9, GitHub Dependabot #13) | pillow 13.0.0 (`uv.lock`) | `<= 13.0.0` | ACCEPTED_RISK | `NOT_AFFECTED` (`MEDIUM → 1.4 → LOW`): grep across `src/`, `examples/`, `tests/`, and all installed `.venv` site-packages found zero references to `PIL.ImageMath`; no patched PyPI release yet (upstream fix merged in `python-pillow/Pillow#10641`). Temporary `--ignore-vuln CVE-2026-137940` added to `mise.toml`. | user, 2026-12-28 | Patched Pillow release (`> 13.0.0`) published on PyPI, or by 2027-01-31 |
| dependabot-missing-cooldown (CWE-829) | `.github/dependabot.yml` | lines 5–25 (`uv`), lines 27–40 (`github-actions`) | FIXED | `PRESENT` (`MEDIUM → 1.7 → LOW`, R02 hygiene): added `cooldown: default-days: 7` to both `uv` and `github-actions` entries; `semgrep@1.190.0` re-scan confirmed 2 → 0 findings (`VERIFIED`). | user, 2026-12-29 | Re-check if a new `package-ecosystem` entry is added to `.github/dependabot.yml` |
