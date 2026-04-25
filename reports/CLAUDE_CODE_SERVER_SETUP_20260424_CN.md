# Claude Code 4090 Server Setup

Date: 2026-04-24

## Installed

- Node.js: v20.20.2
- npm: 10.8.2
- Claude Code: 2.1.119
- Claude binary: `/usr/bin/claude`

## Configured Files

- `/root/.claude/settings.json`
- `/root/.bashrc`
- `/root/.profile`
- `/root/.zshrc`

The configured environment variables match the provided Claude Code macOS/Linux API-key setup:

- `ANTHROPIC_BASE_URL`
- `ANTHROPIC_AUTH_TOKEN`
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`
- `CLAUDE_CODE_ATTRIBUTION_HEADER`

The auth token is intentionally not recorded in this report.

## Verification

Settings check:

```text
settings_exists True
settings_mode 0o600
base_url_ok True
auth_token_present True
disable_nonessential 1
attribution_header 0
claude_version 2.1.119 (Claude Code)
```

Shell environment check:

```text
shell_base_url_ok True
shell_auth_token_present True
shell_disable_nonessential 1
shell_attribution_header 0
```

API smoke test:

```text
smoke_rc 0
is_error False
subtype success
result_excerpt OK
modelUsage_keys ['claude-sonnet-4-6']
```

Smoke logs are under:

```text
/root/mlsys_flashinfer_challenge/ako4all_v2_framework/reports/claude_code_smoke/
```

## Usage

```bash
ssh -p 44969 root@guangdong-b-is.cloud.infini-ai.com
cd /root/mlsys_flashinfer_challenge/ako4all_v2_framework
claude
```

For non-interactive checks:

```bash
claude --print 'Reply exactly: OK'
```
