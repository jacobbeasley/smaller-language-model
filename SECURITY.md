# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report them privately using **GitHub Private Vulnerability Reporting**:
- Open a private advisory at [https://github.com/jacobbeasley/smaller-language-model/security/advisories/new](https://github.com/jacobbeasley/smaller-language-model/security/advisories/new).

Please include:
- A clear description of the vulnerability and its potential impact.
- Step-by-step reproduction instructions or a proof-of-concept.
- Affected components (e.g., daemon/MCP server, `secrets.json` handling, SSH/remote compute drivers, or recipe export/import).

You can expect an acknowledgment within a few days, and we will coordinate with you on a fix and disclosure timeline.

## Security-Sensitive Areas in `smallerlm`

Contributors and users should take special care around:
- **`secrets.json` & API Keys**: Never commit `secrets.json`, `.env`, or credentials. Always verify `.smallerlm.json` recipe exports strip secrets cleanly.
- **Daemon & `/mcp` Endpoints**: When running `smallerlm --daemon` on non-loopback interfaces, configure API key authentication (`Bearer` / `X-API-Key`).
- **Remote Compute Drivers**: SSH, RunPod, Modal, SkyPilot, and HF Jobs drivers execute commands on remote infrastructure—validate inputs and avoid shell injection when adding or modifying drivers.
