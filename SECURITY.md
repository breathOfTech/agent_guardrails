# Security Policy

Use **Security → Report a vulnerability** on the GitHub repository to reach
the maintainers privately. Include the affected version, impact, and a minimal
synthetic case. Keep real credentials, customer data, and production details
out of submitted material. [GitHub private reporting guidance](https://docs.github.com/en/code-security/security-advisories/working-with-repository-security-advisories/privately-reporting-a-security-vulnerability)

The repository security maintainer owns triage and coordinates a fix with the
SDK maintainers and verifies that the private reporting channel works.

The default demo contains only synthetic data and synthetic token-like strings. Never replace them with live secrets.

For production use, enforce authorization and least privilege outside the model. [Security boundary](docs/ARCHITECTURE.md#security-boundary)
