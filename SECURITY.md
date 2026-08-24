# Security policy

## Reporting a vulnerability

Please do not open a public issue for a vulnerability that could expose user documents, credentials, local files, or network services. Report it privately to the repository owner through GitHub's private vulnerability reporting feature when available.

Include:

- affected version or commit;
- reproduction steps;
- impact;
- suggested mitigation, if known.

## Secrets and personal data

This repository must never contain:

- API keys, access tokens, passwords, private keys, or provider credentials;
- user databases, learning records, answer caches, logs, or local configuration;
- copyrighted textbooks or documents without redistribution permission;
- production deployment secrets or private service URLs.

Use runtime environment variables or the application's local settings. Do not put real secrets into `.env.example`, tests, screenshots, issues, or pull requests.

## Supported scope

Security fixes are prioritized for the current `main` branch. This competition edition is provided without warranty under the AGPL-3.0.
