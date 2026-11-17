# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 1.0.0   | :white_check_mark: |
| < 1.0.0 | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in ACI Next, please report it responsibly:

1. **Do not** open a public GitHub issue for security vulnerabilities
2. **Do** email the maintainer at the contact listed in the repository
3. Include a detailed description of the vulnerability
4. Include steps to reproduce the issue
5. Include any potential impact or attack scenarios

We will acknowledge receipt within 48 hours and provide a resolution timeline within 7 days.

## Security Considerations

### Model Distribution

ACI Next uses **Safetensors** as the primary model distribution format. Unlike PyTorch `.pt`/`.pth` files which use pickle deserialization (which can execute arbitrary code), Safetensors contains no executable code and cannot trigger arbitrary code execution on load.

Always verify SHA-256 checksums after downloading model files:

```bash
sha256sum -c dist/checksums/SHA256SUMS
```

### Checkpoint Loading

Model checkpoints contain `ACIConfig` objects which are Python objects serialized with `torch.load`. PyTorch 2.6+ defaults to `weights_only=True` which blocks loading arbitrary Python objects. ACI Next registers `ACIConfig` as a safe global before loading checkpoints.

Only load checkpoints from trusted sources. Maliciously crafted checkpoints could potentially execute arbitrary code during loading.

### Dataset Licensing

ACI Next only uses commercially usable datasets (Apache-2.0, MIT, CC0, CC-BY-4.0). No NC (non-commercial) or SA (share-alike) licensed datasets are included. This ensures commercial users can safely use datasets bundled with the codebase.

Third-party datasets retain their original licenses. Commercial users must verify dataset licenses independently.

### Model Output

ACI Next emits JSON-structured responses conforming to a strict output contract. The model may generate incorrect, harmful, or misleading information. Users should:

- Validate model outputs before using them in production
- Not rely on the model for safety-critical decisions without human review
- Sanitize model outputs before displaying to end users (XSS prevention)
- Implement rate limiting and abuse prevention for model APIs

### Data Privacy

ACI Next does not collect or transmit user data. All processing happens locally. However, when using Hugging Face datasets via `aci-download`, data is downloaded from Hugging Face Hub and is subject to Hugging Face's terms of service.

### Vulnerability Disclosure Timeline

| Stage | Timeline |
|-------|----------|
| Acknowledgment | Within 48 hours |
| Initial assessment | Within 7 days |
| Resolution plan | Within 14 days |
| Public disclosure | After fix is released |

## Security Best Practices for Users

1. **Verify checksums** after downloading model files
2. **Only load checkpoints from trusted sources**
3. **Validate model outputs** before using in production
4. **Sanitize model outputs** before displaying to end users
5. **Review dataset licenses** before commercial use
6. **Keep dependencies updated** to receive security patches
