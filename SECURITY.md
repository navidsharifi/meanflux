# Security Policy

## Supported versions

MeanFlux is in a pre-alpha state. Security fixes are applied to the latest
release only.

## Reporting a vulnerability

Please report a vulnerability through GitHub private vulnerability reporting
at <https://github.com/navidsharifi/meanflux/security/advisories/new>, and do
not open a public issue for it. You can expect a first reply within one week.

MeanFlux is a numerical library. It does not open network connections, and
it does not read files unless you pass it a path. Loading a model or tensor
file from an untrusted source carries the risks described in the PyTorch
documentation for `torch.load`.
