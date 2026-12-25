# Security Policy

## Supported Versions

`xainam` is not released on PyPI yet, so security fixes are only made on the `main` branch. Once it
is released, they will only be released for the latest version. Please upgrade before reporting an
issue.

## Reporting a Vulnerability

The `xainam` team takes security bugs seriously. We appreciate your efforts to responsibly disclose
your findings.

### Where to Report

**Please do not report security vulnerabilities through public GitHub issues.**

Instead, please report security vulnerabilities privately using
[GitHub Security Advisories](https://github.com/durandtibo/xai-nam/security/advisories/new).

### What to Expect

- We will acknowledge receipt of your report within **5 business days**.
- We will provide an initial assessment (including whether the report is accepted, and an
  estimated timeline for a fix) within **10 business days** of acknowledgment.

### What to Include

Please include the following information in your report:

- Type of issue (e.g., denial of service via crafted input, arbitrary code execution, information
  disclosure, etc.)
- Full paths of source file(s) related to the manifestation of the issue
- The location of the affected source code (tag/branch/commit or direct URL)
- Any special configuration required to reproduce the issue
- Step-by-step instructions to reproduce the issue
- Proof-of-concept or exploit code (if possible)
- Impact of the issue, including how an attacker might exploit the issue

This information will help us triage your report more quickly.

### Security Update Policy

- Security updates will be released as soon as possible
- Security updates will be clearly marked in release notes
- We will notify users through GitHub releases and other appropriate channels

## Known Security Considerations

`xainam` provides PyTorch models, training tools and explanations. The package itself does not load
files, open network connections or execute code from strings. Keep the following in mind when you
use it:

- **Untrusted checkpoints**: `xainam` models are `torch.nn.Module` objects. Loading a pickled module
  or a checkpoint (for example one written by `lightning`) can execute arbitrary code. **Only load
  files from a source you trust**, and prefer `torch.load(..., weights_only=True)` with a
  `state_dict`.
- **Information about the training data**: a saved model can reveal statistics of the data.
  `MinMaxScaler` stores the minimum and maximum of each feature in its `state_dict`, and the biases,
  offsets, shape curves and plots are computed from the training data. Do not share them if the data
  are confidential.
- **Resource exhaustion**: very large inputs or sizes can consume a lot of memory and compute. The
  number of pairwise terms grows quadratically with the number of features, and centering and
  explaining a model process all the data in one batch. Validate the sizes of data that come from
  untrusted sources.
- **Numerical robustness**: `NaN` and infinite values propagate through the models. Do not rely on
  them to sanitize untrusted data.
- **Dependencies**: keep `torch`, `coola`, `rich` and the optional dependencies up to date to get
  their security fixes.
