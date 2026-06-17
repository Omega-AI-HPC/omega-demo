# omega-demo

The authoritative example workload for the Omega AI HPC runnable demo (PRD F09).

It is a small, fully deterministic numerical job: there is no input file, no
secret, no network access, and no GPU. Inside the published container image
(which pins numpy) it produces byte-identical stdout and an identical
`result.json` on every run, which is what lets the platform demo assert a real,
reproducible output artifact. A host run with a different numpy version may
differ in the recorded `numpy_version` and the last decimals.

## What the job computes

`main.py` seeds a fixed RNG, builds a fixed `8 x 6` standard-normal matrix, and
derives three real linear-algebra quantities from it:

- the **singular values** (via SVD),
- the **eigenvalues** of the symmetric Gram matrix `A.T @ A` (computed
  independently with `eigvalsh` as a cross-check of the SVD — for a real matrix
  these equal the squared singular values), and
- scalar summaries: **Frobenius norm**, **condition number**, and **rank**.

Every emitted float is rounded to a fixed number of decimals before output, so
the result is stable across platforms and BLAS backends. The job prints a
human-readable summary to stdout and writes the same data, plus reproducibility
metadata (seed, matrix shape, numpy version), to `result.json`.

## Run locally

With Python 3.11+ and the pinned dependency:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

This prints the summary and writes `result.json` next to `main.py`.

## Build and run the container

```bash
docker build -t omega-demo:dev .
docker run --rm omega-demo:dev
```

Running it twice yields byte-identical stdout. To capture the artifact, mount a
directory and read `result.json` from it:

```bash
docker run --rm -v "$(pwd)/out:/app/out" \
  omega-demo:dev sh -c "python main.py && cp result.json out/"
```

(The default `docker run` already writes `result.json` inside the container at
`/app/result.json`; the mount above is only needed to retrieve it to the host.)

## Published image

The image is published to GitHub Container Registry at a **pinned semantic
version tag** (never `:latest`):

```
ghcr.io/omega-ai-hpc/omega-demo:<tag>
```

The default entrypoint runs the job, so the platform demo job invokes it with
the command `["python", "main.py"]`.

The owner namespace is lowercased by CI (`ghcr.io/${{ github.repository_owner }}`
becomes `ghcr.io/omega-ai-hpc`).

> One-time setup: after the first publish, the GHCR package's visibility must be
> set to **Public** (Package settings, Danger Zone, Change visibility) so the
> platform execution layer can pull it without credentials.

## CI / publish

`.github/workflows/publish.yml`:

- **Pull request** builds the image to verify it compiles; it does **not** log in
  or push.
- **Push of a `v*` tag** builds and pushes
  `ghcr.io/<owner-lowercased>/omega-demo:<tag>` using the workflow's
  `GITHUB_TOKEN` (`permissions: contents: read, packages: write`).

## Bump procedure

The omega-demo image and the consuming Omega AI HPC repo are versioned together
so the pinned source always matches the running image:

1. Make the change in this repo and merge it.
2. Tag a new semantic version: `git tag vX.Y.Z && git push origin vX.Y.Z`.
   CI builds and publishes `ghcr.io/omega-ai-hpc/omega-demo:vX.Y.Z`.
3. In `omega-ai-hpc`, advance the `omega-demo` submodule gitlink to the tagged
   commit, then repoint the demo `DEMO_JOB` (`container_image`) to the new
   `:vX.Y.Z` tag. These two actions are paired; never advance one without the
   other (see `docs/FRONTEND.md` in `omega-ai-hpc`).

## License

MIT (see `LICENSE`). This is a public example workload; the broader Omega AI HPC
platform is separately licensed.
