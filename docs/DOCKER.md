# Docker

Use Docker Desktop with the WSL 2 backend and Linux containers on Windows. Check `docker version` and `docker compose version` in Git Bash before building. Use a current Docker Engine (28 or newer) for the loopback-only HTTP mapping. [Docker port publishing](https://docs.docker.com/engine/network/port-publishing/) · [Docker Desktop networking](https://docs.docker.com/desktop/features/networking/)

## Build and inspect the image

Run from the repository root. The `-T` flag disables pseudo-terminal allocation for Git Bash pipes and redirection. `MSYS2_ARG_CONV_EXCL` keeps Linux paths such as `/io/input` from being rewritten when Git Bash calls the Windows Docker executable. Compose resolves the host mount paths from `compose.yaml`.

```bash
mkdir -p docker-io/input docker-io/output
export COMPOSE_DISABLE_ENV_FILE=1
export MSYS2_ARG_CONV_EXCL='*'
docker compose --profile mcp config --quiet
docker compose build cli
docker image ls fipl-support:local
docker compose run --rm -T cli python --version
docker compose run --rm -T cli python -m pip --no-cache-dir check
docker compose run --rm -T cli python -c 'import os, torch; assert os.getuid() == 10001; assert torch.version.cuda is None and torch.version.hip is None; print(torch.__version__)'
docker compose run --rm -T cli
```

The build uses Python 3.10 slim on Debian Bookworm. It pins PyTorch to the official `2.11.0+cpu` wheel and constrains the main dependency install to keep that wheel. Python dependencies are installed before source files are copied, so ordinary code edits can reuse the dependency layer. The Python base tag and version ranges in `requirements.txt` can resolve to different patch releases on subsequent builds. Model files are fetched on first use when needed and when networking is available. The image build makes no Gemini requests. [Official PyTorch CPU wheels](https://pytorch.org/get-started/previous-versions/) · [Docker build caching](https://docs.docker.com/build/cache/optimize/)

## Data, cache and credentials

| Container path | Storage |
| --- | --- |
| `/app/data` | Assignment data and schemas copied into the image. |
| `/app/index` | Named `retrieval` volume containing the retrieval index and internal evaluation runs. |
| `/home/fipl/.cache/huggingface` | Named `models` volume for model files. |
| `/io/input` | Read-only bind mount of `docker-io/input` for the CLI container. |
| `/io/output` | Writable bind mount of `docker-io/output` for the CLI container. |

The image runs as UID and GID 10001. Compose uses a read-only root filesystem and a writable temporary directory. The built-in volume directories are owned by the runtime user. The HTTP service mounts the two named volumes. The repository, the official `submission` directory and local environment files stay outside the image and containers. Write new evaluation metrics to `/io/output/container-metrics.json`.

Offline commands need no Gemini key or `.env` file. For intentional live prediction, export `MODEL_API_KEY` in the launching shell using your usual secret source. Compose passes it at runtime without storing it in the image. It also accepts the existing model, deadline and token pricing variables from `.env.example`. Explicit evaluation additionally needs `CANDIDATE_NAME`. Keep input tickets, generated predictions and evaluation artifacts private.

## Existing CLI commands

The first index run can download the embedding model and build the index. Subsequent runs can reuse both named volumes.

```bash
docker compose run --rm -T cli python -m solution index --tickets data/tickets/past_tickets.json
docker compose run --rm -T cli python -m solution index --tickets data/tickets/past_tickets.json
```

This prediction example uses synthetic tickets and explicitly clears the key to exercise manual fallback offline. For an intentional live prediction, supply your own input through the read-only mount and omit the empty-key override.

```bash
docker compose run --rm -T cli python -m solution.prediction_smoke > docker-io/input/synthetic-tickets.jsonl
docker compose run --rm -T -e MODEL_API_KEY= cli python -m solution predict \
  --input /io/input/synthetic-tickets.jsonl --output /io/output/synthetic-predictions.jsonl
docker compose run --rm -T cli python -m solution view \
  --predictions /io/output/synthetic-predictions.jsonl --ticket-id T-91001 --role client
```

The evaluation command below is for an intentional live run with credentials and pricing configured. It is separate from offline verification.

```bash
docker compose run --rm -T cli python -m solution evaluate \
  --gold data/tickets/practice_tickets.json --out /io/output/container-metrics.json
```

## MCP transports

For **stdio**, set the MCP client's command to `docker`, working directory to the repository root, and arguments to the list below. The `-T` flag keeps protocol streams clean. [MCP client configuration](MCP.md)

```json
["compose", "run", "--rm", "-T", "cli", "python", "-m", "solution.mcp_server"]
```

For **Streamable HTTP**, start the optional profile. The following startup uses offline model settings and clears the Gemini key for verification. With an empty model cache the server will use keyword-only search. The first search can take longer while the CPU retrieval libraries initialize.

```bash
MODEL_API_KEY= HF_HUB_OFFLINE=1 docker compose --profile mcp up -d --no-build mcp
docker compose --profile mcp port mcp 8000
# In the project's Git Bash virtual environment with MCP installed
python -m solution.mcp_smoke --http
docker compose --profile mcp stop mcp
```

Connect to `http://127.0.0.1:8000/mcp`. Docker forwards that host socket to a listener on all IPv4 interfaces **inside** the container. Only the optional MCP service joins its dedicated bridge. The explicit `--container-http` mode requires a Docker container. It accepts loopback or a private IPv4 TCP peer from the bridge, still requires the exact `127.0.0.1:8000` Host and checks any Origin against the same endpoint. Forwarded headers are ignored. Run outside Docker and HTTP continues to bind only to `127.0.0.1`.

Keep the Compose port mapping as written. Local processes, the Docker host and any containers added to the MCP bridge can potentially reach the service. Host and Origin checks protect the browser boundary but do not authenticate callers. Both transports provide only the existing client-safe tools. Remote use requires authenticated clients, per-request authorization and tenant isolation, HTTPS and controlled ingress.

## Offline verification

Run these checks after building. The index commands use cached embeddings if available and otherwise fall back to keywords without contacting Hugging Face. On a fresh volume, the first command should report `built` and the second should report `reused`. The keyword-only smoke test uses a disposable index independent of those volumes.

```bash
before=$(git hash-object submission/metrics.json)
docker compose run --rm -T -e HF_HUB_OFFLINE=1 cli python -m solution index --tickets data/tickets/past_tickets.json
docker compose run --rm -T -e HF_HUB_OFFLINE=1 cli python -m solution index --tickets data/tickets/past_tickets.json
docker compose run --rm -T cli python -m solution.retrieval_smoke --keyword-only
docker compose run --rm -T cli python -m solution.mcp_smoke
docker compose run --rm -T -e MODEL_API_KEY= -e HF_HUB_OFFLINE=1 cli python -m pytest -q -p no:cacheprovider
docker compose run --rm -T cli sh -ec 'test -w /app/index; test -w "$HF_HOME"'
docker run --rm fipl-support:local sh -ec 'test ! -e /app/submission; test -z "$(find /app "$HOME" \( -name ".env*" -o -name "*.env" -o -name "*.env.*" -o -name "*.pem" -o -name "*.key" \) -print -quit)"'
test "$before" = "$(git hash-object submission/metrics.json)"
git diff --exit-code HEAD -- submission/metrics.json
```

Use the HTTP verification commands above to also check Docker's actual published port. To repeat the suite outside Docker:

```bash
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Troubleshooting and cleanup

- If the engine is unavailable, start Docker Desktop and confirm the shell can reach the Linux engine. Check Docker Desktop file-sharing access to the checkout if bind mounts fail.
- If the CLI reports output permission errors, grant UID 10001 write access to `docker-io/output` on a native Linux host. For example, apply `sudo setfacl -m u:10001:rwx docker-io/output` to that directory where ACLs are available. Input files should be readable by the container user. On Windows, check the file-sharing permissions for those folders.
- If HTTP port 8000 is occupied, stop the conflicting local listener before using the profile. If the port is published but the request returns 403, check that the client uses the exact URL above and that the service uses the supplied bridge configuration. Stdio is available if the Docker networking configuration is incompatible.
- To stop the application and remove its containers while keeping indexes, model files and bind-mounted files, run `docker compose --profile mcp down`. Keep the named volumes if you want to reuse the cache or retain internal evaluation artifacts.
