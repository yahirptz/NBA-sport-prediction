"""Small, local-only Ollama transport for manually initiated basketball research."""

import ipaddress
import json
import re
from time import monotonic
from urllib.parse import urlsplit

import requests


DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
MAX_RESPONSE_BYTES = 1024 * 1024
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,100}(?::[A-Za-z0-9][A-Za-z0-9._-]{0,55})?")
MODEL_DIGEST = re.compile(r"(?:sha256:)?[0-9a-f]{64}")
RESPONSE_COUNTS = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_cached_count",
                   "prompt_eval_duration", "eval_count", "eval_duration")


class OllamaError(RuntimeError):
    """A local model returned an unusable response."""


class OllamaUnavailable(OllamaError):
    """The configured local Ollama service could not be reached."""


class InvalidOllamaResponse(OllamaError):
    """Ollama ran, but the returned chat output was malformed or incomplete."""

    def __init__(self, message, metrics=None):
        super().__init__(message)
        self.metrics = metrics


class AnalysisCancelled(RuntimeError):
    """Manual research was cancelled without changing statistical forecasts."""


def local_endpoint(endpoint):
    """Allow only literal loopback hosts. Localhost is resolved without DNS."""
    if type(endpoint) is str and any(ord(char) <= 32 or ord(char) == 127 for char in endpoint):
        raise ValueError("Use a clean, loopback-only Ollama HTTP address.")
    try:
        url = urlsplit(endpoint)
        host = "127.0.0.1" if url.hostname == "localhost" else str(ipaddress.ip_address(url.hostname))
        address = ipaddress.ip_address(host)
        port = url.port
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("Use a loopback-only Ollama HTTP address.") from error
    if url.scheme != "http" or not address.is_loopback or getattr(address, "scope_id", None) is not None:
        raise ValueError("Use a loopback-only Ollama HTTP address.")
    if (url.username is not None or url.password is not None or url.path not in {"", "/"}
            or url.query or url.fragment or port == 0):
        raise ValueError("Ollama requires a loopback HTTP origin without a path or credentials.")
    host = f"[{host}]" if address.version == 6 else host
    return f"http://{host}:{11434 if port is None else port}"


def _plain_model(name):
    return (isinstance(name, str) and MODEL_NAME.fullmatch(name) is not None
            and all(part not in {"", ".", ".."} for part in name.split("/"))
            and not re.search(r"(?:^|[-_/:.])(?:cloud|remote)(?:[-_/:.]|$)", name, re.I))


def _local_install(row):
    name = row.get("name") or row.get("model")
    details = row.get("details") or {}
    size = row.get("size")
    # Cloud placeholders can be listed by the localhost API. A tagged local
    # Ollama install must identify its actual quantized model file.
    return (_plain_model(name) and all(not row.get(key) for key in ("remote_host", "remote_model", "cloud"))
            and isinstance(details, dict) and details.get("format") == "gguf"
            and type(size) is int and size >= 16 * 1024 * 1024
            and MODEL_DIGEST.fullmatch(str(row.get("digest", ""))) is not None)


def _read_json(value):
    def reject(_constant):
        raise ValueError("Non-finite number in local model output")

    result = json.loads(value, parse_constant=reject)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def ensure_active(cancelled):
    if cancelled is not None and cancelled():
        raise AnalysisCancelled("Research cancelled")


class OllamaClient:
    """Use a single installed local model across every analyst role."""

    def __init__(self, endpoint=DEFAULT_ENDPOINT, *, timeout=90, keep_alive="5m", session=None):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 300:
            raise ValueError("Set an Ollama request timeout from 1 to 300 seconds.")
        if not isinstance(keep_alive, (str, int)):
            raise ValueError("Supply a local Ollama keep-alive duration.")
        self.endpoint = local_endpoint(endpoint)
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.session = requests.Session() if session is None else session
        self.session.trust_env = False
        self._models = {}

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _request(self, method, path, *, payload=None, stream=False, timeout=None, cancelled=None):
        ensure_active(cancelled)
        timeout = self.timeout if timeout is None else timeout
        started = monotonic()
        try:
            response = self.session.request(method, f"{self.endpoint}{path}", json=payload, stream=stream,
                                            allow_redirects=False, timeout=(min(timeout, 4), timeout))
            if not 200 <= response.status_code < 300:
                response.close()
                raise OllamaError(f"Local Ollama returned HTTP {response.status_code} for {path}.")
            return response, started
        except requests.Timeout as error:
            ensure_active(cancelled)
            raise OllamaError("Local Ollama reached its request timeout.") from error
        except (requests.ConnectionError, OSError) as error:
            ensure_active(cancelled)
            raise OllamaUnavailable(f"Local Ollama is unavailable at {self.endpoint}. Start Ollama and check its installed models.") from error
        except requests.RequestException as error:
            raise OllamaError("The local Ollama request did not complete.") from error

    def _inventory(self, path):
        response, _ = self._request("GET", path, timeout=min(self.timeout, 4))
        with response:
            try:
                result = _read_json(response.content)
            except (UnicodeError, ValueError) as error:
                raise OllamaError("Ollama did not return a usable local model inventory.") from error
        if not isinstance(result.get("models"), list):
            raise OllamaError("Ollama did not return a usable local model inventory.")
        return [row for row in result["models"] if isinstance(row, dict)]

    def list_models(self):
        """List installed on-device GGUF model tags. This never pulls a model."""
        records = [row for row in self._inventory("/api/tags") if _local_install(row)]
        self._models = {row.get("name") or row["model"]: row for row in records}
        return [dict(row) for row in records]

    def running_models(self):
        """Return Ollama's loaded model and memory estimates, when available."""
        return self._inventory("/api/ps")

    def model_info(self, model):
        if not _plain_model(model):
            raise OllamaError("Choose an installed local Ollama model.")
        if not self._models:
            self.list_models()
        row = self._models.get(model) or self._models.get(f"{model}:latest")
        if not row:
            raise OllamaError("The selected model is not an installed local Ollama model.")
        return dict(row)

    def chat(self, model, messages, schema, *, max_tokens=512, num_ctx=6144, cancelled=None):
        """Request schema-guided local output with cooperative cancellation during streaming."""
        if (type(max_tokens) is not int or not 64 <= max_tokens <= 4096 or type(num_ctx) is not int
                or not 1024 <= num_ctx <= 16384 or max_tokens >= num_ctx):
            raise ValueError("Ollama token limits are outside the supported research budget.")
        ensure_active(cancelled)
        model_info = self.model_info(model)
        selected = model_info.get("name") or model_info["model"]
        payload = {"model": selected, "messages": messages, "format": schema, "stream": True,
                   "think": False, "keep_alive": self.keep_alive,
                   "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": num_ctx}}
        response, started = self._request("POST", "/api/chat", payload=payload, stream=True, cancelled=cancelled)
        chunks, total_bytes, metadata = [], 0, {}
        with response:
            try:
                for raw in response.iter_lines(chunk_size=128):
                    ensure_active(cancelled)
                    if monotonic() - started > self.timeout:
                        raise OllamaError("Local Ollama reached its analysis timeout.")
                    total_bytes += len(raw)
                    if total_bytes > MAX_RESPONSE_BYTES:
                        raise InvalidOllamaResponse("Local Ollama exceeded the response size limit.")
                    if not raw:
                        continue
                    frame = _read_json(raw)
                    if frame.get("error"):
                        raise OllamaError("Local Ollama reported a chat error.")
                    message = frame.get("message") or {}
                    if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                        raise InvalidOllamaResponse("Local Ollama returned an invalid chat frame.")
                    chunks.append(message.get("content", ""))
                    if frame.get("done") is True:
                        metadata = frame
                        break
            except requests.RequestException as error:
                ensure_active(cancelled)
                raise OllamaError("The local Ollama response ended before the analysis finished.") from error
            except (UnicodeError, ValueError) as error:
                raise InvalidOllamaResponse("Ollama returned malformed JSON during the local chat.") from error
        ensure_active(cancelled)
        metrics = {"model": selected, "model_digest": model_info["digest"],
                   "elapsed_seconds": monotonic() - started, "done_reason": metadata.get("done_reason")}
        metrics.update({key: metadata[key] for key in RESPONSE_COUNTS
                        if type(metadata.get(key)) is int and metadata[key] >= 0})
        if not metadata or metadata.get("done_reason") == "length":
            raise InvalidOllamaResponse("Local Ollama did not finish within its response budget.", metrics)
        try:
            result = _read_json("".join(chunks))
        except (UnicodeError, ValueError) as error:
            raise InvalidOllamaResponse("Local Ollama did not return a complete structured response.", metrics) from error
        return result, metrics
