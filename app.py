import json
import os
import time
from pathlib import Path
import requests
from flask import Flask, render_template, request, Response, jsonify, stream_with_context


def _load_local_env():
    """Load key=value pairs from a local .env file without overriding real env vars."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
    except OSError:
        pass


_load_local_env()

app = Flask(__name__)

# OpenRouter-hosted free models. The models run on OpenRouter's servers, not on Vercel.
DEFAULT_MODEL_ID = "openrouter/free"
FALLBACK_MODELS = (
    "openrouter/free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
)
RETRYABLE_STATUS_CODES = {404, 408, 429, 500, 502, 503, 504}
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM_PROMPT = (
    "You are a helpful, friendly, accurate, and concise AI assistant. "
    "Answer clearly and use simple language when appropriate."
)


def _get_model_id():
    return (os.environ.get("OPENROUTER_MODEL") or DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID


def _get_candidate_models():
    primary = _get_model_id()
    models = []
    for candidate in (primary, *FALLBACK_MODELS):
        if candidate and candidate not in models:
            models.append(candidate)
    return models


def _get_api_key():
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key or key in ("your_openrouter_api_key_here", "YOUR_REAL_KEY"):
        return ""
    return key


def _get_referer():
    app_url = (os.environ.get("APP_URL") or "").strip()
    if app_url:
        return app_url
    vercel_url = (os.environ.get("VERCEL_URL") or "").strip()
    if vercel_url:
        return f"https://{vercel_url}"
    return "http://127.0.0.1:5000"


def _extract_error_message(payload):
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            return err.get("message") or err.get("code") or str(err)
        if isinstance(err, str) and err:
            return err
        if isinstance(payload.get("message"), str):
            return payload["message"]
    return str(payload)[:700]


def _extract_delta_text(chunk):
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    delta = choice.get("delta") or {}
    content = delta.get("content")

    # OpenAI-compatible providers may return content as a string
    # or, for some model variants, as a list of text blocks.
    if isinstance(content, str) and content:
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)

    # Handle non-streaming fallback shape (message.content) or legacy text field.
    message = choice.get("message") or {}
    msg_content = message.get("content")
    if isinstance(msg_content, str) and msg_content:
        return msg_content
    if isinstance(choice.get("text"), str) and choice["text"]:
        return choice["text"]
    return ""


def _has_reasoning_tokens(chunk):
    choices = chunk.get("choices") or []
    if not choices:
        return False
    choice = choices[0]
    delta = choice.get("delta") or {}
    message = choice.get("message") or {}
    for container in (delta, message):
        if container.get("reasoning") or container.get("reasoning_content"):
            return True
    return False


@app.get("/")
def index():
    return render_template("index.html", model_id=_get_model_id())


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": _get_model_id(),
        "api_key_configured": bool(_get_api_key()),
    })


@app.post("/chat")
def chat():
    api_key = _get_api_key()
    if not api_key:
        return jsonify({
            "error": (
                "OPENROUTER_API_KEY is not configured. "
                "Add it to a local .env file for local testing, or to Vercel "
                "Project Settings -> Environment Variables for deployment."
            )
        }), 500

    data = request.get_json(silent=True) or {}
    message = data.get("message", "")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Message cannot be empty."}), 400
    message = message.strip()[:8000]

    # Keep a short conversation window to reduce latency and token use.
    history = data.get("history", [])
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if isinstance(history, list):
        for item in history[-8:]:
            if (
                isinstance(item, dict)
                and item.get("role") in ("user", "assistant")
                and isinstance(item.get("content"), str)
                and item["content"].strip()
            ):
                messages.append({
                    "role": item["role"],
                    "content": item["content"][:6000]
                })
    messages.append({"role": "user", "content": message})

    try:
        max_tokens = int(data.get("max_tokens", 512))
    except (TypeError, ValueError):
        max_tokens = 512
    max_tokens = max(64, min(max_tokens, 2048))

    try:
        temperature = float(data.get("temperature", 0.5))
    except (TypeError, ValueError):
        temperature = 0.5
    temperature = max(0.0, min(temperature, 1.5))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": _get_referer(),
        "X-Title": "AI Chatbot"
    }

    candidates = _get_candidate_models()
    deadline = time.monotonic() + 45.0
    attempt_errors = []

    def try_request(model_id, disable_reasoning):
        payload = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens if disable_reasoning else max(max_tokens, 1024),
            "temperature": temperature,
            "stream": True,
        }
        if disable_reasoning:
            # Prevents reasoning models from spending all tokens on hidden thoughts.
            payload["reasoning"] = {"enabled": False}
        return requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            stream=True,
            timeout=(6, 18),
        )

    for idx, model_id in enumerate(candidates):
        if idx > 0 and time.monotonic() >= deadline:
            attempt_errors.append(f"{model_id}: skipped (timeout budget reached)")
            break

        disable_reasoning = True
        try:
            upstream = try_request(model_id, disable_reasoning=True)
        except requests.RequestException as exc:
            attempt_errors.append(f"{model_id}: {exc.__class__.__name__}")
            continue

        # If a model rejects the 'reasoning' field with HTTP 400, retry once without it.
        if upstream.status_code == 400 and disable_reasoning:
            try:
                err_body = upstream.text[:400].lower()
            finally:
                upstream.close()
            if "reasoning" in err_body or "unknown" in err_body or "unsupported" in err_body or "invalid" in err_body:
                disable_reasoning = False
                try:
                    upstream = try_request(model_id, disable_reasoning=False)
                except requests.RequestException as exc:
                    attempt_errors.append(f"{model_id}: {exc.__class__.__name__}")
                    continue
            else:
                attempt_errors.append(f"{model_id}: HTTP 400 ({err_body[:160]})")
                continue

        if upstream.status_code != 200:
            status_code = upstream.status_code
            try:
                try:
                    error_message = _extract_error_message(upstream.json())
                except ValueError:
                    error_message = upstream.text[:300]
            finally:
                upstream.close()

            attempt_errors.append(f"{model_id}: HTTP {status_code} ({error_message})")
            if status_code in RETRYABLE_STATUS_CODES:
                continue
            return jsonify({"error": f"OpenRouter returned HTTP {status_code}: {error_message}"}), 502

        content_type = (upstream.headers.get("Content-Type") or "").lower()
        if "application/json" in content_type and "text/event-stream" not in content_type:
            try:
                body = upstream.json()
            except ValueError:
                body = {"error": upstream.text[:400]}
            finally:
                upstream.close()

            if body.get("error"):
                attempt_errors.append(f"{model_id}: {_extract_error_message(body)}")
                continue

            text = _extract_delta_text(body)
            if not text:
                reason = ((body.get("choices") or [{}])[0].get("finish_reason")) or "unknown"
                note = " (reasoning tokens only)" if _has_reasoning_tokens(body) else ""
                attempt_errors.append(f"{model_id}: empty response (finish_reason={reason}{note})")
                continue

            return Response(
                text,
                mimetype="text/plain; charset=utf-8",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                    "X-Model-Used": body.get("model") or model_id,
                }
            )

        line_iter = upstream.iter_lines()
        stream_state = {
            "model": model_id,
            "finish_reason": None,
            "saw_reasoning": False,
        }

        def read_next_chunk():
            """Yield ('text', str) or ('error', str) from OpenRouter SSE lines."""
            for raw_line in line_iter:
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk_text = line[5:].strip()
                if chunk_text == "[DONE]":
                    return
                try:
                    chunk = json.loads(chunk_text)
                except json.JSONDecodeError:
                    continue

                if isinstance(chunk.get("model"), str) and chunk["model"].strip():
                    stream_state["model"] = chunk["model"].strip()

                if chunk.get("error"):
                    yield ("error", _extract_error_message(chunk))
                    return

                choices = chunk.get("choices") or []
                if choices and choices[0].get("finish_reason"):
                    stream_state["finish_reason"] = choices[0]["finish_reason"]
                if _has_reasoning_tokens(chunk):
                    stream_state["saw_reasoning"] = True

                text = _extract_delta_text(chunk)
                if text:
                    yield ("text", text)

        # Peek for the first chunk so immediate errors/empty streams fall back cleanly.
        chunk_gen = read_next_chunk()
        try:
            first_chunk = next(chunk_gen)
        except StopIteration:
            upstream.close()
            reason = stream_state["finish_reason"] or "none"
            note = " (spent tokens on reasoning)" if stream_state["saw_reasoning"] else ""
            attempt_errors.append(f"{model_id}: empty response (finish_reason={reason}{note})")
            continue
        except requests.RequestException as exc:
            upstream.close()
            attempt_errors.append(f"{model_id}: stream error ({exc.__class__.__name__})")
            continue

        if first_chunk[0] == "error":
            upstream.close()
            attempt_errors.append(f"{model_id}: {first_chunk[1]}")
            continue

        def stream_reply(first_text=first_chunk[1], gen=chunk_gen, resp=upstream):
            try:
                yield first_text
                for kind, value in gen:
                    if kind == "error":
                        yield f"\n\n[Error: {value}]"
                        break
                    yield value
            finally:
                resp.close()

        return Response(
            stream_with_context(stream_reply()),
            mimetype="text/plain; charset=utf-8",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "X-Model-Used": stream_state["model"],
            }
        )

    details = " | ".join(attempt_errors) if attempt_errors else "No response received."
    return jsonify({
        "error": f"All free models failed. Details: {details}"
    }), 502


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=debug_mode)
