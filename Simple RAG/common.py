"""Shared PDF extraction and local Ollama client helpers."""

import base64
import http.client
import json
import re
import zlib
from pathlib import Path


MAX_PDF_STREAM_BYTES = 64 * 1024 * 1024
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search local documents for additional evidence using keywords.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def _pdf_streams(data):
    """Yield each stream dictionary and its raw bytes in file order."""
    marker = re.compile(rb"(?<![A-Za-z])stream(?:\r\n|\r|\n)")
    for match in marker.finditer(data):
        dictionary_start = data.rfind(b"<<", max(0, match.start() - 16384), match.start())
        if dictionary_start < 0:
            continue
        dictionary = data[dictionary_start:match.start()]
        length_match = re.search(
            rb"/Length\s+(\d+)\b(?!\s+\d+\s+R\b)",
            dictionary,
        )
        stream_start = match.end()
        if length_match:
            stream_end = stream_start + int(length_match.group(1))
            if stream_end > len(data):
                continue
        else:
            stream_end = data.find(b"endstream", stream_start)
            if stream_end < 0:
                continue
        yield dictionary, data[stream_start:stream_end]


def _pdf_filters(dictionary):
    """Read single or chained PDF stream filters from a stream dictionary."""
    match = re.search(
        rb"/Filter\s*(?:/\s*([A-Za-z0-9]+)|\[(.*?)\])",
        dictionary,
        re.DOTALL,
    )
    if not match:
        return []
    value = match.group(1)
    if value:
        return [value.decode("ascii")]
    return [
        name.decode("ascii")
        for name in re.findall(rb"/\s*([A-Za-z0-9]+)", match.group(2))
    ]


def _limited_zlib_decompress(data):
    # Cap decompression before it consumes an unexpectedly large PDF stream.
    decompressor = zlib.decompressobj()
    result = decompressor.decompress(data, MAX_PDF_STREAM_BYTES + 1)
    if len(result) > MAX_PDF_STREAM_BYTES or decompressor.unconsumed_tail:
        raise ValueError("PDF stream exceeds the 64 MiB safety limit.")
    result += decompressor.flush(MAX_PDF_STREAM_BYTES + 1 - len(result))
    if len(result) > MAX_PDF_STREAM_BYTES:
        raise ValueError("PDF stream exceeds the 64 MiB safety limit.")
    return result


def _decode_pdf_stream(raw, filters):
    # PDF filters decode from left to right, so order matters for chained filters.
    aliases = {"Fl": "FlateDecode", "A85": "ASCII85Decode", "AHx": "ASCIIHexDecode"}
    supported = {"FlateDecode", "ASCII85Decode", "ASCIIHexDecode"}
    filters = [aliases.get(name, name) for name in filters]
    if not all(name in supported for name in filters):
        return None
    result = raw
    try:
        for name in filters:
            if name == "FlateDecode":
                result = _limited_zlib_decompress(result)
            elif name == "ASCII85Decode":
                result = result.strip()
                if result.startswith(b"<~"):
                    result = base64.a85decode(result, adobe=True)
                else:
                    result = base64.a85decode(result.removesuffix(b"~>"), adobe=False)
            else:
                encoded = re.sub(rb"\s+", b"", result).rstrip(b">")
                if len(encoded) % 2:
                    encoded += b"0"
                result = bytes.fromhex(encoded.decode("ascii"))
    except (ValueError, zlib.error, UnicodeError):
        return None
    return result


def _pdf_literal_string(data, start):
    """Decode a literal PDF string, including nesting and escape sequences."""
    value = bytearray()
    depth = 1
    position = start + 1
    escapes = {
        ord("n"): b"\n",
        ord("r"): b"\r",
        ord("t"): b"\t",
        ord("b"): b"\b",
        ord("f"): b"\f",
        ord("("): b"(",
        ord(")"): b")",
        ord("\\"): b"\\",
    }
    while position < len(data):
        byte = data[position]
        position += 1
        if byte == ord("\\"):
            if position >= len(data):
                break
            escaped = data[position]
            position += 1
            if escaped in escapes:
                value.extend(escapes[escaped])
            elif escaped in b"01234567":
                octal = bytes([escaped])
                while position < len(data) and len(octal) < 3 and data[position] in b"01234567":
                    octal += bytes([data[position]])
                    position += 1
                value.append(int(octal, 8) & 255)
            elif escaped == 13:
                if position < len(data) and data[position] == 10:
                    position += 1
            elif escaped != 10:
                value.append(escaped)
        elif byte == ord("("):
            depth += 1
            value.append(byte)
        elif byte == ord(")"):
            depth -= 1
            if depth == 0:
                return bytes(value), position
            value.append(byte)
        else:
            value.append(byte)
    return bytes(value), position


def _pdf_hex_string(data, start):
    end = data.find(b">", start + 1)
    if end < 0:
        return b"", len(data)
    encoded = re.sub(rb"\s+", b"", data[start + 1:end])
    if len(encoded) % 2:
        encoded += b"0"
    try:
        return bytes.fromhex(encoded.decode("ascii")), end + 1
    except ValueError:
        return b"", end + 1


def _pdf_tokens(data):
    # This is intentionally a small content-stream tokenizer, not a full PDF parser.
    position = 0
    delimiters = b"()<>[]{}/%"
    whitespace = b"\x00\t\n\f\r "
    while position < len(data):
        byte = data[position]
        if byte in whitespace:
            position += 1
            continue
        if byte == ord("%"):
            end = data.find(b"\n", position)
            position = len(data) if end < 0 else end + 1
            continue
        if byte == ord("("):
            value, position = _pdf_literal_string(data, position)
            yield ("string", value)
            continue
        if byte == ord("<") and data[position:position + 2] != b"<<":
            value, position = _pdf_hex_string(data, position)
            yield ("string", value)
            continue
        if byte in b"[":
            yield ("array_start", None)
            position += 1
            continue
        if byte in b"]":
            yield ("array_end", None)
            position += 1
            continue
        end = position
        while end < len(data) and data[end] not in whitespace + delimiters:
            end += 1
        if end == position:
            end += 1
        yield ("word", data[position:end])
        position = end


def _decode_pdf_string(value):
    if value.startswith(b"\xfe\xff"):
        return value[2:].decode("utf-16-be", errors="replace")
    if value.startswith(b"\xff\xfe"):
        return value[2:].decode("utf-16-le", errors="replace")
    if any(byte >= 128 for byte in value):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return value.decode("cp1252", errors="replace")


def _text_from_pdf_content(content):
    """Extract text operands shown by Tj, TJ, and quote operators."""
    output = []
    array = None
    previous = None
    for token_type, value in _pdf_tokens(content):
        if token_type == "word" and value in {b"BT", b"ET"}:
            previous = None
            array = None
            continue
        if token_type == "word" and value == b"TJ" and array is not None:
            pieces = []
            for item in array:
                if isinstance(item, bytes):
                    try:
                        if float(item) <= -100 and pieces:
                            pieces.append(" ")
                    except ValueError:
                        pass
                else:
                    pieces.append(item)
            output.append("".join(pieces))
            array = None
        elif token_type == "array_start":
            array = []
        elif token_type == "array_end":
            pass
        elif array is not None and token_type == "string":
            array.append(_decode_pdf_string(value))
        elif array is not None and token_type == "word":
            array.append(value)
        elif token_type == "word" and value in {b"Tj", b"'", b"\""}:
            if previous is not None:
                output.append(previous)
            previous = None
            array = None
        elif token_type == "string":
            previous = _decode_pdf_string(value)
            continue
        else:
            previous = None
    return "\n".join(output)


def extract_pdf_text(path):
    """Extract selectable text from the supported PDF stream encodings."""
    data = Path(path).read_bytes()
    if not data.startswith(b"%PDF-"):
        raise ValueError(f"{path}: invalid PDF header.")
    if b"/Encrypt" in data[:min(len(data), 2 * 1024 * 1024)]:
        raise ValueError(f"{path}: encrypted PDFs are not supported.")
    text_parts = []
    extracted_bytes = 0
    for dictionary, raw in _pdf_streams(data):
        decoded = _decode_pdf_stream(raw, _pdf_filters(dictionary))
        if decoded is None:
            continue
        extracted_bytes += len(decoded)
        if extracted_bytes > MAX_PDF_STREAM_BYTES:
            raise ValueError(f"{path}: extracted PDF content exceeds the 64 MiB safety limit.")
        text = _text_from_pdf_content(decoded)
        if text.strip():
            text_parts.append(text)
    text = "\n".join(text_parts).strip()
    if not text:
        raise ValueError(
            f"{path}: no extractable text found. It may be scanned/image-only, "
            "encrypted, or use an unsupported PDF font/encoding."
        )
    return text


def read_document(path):
    """Read a supported PDF or UTF-8 text document."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    return path.read_text(encoding="utf-8-sig")


class OllamaClient:
    """Small HTTP client for the locally running Ollama chat API."""

    def __init__(self, model, timeout=180, port=11434):
        self.model = model
        self.timeout = timeout
        self.port = port

    def chat(self, messages):
        """Send a non-streaming chat request and return the assistant message."""
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": [SEARCH_TOOL],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 768},
        }).encode("utf-8")
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.port, timeout=self.timeout
        )
        try:
            connection.request(
                "POST", "/api/chat", body=payload,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = response.read().decode("utf-8")
            if response.status != 200:
                raise RuntimeError(
                    f"Ollama HTTP {response.status}: {body[:1000]}. "
                    "Use an installed model that supports tools (ollama list)."
                )
        except (OSError, http.client.HTTPException) as error:
            raise RuntimeError(
                f"Cannot communicate with local Ollama: {error}. "
                "Ensure Ollama is running on port 11434."
            ) from error
        finally:
            connection.close()
        try:
            data = json.loads(body)
        except json.JSONDecodeError as error:
            raise RuntimeError("Ollama returned invalid JSON.") from error
        if not isinstance(data, dict):
            raise RuntimeError("Ollama returned an invalid response object.")
        if data.get("error"):
            raise RuntimeError(f"Ollama error: {data['error']}")
        if data.get("done") is not True:
            raise RuntimeError("Ollama returned an incomplete response.")
        if data.get("done_reason") == "length":
            raise RuntimeError("Ollama reached its output limit; try a shorter question.")
        message = data.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise RuntimeError("Ollama response is missing an assistant message.")
        return message
