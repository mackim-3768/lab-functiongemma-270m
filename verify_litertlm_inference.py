import argparse
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np
from ai_edge_litert import interpreter
from ai_edge_litert.internal import litertlm_core
from ai_edge_litert.internal import litertlm_header_schema_py_generated as litertlm_schema
from transformers import AutoTokenizer


def _zeros_from_detail(detail: dict) -> np.ndarray:
    shape = detail["shape"].tolist()
    dtype = detail["dtype"]
    return np.zeros(shape, dtype=dtype)


def _build_mask(mask_shape: tuple[int, ...], position: int) -> np.ndarray:
    mask = np.full(mask_shape, -1.0e9, dtype=np.float32)
    mask[..., : position + 1] = 0.0
    return mask


def _decode_step(
    runner,
    input_details: dict,
    token_id: int,
    position: int,
    kv_cache: dict,
) -> dict:
    inputs = {}
    for name, detail in input_details.items():
        if name == "tokens":
            inputs[name] = np.array([[token_id]], dtype=detail["dtype"])
        elif name == "input_pos":
            inputs[name] = np.array([position], dtype=detail["dtype"])
        elif name == "mask":
            inputs[name] = _build_mask(tuple(detail["shape"].tolist()), position)
        else:
            inputs[name] = kv_cache.get(name, _zeros_from_detail(detail))
    return runner(**inputs)


def _extract_function_calls(text: str) -> list[dict]:
    blocks: list[str] = []

    # Primary: official function-call blocks
    blocks.extend(re.findall(r"<start_function_call>\s*(call:.*?)<end_function_call>", text, flags=re.DOTALL))

    # Secondary: some models emit additional calls after <start_function_response>
    blocks.extend(
        re.findall(
            r"<start_function_response>\s*(call:.*?)(?:<end_function_call>|<end_of_turn>|$)",
            text,
            flags=re.DOTALL,
        )
    )

    results: list[dict] = []
    for raw_call in blocks:
        raw_call = raw_call.strip()
        if not raw_call.startswith("call:"):
            continue
        if "{" not in raw_call:
            continue

        pre_brace, args_segment = raw_call.split("{", 1)
        function_name = pre_brace.replace("call:", "").strip()
        arguments: dict[str, object] = {}

        args_content = args_segment.strip()
        if args_content.endswith("}"):
            args_content = args_content[:-1]

        # 1) Extract escaped string arguments: key:<escape>...<escape>
        escaped_pattern = r"(?P<key>[^:,]*?):<escape>(?P<value>.*?)<escape>"
        consumed_spans: list[tuple[int, int]] = []
        for match in re.finditer(escaped_pattern, args_content, flags=re.DOTALL):
            key = match.group("key").strip()
            value = match.group("value")
            arguments[key] = value
            consumed_spans.append((match.start(), match.end()))

        # 2) Remove consumed spans and parse remaining scalars: key:true, key:false, key:123
        if consumed_spans:
            buf = []
            last = 0
            for s, e in sorted(consumed_spans):
                buf.append(args_content[last:s])
                buf.append(" ")
                last = e
            buf.append(args_content[last:])
            remaining = "".join(buf)
        else:
            remaining = args_content

        scalar_pattern = r"(?P<key>[^:,\s]+)\s*:\s*(?P<value>true|false|-?\d+(?:\.\d+)?)"
        for m in re.finditer(scalar_pattern, remaining, flags=re.IGNORECASE):
            key = m.group("key").strip()
            raw = m.group("value").strip().lower()
            if raw == "true":
                value: object = True
            elif raw == "false":
                value = False
            else:
                value = float(raw) if "." in raw else int(raw)
            if key not in arguments:
                arguments[key] = value

        results.append({"function": {"name": function_name, "arguments": arguments}})

    return results


def _resolve_model_path(output_dir: str) -> str:
    base = Path(output_dir)
    direct = base / "model.tflite"
    if direct.exists():
        return str(direct)

    candidates = list(base.rglob("*.tflite"))
    if not candidates:
        litertlm_candidates = list(base.rglob("*.litertlm"))
        if not litertlm_candidates:
            raise FileNotFoundError(f"no .tflite or .litertlm under: {output_dir}")

        litertlm_path = str(sorted(litertlm_candidates)[0])
        extracted_dir = base / "extracted"
        extracted_dir.mkdir(parents=True, exist_ok=True)
        extracted = _extract_litertlm(litertlm_path, str(extracted_dir))

        if "tflite_model_path" not in extracted:
            raise FileNotFoundError(f"no TFLiteModel section found in: {litertlm_path}")
        return extracted["tflite_model_path"]

    candidates.sort(key=lambda p: (p.name != "model.tflite", len(str(p))))
    return str(candidates[0])


def _extract_litertlm(litertlm_path: str, out_dir: str) -> dict[str, str]:
    out = {}

    litertlm_path = os.path.abspath(litertlm_path)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(litertlm_path, "rb") as f:
        f.seek(litertlm_core.HEADER_END_LOCATION_BYTE_OFFSET)
        header_end_offset = int.from_bytes(f.read(8), "little")

        f.seek(litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
        header_buf = f.read(header_end_offset - litertlm_core.HEADER_BEGIN_BYTE_OFFSET)

        meta = litertlm_schema.LiteRTLMMetaData.GetRootAs(header_buf, 0)
        section_meta = meta.SectionMetadata()
        if section_meta is None:
            return out

        def _write_file(path: str, data: bytes) -> None:
            with open(path, "wb") as wf:
                wf.write(data)

        for idx in range(section_meta.ObjectsLength()):
            section_obj = section_meta.Objects(idx)
            if section_obj is None:
                continue

            begin = int(section_obj.BeginOffset())
            end = int(section_obj.EndOffset())
            dtype = int(section_obj.DataType())
            if end <= begin:
                continue

            f.seek(begin)
            payload = f.read(end - begin)
            meta_items: dict[str, str] = {}

            if dtype == litertlm_schema.AnySectionDataType.TFLiteModel:
                filename = "model.tflite"
                tflite_path = os.path.join(out_dir, filename)
                _write_file(tflite_path, payload)
                out["tflite_model_path"] = tflite_path
            elif dtype == litertlm_schema.AnySectionDataType.SP_Tokenizer:
                sp_path = os.path.join(out_dir, "tokenizer.model")
                _write_file(sp_path, payload)
                out["sp_tokenizer_path"] = sp_path
            elif dtype == litertlm_schema.AnySectionDataType.HF_Tokenizer_Zlib:
                if len(payload) < 8:
                    continue
                uncompressed_size = int.from_bytes(payload[:8], "little")
                decompressed = zlib.decompress(payload[8:])
                if uncompressed_size and len(decompressed) != uncompressed_size:
                    pass
                tok_path = os.path.join(out_dir, "tokenizer.json")
                _write_file(tok_path, decompressed)
                out["hf_tokenizer_json_path"] = tok_path
            elif dtype == litertlm_schema.AnySectionDataType.LlmMetadataProto:
                md_path = os.path.join(out_dir, "llm_metadata.pb")
                _write_file(md_path, payload)
                out["llm_metadata_pb_path"] = md_path

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", default="origin/functiongemma-270m-it")
    parser.add_argument("--output_dir", default="litertlm_out")
    parser.add_argument("--model_path", default="")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parser.parse_args()

    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    output_dir = os.path.abspath(args.output_dir)
    model_path = os.path.abspath(args.model_path) if args.model_path else _resolve_model_path(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)

    tool_schema = {
        "type": "function",
        "function": {
            "name": "respond_json",
            "description": "Responds with a JSON payload.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ok": {
                        "type": "boolean",
                        "description": "Success flag.",
                    },
                    "message": {
                        "type": "string",
                        "description": "Human readable message.",
                    },
                },
                "required": ["ok", "message"],
            },
        },
    }

    user_prompt = "Call respond_json with ok and message. Return only one function call."
    messages = [
        {
            "role": "developer",
            "content": "Current date and time given in YYYY-MM-DDTHH:MM:SS format: 2026-02-04T22:00:00\nDay of week is Wednesday\nYou are a model that can do function calling with the following functions\nReturn only <start_function_call> blocks.",
        },
        {"role": "user", "content": user_prompt},
    ]

    applied = tokenizer.apply_chat_template(
        messages,
        tools=[tool_schema],
        tokenize=True,
        add_generation_prompt=True,
    )

    prompt_ids: list[int]
    if hasattr(applied, "__getitem__") and "input_ids" in applied:
        input_ids = applied["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if isinstance(input_ids, (list, tuple)) and input_ids and isinstance(input_ids[0], (list, tuple)):
            input_ids = input_ids[0]
        prompt_ids = [int(x) for x in list(input_ids)]
    elif isinstance(applied, (list, tuple)):
        prompt_ids = [int(x) for x in list(applied)]
    else:
        raise TypeError(f"unexpected apply_chat_template output type: {type(applied)}")

    print(f"model_path: {model_path}")
    print(f"checkpoint_dir(tokenizer): {checkpoint_dir}")
    print(f"prompt_ids_len: {len(prompt_ids)}")
    print(f"prompt_ids_head: {prompt_ids[:32]}")

    interp = interpreter.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    runner = interp.get_signature_runner("decode")
    input_details = runner.get_input_details()

    kv_cache: dict[str, np.ndarray] = {}
    position = 0
    for token_id in prompt_ids:
        outputs = _decode_step(runner, input_details, int(token_id), position, kv_cache)
        kv_cache = {k: v for k, v in outputs.items() if k.startswith("kv_cache_")}
        position += 1

    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos_ids.add(int(tokenizer.eos_token_id))
        elif isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids |= {int(x) for x in tokenizer.eos_token_id}

    stop_ids: set[int] = set(eos_ids)
    for tok in ("<end_of_turn>", "<start_function_response>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(int(tid))

    generated_ids: list[int] = []
    last_logits = outputs.get("logits")

    for _ in range(args.max_new_tokens):
        if last_logits is None:
            break
        next_token = int(np.argmax(last_logits[0, 0]))
        generated_ids.append(next_token)
        if stop_ids and next_token in stop_ids:
            break
        outputs = _decode_step(runner, input_details, next_token, position, kv_cache)
        kv_cache = {k: v for k, v in outputs.items() if k.startswith("kv_cache_")}
        last_logits = outputs.get("logits")
        position += 1

    full_ids = prompt_ids + generated_ids
    decoded = tokenizer.decode(full_ids, skip_special_tokens=False)

    calls = _extract_function_calls(decoded)

    if not calls:
        primary_blocks = re.findall(r"<start_function_call>\s*(call:.*?)<end_function_call>", decoded, flags=re.DOTALL)
        print(f"debug: primary_blocks={len(primary_blocks)}")
        if primary_blocks:
            print(f"debug: first_block_repr={primary_blocks[0][:300]!r}")

    print("--- decoded ---")
    print(decoded)
    print("--- calls_json ---")
    print(json.dumps(calls, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
