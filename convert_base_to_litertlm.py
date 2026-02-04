import argparse
import os

from ai_edge_torch.generative.examples.gemma3 import gemma3
from ai_edge_torch.generative.layers import kv_cache
from ai_edge_torch.generative.utilities import converter
from ai_edge_torch.generative.utilities.export_config import ExportConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint_dir",
        default="origin/functiongemma-270m-it",
    )
    parser.add_argument(
        "--output_dir",
        default="litertlm_out",
    )
    parser.add_argument(
        "--output_name_prefix",
        default="functiongemma-base",
    )
    parser.add_argument("--prefill_seq_len", type=int, default=256)
    parser.add_argument("--kv_cache_max_len", type=int, default=1024)
    parser.add_argument("--quantize", default="dynamic_int8")
    args = parser.parse_args()

    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    llm_metadata = (
        'start_token: {\n'
        '    token_ids: {\n'
        '        ids: [ 2 ]\n'
        '    }\n'
        '}\n'
        'stop_tokens: {\n'
        '    token_str: "<end_of_turn>"\n'
        '}\n'
        'stop_tokens: {\n'
        '    token_str: "<start_function_response>"\n'
        '}\n'
        'llm_model_type: {\n'
        '    function_gemma: {}\n'
        '}\n'
    )

    metadata_path = os.path.join(output_dir, "base_llm_metadata.textproto")
    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write(llm_metadata)

    tokenizer_model_path = os.path.join(checkpoint_dir, "tokenizer.model")

    print(f"checkpoint_dir: {checkpoint_dir}")
    print(f"output_dir: {output_dir}")
    print(f"tokenizer_model_path: {tokenizer_model_path}")
    print("building pytorch model...")

    pytorch_model = gemma3.build_model_270m(checkpoint_dir)

    export_config = ExportConfig()
    export_config.kvcache_layout = kv_cache.KV_LAYOUT_TRANSPOSED
    export_config.mask_as_input = True

    print("converting to litertlm...")

    converter.convert_to_litert(
        pytorch_model,
        output_path=output_dir,
        output_name_prefix=args.output_name_prefix,
        prefill_seq_len=args.prefill_seq_len,
        kv_cache_max_len=args.kv_cache_max_len,
        quantize=args.quantize,
        export_config=export_config,
        tokenizer_model_path=tokenizer_model_path,
        base_llm_metadata_path=metadata_path,
        output_format="litertlm",
    )

    print("done")


if __name__ == "__main__":
    main()
