"""Run a local Qwen3-VL image inference example."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen weights directory")
    parser.add_argument("--image", type=Path, required=True, help="Local image file")
    parser.add_argument("--cache-dir", type=Path, help="Optional Hugging Face cache directory")
    parser.add_argument("--prompt", default="Describe this image.")
    args = parser.parse_args()
    if not args.model.is_dir() or not args.image.is_file():
        parser.error("--model must be a local directory and --image must be a local file")

    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    load_options = {"local_files_only": True, "cache_dir": args.cache_dir}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype="auto", device_map="auto", **load_options)
    processor = AutoProcessor.from_pretrained(args.model, **load_options)

    with Image.open(args.image) as image:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")},
            {"type": "text", "text": args.prompt},
        ]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt")
    inputs = inputs.to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids = generated_ids[:, inputs.input_ids.shape[1]:]
    print(processor.batch_decode(generated_ids, skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False))


if __name__ == "__main__":
    main()
