"""Compare literal controls with document separators on the source and experimental HF exports."""

import argparse
import json
from pathlib import Path
import sentencepiece as spm
from transformers import AutoTokenizer


def audit(orig, release):
    sp = spm.SentencePieceProcessor(model_file=str(release / "tokenizer.model"))
    assert sp.is_control(1) and sp.is_control(2) and sp.bos_id() == 1 and sp.eos_id() == 2
    assert (orig / "tokenizer.model").read_bytes() == (release / "tokenizer.model").read_bytes()
    texts = ["<s>", "</s>", 'print("<s> </s>")', "[extra_id_254]user\nhello[extra_id_255]"]
    test = {s: sp.encode(s) for s in texts}
    for s, ids in test.items():
        assert not set(ids) & {1, 2} and sp.decode(ids) == s
    result = {"sentencepiece": test}
    for name, path in [("source", orig), ("r2", release)]:
        for fast in (False, True):
            try:
                hf = AutoTokenizer.from_pretrained(
                    path, trust_remote_code=True, use_fast=fast, local_files_only=True
                )
                enc = {s: hf.encode(s, add_special_tokens=False) for s in texts}
                chat = [{"role": "user", "content": "code: <s> </s> [extra_id_254]"}]
                rendered = hf.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
                chat_ids = hf.apply_chat_template(
                    chat, tokenize=True, add_generation_prompt=False, return_dict=False
                )
                if hasattr(chat_ids, "keys"):
                    chat_ids = chat_ids["input_ids"]
                result[f"{name}_{fast}"] = dict(
                    loaded=type(hf).__name__,
                    is_fast=hf.is_fast,
                    encoded=enc,
                    with_specials=hf.encode(texts[2], add_special_tokens=True),
                    chat_interior_bos=chat_ids.count(1),
                    chat_interior_eos=chat_ids.count(2),
                    chat_matches_sentencepiece=chat_ids == sp.encode(rendered),
                )
            except Exception as exc:
                raise RuntimeError(f"Failed {name} tokenizer, use_fast={fast}") from exc
            print(name, fast, result[f"{name}_{fast}"], flush=True)
    assert result["r2_False"]["encoded"] == test
    assert result["r2_False"]["chat_matches_sentencepiece"]
    assert result["r2_False"]["chat_interior_bos"] == result["r2_False"]["chat_interior_eos"] == 0
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "release", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.source, a.release), indent=2))
