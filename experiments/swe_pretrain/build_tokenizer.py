"""Package the audited native general80 identity BPE and four relabelled tool slots."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from sentencepiece import SentencePieceProcessor
from sentencepiece.sentencepiece_model_pb2 import ModelProto

TOOLS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def build(study, dest):
    dest.mkdir(exist_ok=True, parents=True)
    base = study.parent / "hf_model/ailab_slm_0_5b____v2"
    native = study / "tokenizer_lossless/tokenizer.model"
    proto = ModelProto.FromString(native.read_bytes())
    assert len(proto.pieces) == 64509 and proto.normalizer_spec.name == "identity"
    cfg = json.loads((base / "tokenizer_config.json").read_text())
    template = (study / "chat_templates/chat_template.jinja").read_text()
    # Native packing writes BOS by ID. HF chat rendering supplies it once via its
    # standard bos_token template argument, including for generation prompts.
    template = "{{- bos_token | default('') -}}" + template
    # The public synthetic source can declare the same name twice. Preserve both
    # original schemas when reading an archive, keep the serving interface strict.
    duplicate = "or fn.name in ns.names"
    assert template.count(duplicate) == 1
    template = template.replace(
        duplicate, "or (fn.name in ns.names and not (archived_declarations | default(false)))"
    )
    specials = ["<think>", "</think>", *TOOLS]
    for index, spelling in enumerate(TOOLS, 335):
        old = f"[extra_id_{index-85}]"
        assert proto.pieces[index].piece == old
        proto.pieces[index].piece = spelling
        template = template.replace(old, spelling)
    # Tool payloads may quote protocol delimiters. Keep such bytes JSON-recoverable inside calls.
    escape = "'" + chr(92) * 2 + "u003c"
    rules = "".join(" | replace(" + repr(t) + ", " + escape + t[1:] + "')" for t in specials)
    template = template.replace("s | replace('[extra_id_'", "s" + rules + " | replace('[extra_id_'")
    # Expose the team's normalizer and parser with the same reserved spellings.
    original = (study / "chat_templates/protocol.py").read_text()
    api = {"unique", "invalid", "decode", "check", "declarations", "normalize", "parse"}
    functions = [
        ast.get_source_segment(original, n)
        for n in ast.parse(original).body
        if isinstance(n, ast.FunctionDef) and n.name in api
    ]
    assert len(functions) == len(api)
    header = (
        '"""Normalize calls and parse one generated assistant turn."""\n'
        "import json, uuid\nfrom copy import deepcopy\n"
        'START, END, EOT = "<tool_call>", "</tool_call>", "[extra_id_255]"\n'
    )
    (dest / "tool_protocol.py").write_text(header + "\n\n" + "\n\n".join(functions) + "\n")
    (dest / "tokenizer.model").write_bytes(proto.SerializeToString())
    sp = SentencePieceProcessor(model_file=str(dest / "tokenizer.model"))
    for i, s in zip(
        (185, 186, 335, 336, 337, 338, 339, 340),
        (*specials, "[extra_id_254]", "[extra_id_255]"),
        strict=True,
    ):
        assert sp.encode(s) == [i]
        cfg["added_tokens_decoder"][str(i)] = dict(
            content=s, normalized=False, special=True, single_word=False, lstrip=False, rstrip=False
        )
    cfg["additional_special_tokens"] = list(dict.fromkeys(cfg["additional_special_tokens"] + specials))
    cfg["chat_template"] = template
    cfg["auto_map"]["AutoTokenizer"][1] = None
    (dest / "chat_template.jinja").write_text(template)
    (dest / "tokenizer_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
    for name in ("config.json", "configuration_ailab_slm.py", "generation_config.json"):
        copyfile(base / name, dest / name)
    src = (base / "tokenization_ailab_slm.py").read_text()
    old = "self.vocab_file = vocab_file"
    assert src.count(old) == 1
    src = src.replace(
        old,
        'self.vocab_file = vocab_file or os.path.join(kwargs.get("name_or_path", ""), "tokenizer.model")',
    )
    # Make text encoding match the pretraining SentencePiece stream. HF otherwise
    # promotes literal "<s>" in source code to the document boundary ID.
    hf_split = "return super().tokenize(text, **kwargs)"
    assert src.count(hf_split) == 1
    native_split = (
        'if text.startswith(self.bos_token + "[extra_id_254]"):\n'
        "            return [self.bos_token, *self.sp_model.encode(text[len(self.bos_token):], out_type=str)]\n"
        "        return self.sp_model.encode(text, out_type=str)"
    )
    src = src.replace(hf_split, native_split)
    (dest / "tokenization_ailab_slm.py").write_text(src)
    for s in ("e\u0301\r\nx²₁▁", "    a\t!= b\n\n", "①㎜Ａ"):
        assert sp.decode(sp.encode(s)) == s
    copyfile(study / "runs/native_general80/pieces.tsv", dest / "added_pieces.tsv")
    (dest / "release.json").write_text(
        json.dumps(
            dict(
                vocab=sp.vocab_size(),
                padded_vocab=64512,
                input_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                sha256=hashlib.sha256((dest / "tokenizer.model").read_bytes()).hexdigest(),
                template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                slots={str(i): sp.id_to_piece(i) for i in (185, 186, 335, 336, 337, 338, 339, 340)},
                normalization="identity",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    build(a.study.resolve(), a.dest)
