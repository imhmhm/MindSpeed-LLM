"""Role and copy weights, ordered like the public nine-category tagger; slot 9 masks cross-document BOS."""


def role_weights(progress):
    decay = min(1.0, max(0.0, (progress - 0.6) / 0.4))
    context = 1 - 0.85 * decay
    calibration = min(1.0, max(0.0, (progress - 0.65) / 0.2))
    return [
        0.11 * context,
        0.04 * context,
        0.28 * context,
        0.20 * context,
        0.28 * context,
        0.36 * context,
        1.24 - 0.24 * calibration,
        0.96 + 0.04 * calibration,
        0.42 * (1 - 0.5 * decay),
        0.0,
    ]


def valid_categories(ids, targets, categories):
    """The author masks either side of EOS, ineligible targets and the row's last prediction."""
    invalid = (ids == 2) | (targets == 2) | (targets == 1)
    invalid[-1] = True
    return categories.masked_fill(invalid, 9)


def auxiliary_scale(progress):
    return min(1.0, max(0.0, (0.65 - progress) / (0.65 - 0.12)))


def conjugate_map(model_path):
    """Escape-pair graph over native BPE surfaces. Special/control rows do not participate."""
    import re
    from sentencepiece import SentencePieceProcessor
    from sentencepiece.sentencepiece_model_pb2 import ModelProto

    p = ModelProto.FromString(model_path.read_bytes())
    sp = SentencePieceProcessor(model_proto=p.SerializeToString())
    pieces = {}
    for i, entry in enumerate(p.pieces):
        if entry.type == 6:  # BYTE
            pieces.setdefault(bytes([int(entry.piece[3:5], 16)]), i)
    for i, entry in enumerate(p.pieces):
        if entry.type == 1:  # NORMAL
            pieces[sp.id_to_piece(i).encode()] = i

    def escaped(s):
        for old, new in (
            (b"\\", b"\\\\"),
            (b'"', b'\\"'),
            (b"\n", b"\\n"),
            (b"\r", b"\\r"),
            (b"\t", b"\\t"),
        ):
            s = s.replace(old, new)
        return s

    edges = {
        i: pieces[escaped(s)] for s, i in pieces.items() if escaped(s) != s and escaped(s) in pieces
    }
    dsts = set(edges.values())
    phi = [-1] * len(p.pieces)
    for i, j in sorted(edges.items()):
        if i not in dsts and phi[i] == phi[j] == -1:
            phi[i], phi[j] = j, i
    for i, j in sorted(edges.items()):
        if i in dsts and phi[j] == -1:
            phi[j] = i
    for s, i in pieces.items():
        if phi[i] == -1 and re.fullmatch(rb"(?:[\r\n]+ *)?[0-9]{1,6}\t", s):
            phi[i] = pieces.get(b"\\n", -1)
    return phi
