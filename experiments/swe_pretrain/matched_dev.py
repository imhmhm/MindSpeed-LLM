"""Select Flash Dev from the training renderer, independently of the dataset reader."""

VIEWS = {"ailab": "local", "copy": "original"}
# The upstream checkpoint has no local training recipe. Pin the audited release.
PUBLISHED = dict(
    kind="copy", bos=32754, eos=32755,
    template_sha256="9adcdef6dad006ab2991e1c95aaca9d882e4fdf5037bdfd70137ce7abd5754e8",
    tokenizer_sha256="2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937",
)


def training_view(kind):
    return VIEWS[kind]


def check_dev(train, dev):
    kind = train["kind"]
    if dev["kind"] != kind or dev["view"] != training_view(kind):
        raise ValueError("Flash Dev must use the training tokenizer and renderer")
    for key in ("template_sha256", "tokenizer_sha256", "bos", "eos"):
        if dev[key] != train[key]:
            raise ValueError("Flash Dev differs from training: " + key)
    if (dev["docs"], dev["args_bytes"], dev["calls"], dev["rejected"]) != (495, 6968299, 16386, 0):
        raise ValueError("Unexpected Flash Dev population")


def check_checkpoint(recipe, arm, kind, dev):
    if arm == "published":
        check_dev(PUBLISHED, dev)
        return
    train = recipe["train"]
    if recipe["arm"] != arm or train.get("kind", "ailab") != kind:
        raise ValueError("Wrong model or tokenizer for this checkpoint")
    if "kind" in train:
        check_dev(train, dev)
    elif dev.get("view", "legacy") != "legacy" or dev["tokenizer_sha256"] != train["tokenizer_sha256"]:
        raise ValueError("Legacy checkpoints require their own native Dev stream")
