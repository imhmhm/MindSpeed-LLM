"""Shape contracts shared by the SWE trainer, checkpoint checks and evaluation."""

# Before the recipe recorded ffn_hidden_size these were the actual model widths,
# even when an older launcher passed a different value to Megatron.
LEGACY_FFN = {"d2": 680, "inkling": 576}


def checked_width(width):
    if type(width) is not int or width <= 0:
        raise ValueError(f"ffn-hidden-size must be a positive integer, got {width!r}")
    return width


def recipe_width(recipe):
    return checked_width(recipe.get("ffn_hidden_size", LEGACY_FFN[recipe["arm"]]))


def checkpoint_width(checkpoint, recipe, requested=None):
    """Check every projection before accepting even a completed or resumed run."""
    width = recipe_width(recipe)
    if requested is not None and width != requested:
        raise ValueError(f"Requested FFN {requested}, checkpoint recipe has FFN {width}")
    if "ffn_hidden_size" in recipe and checkpoint["args"].ffn_hidden_size != width:
        raise ValueError("Checkpoint ffn-hidden-size differs from recipe")
    shapes = ({"ff": (2 * width, 512), "down": (512, width)} if recipe["arm"] == "d2" else
              {"gate_proj": (width, 512), "up_proj": (width, 512), "down_proj": (512, width)})
    for layer in range(12):
        for name, expected in shapes.items():
            key = f"backbone.layers.{layer}.{name}.weight"
            weight = checkpoint["model"].get(key)
            if weight is None or tuple(weight.shape) != expected:
                raise ValueError(f"FFN checkpoint mismatch at {key}, expected {expected}")
    return width


# Other structural switches describe the custom 22M backbones. Reject changes
# that would otherwise only change the Megatron arguments saved in the checkpoint.
FIXED = dict(
    num_layers=12, hidden_size=512, num_attention_heads=8, num_query_groups=2,
    kv_channels=64, group_query_attention=True, normalization="RMSNorm",
    swiglu=True, add_bias_linear=False, hidden_dropout=0.0, attention_dropout=0.0,
    position_embedding_type="rope",
)


def validate_architecture(args):
    for key, expected in FIXED.items():
        actual = getattr(args, key, None)
        if actual != expected:
            flag = "disable-bias-linear" if key == "add_bias_linear" else key.replace("_", "-")
            value = not expected if key == "add_bias_linear" else expected
            raise ValueError(f"SWE 22M requires {flag}={value}. This setting is fixed in the backbone.")
    return checked_width(args.ffn_hidden_size)


def reject_rotary_override(argv):
    if any(arg.split("=", 1)[0] in ("--rotary-base", "--rotary-percent") for arg in argv):
        raise ValueError("SWE does not use Megatron rotary-base/rotary-percent. D2 uses d2_layout.rope_bases().")
