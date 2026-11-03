from mindspeed.features_manager.feature import MindSpeedFeature


class HybridLayerPatternFeature(MindSpeedFeature):

    def __init__(self):
        super().__init__('hybrid-layer-pattern', optimization_level=0)

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument('--hybrid-layer-pattern', type=str, default=None,
                           help='Per-layer attention pattern over --num-layers layers, one char per layer '
                                '(0-based): f=full attention, s=sliding window (--sliding-window size), '
                                'c=gated short conv (LFM2/LFM3 family; needs --conv-ffn-hidden-size). '
                                'E.g. "sssssfsssssf" = [swa x5, full] x2, "ccsfccsfccsf" = d1-tri.')
        group.add_argument('--conv-ffn-hidden-size', type=int, default=None,
                           help='FFN hidden size for conv (c) layers of --hybrid-layer-pattern: per-layer '
                                'iso-param compensation (conv mixer block is lighter than a GQA block).')
        group.add_argument('--conv-kernel-size', type=int, default=7,
                           help='Kernel size of the gated short conv (LFM3 uses 7).')

    def validate_args(self, args):
        if not args.hybrid_layer_pattern:
            return
        pattern = args.hybrid_layer_pattern
        if len(pattern) != args.num_layers:
            raise AssertionError(
                '--hybrid-layer-pattern length ({}) must equal --num-layers ({}).'.format(
                    len(pattern), args.num_layers))
        unsupported = set(pattern) - {'f', 's', 'c'}
        if unsupported:
            raise AssertionError(
                '--hybrid-layer-pattern got unsupported chars {} (supported: f=full, s=sliding-window, c=conv).'.format(
                    sorted(unsupported)))
        if 's' in pattern and not args.sliding_window:
            raise AssertionError("--hybrid-layer-pattern 's' layers require --sliding-window to set the window size.")
        if 'c' in pattern:
            if not args.conv_ffn_hidden_size:
                raise AssertionError(
                    "--hybrid-layer-pattern 'c' layers require --conv-ffn-hidden-size "
                    "(per-layer iso-param compensation; e.g. 4480 for h1024/ffn4096 d-group).")
            if args.conv_kernel_size < 2:
                raise AssertionError('--conv-kernel-size must be >= 2.')

    def register_patches(self, patch_manager, args):
        # Layer wiring lives in the (already-patched) TransformerBlock._build_layers;
        # window selection in CustomDotProductAttentionImpl.forward. No new patch needed.
        return
