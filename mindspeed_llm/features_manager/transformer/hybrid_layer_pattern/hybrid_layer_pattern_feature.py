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
        group.add_argument('--conv-cascade', type=str, default=None,
                           help='Structure-variant arm: replace the single k conv in (c) layers with a '
                                'cascade of two k=4 stages (k4k4; effective kernel 7, 8H params/layer '
                                'instead of 7H, +0.003%% over d1 — iso-param band). Composed kernel '
                                'wf[j]=sum_i w1[i]w2[j-i] reproduces k7 pointwise, but training '
                                'trajectories differ: loss is NOT directly comparable to a0. '
                                'Requires --conv-kernel-size 7 (halo/iso-param anchor to the '
                                'effective kernel). Fast path needs CONV_CASCADE_IMPL=fla env '
                                '(fla-npu isolated env); default aclnn k4 x2 runs anywhere.')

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
        if args.conv_cascade and 'c' not in pattern:
            raise AssertionError('--conv-cascade needs (c) conv layers in --hybrid-layer-pattern.')
        if 'c' in pattern:
            if not args.conv_ffn_hidden_size:
                raise AssertionError(
                    "--hybrid-layer-pattern 'c' layers require --conv-ffn-hidden-size "
                    "(per-layer iso-param compensation; e.g. 4480 for h1024/ffn4096 d-group).")
            if args.conv_kernel_size < 2:
                raise AssertionError('--conv-kernel-size must be >= 2.')
            if args.conv_cascade:
                if args.conv_cascade != 'k4k4':
                    raise AssertionError(
                        "--conv-cascade supports k4k4 only (got '{}').".format(args.conv_cascade))
                if args.conv_kernel_size != 7:
                    raise AssertionError(
                        '--conv-cascade k4k4 requires --conv-kernel-size 7 (effective kernel '
                        'anchor for halo and iso-param; got {}).'.format(args.conv_kernel_size))

    def register_patches(self, patch_manager, args):
        # Layer wiring lives in the (already-patched) TransformerBlock._build_layers;
        # window selection in CustomDotProductAttentionImpl.forward. No new patch needed.
        return
