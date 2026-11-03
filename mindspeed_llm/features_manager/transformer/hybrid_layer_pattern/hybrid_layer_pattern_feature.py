from mindspeed.features_manager.feature import MindSpeedFeature


class HybridLayerPatternFeature(MindSpeedFeature):

    def __init__(self):
        super().__init__('hybrid-layer-pattern', optimization_level=0)

    def register_args(self, parser):
        group = parser.add_argument_group(title=self.feature_name)
        group.add_argument('--hybrid-layer-pattern', type=str, default=None,
                           help='Per-layer attention pattern over --num-layers layers, one char per layer '
                                '(0-based): f=full attention, s=sliding window (--sliding-window size). '
                                'E.g. "sssssfsssssf" = [swa x5, full] x2. Mixing chars g (GDN) / c (conv) '
                                'is not supported yet.')

    def validate_args(self, args):
        if not args.hybrid_layer_pattern:
            return
        pattern = args.hybrid_layer_pattern
        if len(pattern) != args.num_layers:
            raise AssertionError(
                '--hybrid-layer-pattern length ({}) must equal --num-layers ({}).'.format(
                    len(pattern), args.num_layers))
        unsupported = set(pattern) - {'f', 's'}
        if unsupported:
            raise AssertionError(
                '--hybrid-layer-pattern got unsupported chars {} (supported: f=full, s=sliding-window).'.format(
                    sorted(unsupported)))
        if 's' in pattern and not args.sliding_window:
            raise AssertionError("--hybrid-layer-pattern 's' layers require --sliding-window to set the window size.")

    def register_patches(self, patch_manager, args):
        # Layer wiring lives in the (already-patched) TransformerBlock._build_layers;
        # window selection in CustomDotProductAttentionImpl.forward. No new patch needed.
        return
