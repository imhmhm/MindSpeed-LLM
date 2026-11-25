"""Compare the native middle-half residual update to independent, explicit scaling."""
import torch
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from experiments.decoder_loop import parity


def check_tied(model):
    from experiments.decoder_loop.middle_residual_spec import get_half_add
    layers=model.decoder.layers
    for i,layer in enumerate(layers):
        for fn in (layer.self_attn_bda,layer.mlp_bda):
            if (fn is get_half_add)!=(i in (1,2)):
                raise ValueError(f'Incorrect residual scaling for physical layer {i+1}')
    # Inputs, residuals and incoming gradients are quantized before the FP32 reference.
    gen=torch.Generator().manual_seed(3668)
    update,residual,dy=[torch.randn(1024,256,generator=gen).bfloat16() for _ in range(3)]
    x,r=[a.npu().requires_grad_() for a in (update,residual)]
    output=layers[1].self_attn_bda(True,False)((x,None),r,0.)
    output.backward(dy.npu())
    expected=[(residual.float()+0.5*update.float()).bfloat16(),0.5*dy,dy]
    errors={}
    for key,actual,ref in zip(('output','update_grad','residual_grad'),(output,x.grad,r.grad),expected):
        actual=actual.detach().cpu().float()
        errors[key]=float((actual-ref.float()).abs().max())
        torch.testing.assert_close(actual,ref.float(),rtol=0,atol=0)
    return dict(half_add_max_abs=errors,scaled_physical_layers_one_based=[2,3])


def explicit_reference(replica):
    def get_explicit(training,fused):
        ordinary=get_bias_dropout_add(training,fused)
        def apply(pair,residual,dropout):
            update,bias=pair
            assert bias is None
            return ordinary((0.5*update,None),residual,dropout)
        return apply
    for i,layer in enumerate(replica.decoder.layers):
        factory=get_explicit if i in (1,2) else get_bias_dropout_add
        layer.self_attn_bda=factory
        layer.mlp_bda=factory


if __name__=='__main__':
    parity.main(check_tied=check_tied,configure_reference=explicit_reference)
