"""NineToothed source template for the two actual Qwen vision widths."""
import functools

import ninetoothed as nt
from ninetoothed import Tensor
import ninetoothed.language as ntl


def arrange(x, weight, bias, out, tile):
    x = x.tile((1, tile))
    x.dtype = x.dtype.squeeze(0)
    out = out.tile((1, tile))
    out.dtype = out.dtype.squeeze(0)
    weight = weight.tile((tile,)).unsqueeze(0).expand(x.shape)
    bias = bias.tile((tile,)).unsqueeze(0).expand(x.shape)
    return x, weight, bias, out


def apply(x, weight, bias, out):
    data = x
    data = data.to(ntl.float32)
    gamma = weight
    beta = bias
    gamma = gamma.to(ntl.float32)
    beta = beta.to(ntl.float32)
    lane = ntl.arange(0, 256)
    mean = ntl.full((256,), 0., ntl.float32)
    m2 = ntl.full((256,), 0., ntl.float32)
    count = ntl.full((256,), 0., ntl.float32)
    for chunk in ntl.static_range(0, CHUNKS):
        for item in ntl.static_range(0, 4):
            index = (chunk * 256 + lane) * 4 + item
            valid = index < WIDTH
            value = ntl.gather(data, ntl.minimum(index, WIDTH - 1), 0)
            delta = value - mean
            next_count = count + 1.
            next_mean = ntl.fma(delta, ntl.div_rn(1.,next_count),mean)
            next_m2 = ntl.fma(delta, value-next_mean, m2)
            mean = ntl.where(valid,next_mean,mean)
            m2 = ntl.where(valid,next_m2,m2)
            count = ntl.where(valid,next_count,count)
    # First merge 64 lanes per wave, then the four wave leaders.
    for level in ntl.static_range(0, 8):
        offset = (32 >> (level % 6)) if level < 6 else (128 >> (level - 6))
        peer = lane ^ offset
        a = ntl.gather(mean,peer,0)
        ma = ntl.gather(m2,peer,0)
        ca = ntl.gather(count,peer,0)
        total = ca + count
        inv = ntl.div_rn(1.,total)
        na = ca * inv
        nb = count * inv
        diff = mean - a
        mean = ntl.fma(na,a,nb*mean)
        m2 = ntl.fma(diff*diff*ca,nb,ma+m2)
        count = total
    row_mean = ntl.sum(ntl.where(lane==0,mean,0.),0)
    row_m2 = ntl.sum(ntl.where(lane==0,m2,0.),0)
    invstd = ntl.rsqrt(ntl.div_rn(row_m2,WIDTH)+1.e-6)
    out = ntl.fma(gamma,invstd*(data-row_mean),beta)


def make(width, outdir):
    tile=1 << (width-1).bit_length()
    x=lambda:Tensor(shape=(None,width),dtype=nt.bfloat16)
    w=lambda:Tensor(shape=(width,),dtype=nt.bfloat16)
    return nt.make(functools.partial(arrange,tile=tile), apply,(x(),w(),w(),x()),caller="hip",
                   output_dir=outdir, archs=["gfx936"],kernel_name=f"h3_vision_welford_{width}",num_warps=4,num_stages=1)
