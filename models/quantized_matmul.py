"""NumPy reference for x @ packed Flax kernel (input, output)."""
import numpy as np

def quantized_matmul(x, weight, *, row_block=128, bias=None):
    x=np.asarray(x,dtype=np.float32)
    rows,cols=weight.shape
    g,bits=weight.group_size,weight.bits
    if min(rows,cols,g,row_block)<=0 or g%2 or bits not in (4,8):
        raise ValueError("Invalid packed matrix")
    groups=(cols+g-1)//g
    if weight.codes.shape!=(rows,groups,g*bits//8) or weight.scales.shape!=(rows,groups,1):
        raise ValueError("Invalid packed shapes")
    if weight.codes.dtype!=(np.uint8 if bits==4 else np.int8) or weight.scales.dtype!=np.float32:
        raise ValueError("Invalid packed dtype")
    if x.ndim<1 or x.shape[-1]!=rows:
        raise ValueError("Input dimension mismatch")
    flat=x.reshape(-1,rows)
    out=np.zeros((flat.shape[0],cols),np.float32)
    for j in range(groups):
        start=j*g
        width=min(g,cols-start)
        for i in range(0,rows,row_block):
            end=min(i+row_block,rows)
            c=weight.codes[i:end,j]
            if bits==4:
                u=np.stack((c&15,c>>4),axis=-1).reshape(end-i,g)
                q=u.astype(np.int16)-8
            else:
                q=c
            block=q[:,:width].astype(np.float32)*weight.scales[i:end,j]
            out[:,start:start+width]+=flat[:,i:end]@block
    if bias is not None:
        b=np.asarray(bias,dtype=np.float32)
        if b.shape!=(cols,):
            raise ValueError("Invalid bias")
        out+=b
    return out.reshape(x.shape[:-1]+(cols,))
