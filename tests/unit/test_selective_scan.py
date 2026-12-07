import jax
import jax.numpy as jnp
import pytest
from models.selective_scan import selective_scan


@pytest.mark.parametrize("mode", ["sequential", "associative", "chunked"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_scan_parity(mode, dtype):
    keys = jax.random.split(jax.random.PRNGKey(42), 6)
    dt = jax.random.uniform(keys[0], (2, 11, 4), minval=.01, maxval=.3).astype(dtype)
    A = -jax.random.uniform(keys[1], (4, 3), minval=.1, maxval=2)
    B = jax.random.normal(keys[2], (2, 11, 3)).astype(dtype)
    C = jax.random.normal(keys[3], (2, 11, 3)).astype(dtype)
    x = jax.random.normal(keys[4], (2, 11, 4)).astype(dtype)
    h = jax.random.normal(keys[5], (2, 4, 3))
    valid = jnp.array([[1]*9+[0]*2, [0,1,1,0,1,1,1,1,1,1,1]], dtype=bool)
    def run(dt, A, B, C, x, mode):
        return selective_scan(dt, A, B, C, x, valid, mode=mode,
                              chunk_size=4, initial_state=h)
    ref = run(dt,A,B,C,x,"reference")
    got = jax.jit(lambda *args: run(*args,mode))(dt,A,B,C,x)
    for a,b in zip(ref,got):
        assert jnp.allclose(a,b,rtol=2e-5,atol=2e-5)
    # Differentiate FP32 inputs to avoid BF16 gradient rounding.
    args = tuple(v.astype(jnp.float32) for v in (dt,A,B,C,x))
    def loss(*args, mode):
        y, h = run(*args,mode)
        return jnp.mean(y*y)+jnp.mean(h*h)
    grad = lambda m: jax.grad(lambda *a: loss(*a,mode=m), argnums=(0,1,2,3,4))(*args)
    for a,b in zip(grad("reference"),grad(mode)):
        assert jnp.allclose(a,b,rtol=1e-4,atol=2e-5)


@pytest.mark.parametrize("mode", ["reference","sequential","associative","chunked"])
def test_streaming_and_padding(mode):
    dt = jnp.full((1,9,2), .1)
    A = -jnp.ones((2,3))
    B = C = jnp.ones((1,9,3))
    x = jnp.arange(18,dtype=jnp.float32).reshape(1,9,2)
    valid = jnp.ones((1,9),dtype=bool)
    def part(a,b,h=None):
        return selective_scan(dt[:,a:b],A,B[:,a:b],C[:,a:b],x[:,a:b],
                              valid[:,a:b],mode=mode,chunk_size=4,initial_state=h)
    y,h = part(0,9)
    y1,h1 = part(0,5)
    y2,h2 = part(5,9,h1)
    assert jnp.allclose(y,jnp.concatenate([y1,y2],axis=1),atol=1e-5)
    assert jnp.allclose(h,h2,atol=1e-5)
    _,held = selective_scan(dt,A,B,C,x,jnp.zeros_like(valid),mode=mode,initial_state=h)
    assert jnp.array_equal(held,h)


@pytest.mark.parametrize("mode", ["reference","sequential","associative","chunked"])
def test_document_reset(mode):
    dt = jnp.full((1,9,2), .1)
    A = -jnp.ones((2,3))
    B = C = jnp.ones((1,9,3))
    x = jnp.arange(18,dtype=jnp.float32).reshape(1,9,2)
    valid = jnp.ones((1,9),dtype=bool)
    reset = jnp.zeros_like(valid).at[:,5].set(True)
    y,h = selective_scan(dt,A,B,C,x,valid,reset=reset,mode=mode,chunk_size=4)
    z,k = selective_scan(dt[:,5:],A,B[:,5:],C[:,5:],x[:,5:],valid[:,5:],mode=mode,chunk_size=4)
    assert jnp.allclose(y[:,5:],z,atol=1e-5)
    assert jnp.allclose(h,k,atol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32,jnp.bfloat16])
def test_mamba_block_streaming(dtype):
    from models.lmtp_flax import FlaxMambaBlock
    model = FlaxMambaBlock(hidden_size=8,d_state=4,dtype=dtype)
    x = jax.random.normal(jax.random.PRNGKey(1),(1,9,8)).astype(dtype)
    params = model.init(jax.random.PRNGKey(2),x)
    y,h = model.apply(params,x,return_state=True)
    a,s = model.apply(params,x[:,:5],return_state=True)
    b,t = model.apply(params,x[:,5:],initial_state=s,return_state=True)
    assert jnp.allclose(y,jnp.concatenate([a,b],axis=1),atol=2e-3,rtol=2e-3)
    for u,v in zip(h,t):
        assert jnp.allclose(u,v,atol=2e-3,rtol=2e-3)


def test_hybrid_document_isolation():
    from models.lmtp_flax import SlimFlaxModel
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=2,
                         intermediate_size=32,vocab_size=32,max_seq_len=16,
                         ssm_layers=(0,),mamba_d_state=4)
    ids = jnp.array([[1,2,3,4,5,6]])
    reset = jnp.array([[1,0,0,1,0,0]],dtype=bool)
    params = model.init(jax.random.PRNGKey(3),ids)
    y = model.apply(params,ids,document_reset=reset)
    z = model.apply(params,ids.at[:,:3].set(9),document_reset=reset)
    assert jnp.allclose(y[:,3:],z[:,3:],atol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_hybrid_cache_parity(dtype):
    from models.lmtp_flax import SlimFlaxModel
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=2,
                         intermediate_size=32,vocab_size=32,max_seq_len=16,
                         ssm_layers=(0,),mamba_d_state=4,dtype=dtype)
    ids = jnp.array([[1,2,3,4,5,6]])
    params = model.init(jax.random.PRNGKey(5),ids)
    full = model.apply(params,ids)
    a, cache = model.apply(params,ids[:,:3],return_cache=True)
    b, cache2 = model.apply(params,ids[:,3:5],cache=cache,return_cache=True)
    c, cache3 = model.apply(params,ids[:,5:],cache=cache2,return_cache=True)
    tol = 0.02 if dtype == jnp.bfloat16 else 1e-5
    assert jnp.allclose(full,jnp.concatenate([a,b,c],axis=1),atol=tol,rtol=tol)
    assert cache3[0][0].shape == cache[0][0].shape
    assert cache3[1][0].shape[2] == 6
    # Independent sessions: branching from the same immutable prefix.
    d, _ = model.apply(params,ids[:,3:5],cache=cache,return_cache=True)
    assert jnp.allclose(b,d,atol=tol,rtol=tol)
    assert cache[1][0].shape[2] == 3
    with pytest.raises(ValueError):
        model.apply(params,ids,attention_mask=jnp.ones_like(ids),return_cache=True)


@pytest.mark.parametrize("ssm_layers", [(0,), (0,1), ()])
def test_fixed_hybrid_cache(ssm_layers):
    from models.lmtp_flax import SlimFlaxModel
    from models.hybrid_cache import init_cache, make_decode
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=2,
                         intermediate_size=32,vocab_size=32,max_seq_len=8,
                         ssm_layers=ssm_layers,mamba_d_state=4)
    ids = jnp.array([[1,2,3,4,5,6]])
    params = model.init(jax.random.PRNGKey(9),ids)
    full = model.apply(params,ids)
    identity = dict(session_id="test",model_revision="revision")
    cache = init_cache(model,1,6,**identity)
    decode = make_decode(model)
    outputs = []
    shapes = jax.tree_util.tree_map(lambda x:x.shape,cache.layers)
    for i in range(6):
        y,cache = decode(params,ids[:,i:i+1],cache,**identity)
        outputs.append(y)
        assert jax.tree_util.tree_map(lambda x:x.shape,cache.layers) == shapes
    assert cache.position == 6
    assert jnp.allclose(full,jnp.concatenate(outputs,axis=1),atol=2e-5,rtol=2e-5)
    with pytest.raises(ValueError,match="capacity"):
        decode(params,ids[:,:1],cache,**identity)
    with pytest.raises(ValueError,match="identity"):
        decode(params,ids[:,:1],cache,session_id="other",model_revision="revision")


def test_ring_cache_against_local_attention():
    from models.lmtp_flax import FlaxSlimAttention
    model = FlaxSlimAttention(16,2,16)
    x = jax.random.normal(jax.random.PRNGKey(11),(1,9,16))
    window = 3
    pos = jnp.arange(9)
    mask = ((pos[:,None]-pos[None,:]) >= window)[None,None]
    params = model.init(jax.random.PRNGKey(12),x)
    expected = model.apply(params,x,mask=mask)
    cache = (jnp.zeros((1,2,window,8)),jnp.zeros((1,2,window,8)),
             jnp.array(0,jnp.int32),jnp.array(True))
    outputs = []
    for i in range(9):
        y,cache = model.apply(params,x[:,i:i+1],cache=cache,return_cache=True)
        outputs.append(y)
    assert jnp.allclose(expected,jnp.concatenate(outputs,axis=1),atol=2e-5,rtol=2e-5)


def test_cache_budget_and_ring_limits():
    from models.lmtp_flax import SlimFlaxModel
    from models.hybrid_cache import init_cache, make_decode, cache_bytes, capacity_for_budget
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=2,
                         intermediate_size=32,vocab_size=32,max_seq_len=8,
                         ssm_layers=(0,),mamba_d_state=4)
    identity = dict(session_id="test",model_revision="revision")
    budget = cache_bytes(model,1,3,sliding=True)
    assert capacity_for_budget(model,1,budget) == 3
    cache = init_cache(model,1,3,sliding=True,**identity)
    assert sum(x.size*x.dtype.itemsize for x in jax.tree_util.tree_leaves(cache.layers)) == budget
    with pytest.raises(ValueError):
        capacity_for_budget(model,1,0)
    ids = jnp.ones((1,1),jnp.int32)
    params = model.init(jax.random.PRNGKey(0),ids)
    decode = make_decode(model)
    for _ in range(8):
        y,cache = decode(params,ids,cache,**identity)
        assert jnp.all(jnp.isfinite(y))
        assert cache.layers[1][0].shape[2] == 3
    assert cache.position == 8
    with pytest.raises(ValueError,match="capacity"):
        decode(params,ids,cache,**identity)


@pytest.mark.parametrize("kv_heads", [1,2,4])
def test_grouped_cache(kv_heads):
    from models.lmtp_flax import SlimFlaxModel
    from models.hybrid_cache import init_cache, make_decode, cache_bytes
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=4,
                         num_kv_heads=kv_heads,intermediate_size=32,
                         vocab_size=32,max_seq_len=8,ssm_layers=(0,),mamba_d_state=4)
    ids = jnp.array([[1,2,3,4]])
    params = model.init(jax.random.PRNGKey(21),ids)
    full = model.apply(params,ids)
    identity = dict(session_id="gqa",model_revision="test")
    cache = init_cache(model,1,4,**identity)
    assert cache.layers[1][0].shape == (1,kv_heads,4,4)
    assert sum(x.size*x.dtype.itemsize for x in jax.tree_util.tree_leaves(cache.layers)) == cache_bytes(model,1,4)
    decode = make_decode(model)
    outputs = []
    for i in range(4):
        y,cache = decode(params,ids[:,i:i+1],cache,**identity)
        outputs.append(y)
    assert jnp.allclose(full,jnp.concatenate(outputs,axis=1),atol=2e-5,rtol=2e-5)


def test_invalid_grouped_heads():
    from models.lmtp_flax import FlaxSlimAttention
    model = FlaxSlimAttention(16,4,8,num_kv_heads=3)
    with pytest.raises(ValueError):
        model.init(jax.random.PRNGKey(0),jnp.ones((1,2,16)))


@pytest.mark.parametrize("sliding", [False,True])
def test_latent_cache(sliding):
    from models.lmtp_flax import FlaxLatentAttention
    from models.hybrid_cache import init_cache, make_decode, cache_bytes
    from models.lmtp_flax import SlimFlaxModel
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=4,
                         mla_rank=6,intermediate_size=32,vocab_size=32,
                         max_seq_len=8,ssm_layers=(0,),mamba_d_state=4)
    ids = jnp.array([[1,2,3,4,5,6]])
    params = model.init(jax.random.PRNGKey(1),ids)
    identity = dict(session_id="mla",model_revision="test")
    capacity = 3 if sliding else 6
    cache = init_cache(model,1,capacity,sliding=sliding,**identity)
    assert cache.layers[1][0].shape == (1,1,capacity,6)
    assert cache.layers[1][1].shape == (1,1,capacity,4)
    assert sum(x.size*x.dtype.itemsize for x in jax.tree_util.tree_leaves(cache.layers)) == cache_bytes(model,1,capacity,sliding=sliding)
    decode = make_decode(model)
    outputs = []
    for i in range(6):
        y,cache = decode(params,ids[:,i:i+1],cache,**identity)
        assert jnp.all(jnp.isfinite(y))
        outputs.append(y)
    if not sliding:
        assert jnp.allclose(model.apply(params,ids),jnp.concatenate(outputs,axis=1),atol=2e-5,rtol=2e-5)


def test_latent_ring_local_parity():
    from models.lmtp_flax import FlaxLatentAttention
    model = FlaxLatentAttention(16,4,8,6)
    x = jax.random.normal(jax.random.PRNGKey(3),(1,7,16))
    params = model.init(jax.random.PRNGKey(4),x)
    p = jnp.arange(7)
    expected = model.apply(params,x,mask=((p[:,None]-p[None,:])>=3)[None,None])
    cache = (jnp.zeros((1,1,3,6)),jnp.zeros((1,1,3,4)),jnp.array(0,jnp.int32),jnp.array(True))
    ys = []
    for i in range(7):
        y,cache = model.apply(params,x[:,i:i+1],cache=cache,return_cache=True)
        ys.append(y)
    assert jnp.allclose(expected,jnp.concatenate(ys,axis=1),atol=2e-5,rtol=2e-5)


@pytest.mark.parametrize("bits",[4,8])
def test_cache_codec(bits):
    from models.cache_quantization import quantize,dequantize,logical_bytes
    x = jnp.array([[0.,0.,0.,0.,0.],[-2.,-1.,0.,1.,2.]])
    q = jax.jit(lambda x:quantize(x,bits))(x)
    y = dequantize(q,bits,5,jnp.float32)
    assert y.shape == x.shape
    assert jnp.all(jnp.abs(x-y)<=q.scales/2+1e-6)
    assert sum(a.size*a.dtype.itemsize for a in q)==logical_bytes(x.shape,bits)

@pytest.mark.parametrize("bits",[4,8])
@pytest.mark.parametrize("mode",["mha","gqa","mla"])
def test_quantized_ring(bits,mode):
    from models.lmtp_flax import SlimFlaxModel
    from models.hybrid_cache import init_cache,make_decode,cache_bytes
    model = SlimFlaxModel(hidden_size=16,num_layers=2,num_heads=4,
        intermediate_size=32,vocab_size=32,max_seq_len=8,ssm_layers=(0,),
        mamba_d_state=4,num_kv_heads=2 if mode=="gqa" else None,
        mla_rank=5 if mode=="mla" else None)
    ids = jnp.ones((1,1),jnp.int32)
    params = model.init(jax.random.PRNGKey(0),ids)
    identity = dict(session_id="quant",model_revision="test")
    cache = init_cache(model,1,3,sliding=True,bits=bits,**identity)
    assert sum(a.size*a.dtype.itemsize for a in jax.tree_util.tree_leaves(cache.layers))==cache_bytes(model,1,3,sliding=True,bits=bits)
    decode = make_decode(model)
    for i in range(6):
        old = cache
        y,cache = decode(params,ids,cache,**identity)
        assert jnp.all(jnp.isfinite(y))
        for slot in range(3):
            if slot != i%3:
                for a,b in zip(old.layers[1][:2],cache.layers[1][:2]):
                    assert jnp.array_equal(a.codes[:,:,slot],b.codes[:,:,slot])
                    assert jnp.array_equal(a.scales[:,:,slot],b.scales[:,:,slot])
