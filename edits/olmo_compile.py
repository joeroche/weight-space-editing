import re, random, torch

def parse(p):
    parts=re.split(r'\n[A-E]\.\s+',p.strip().removesuffix('Answer with only the letter.').strip())
    return parts[0].strip(),tuple(x.strip() for x in parts[1:])

def group(rows):
    groups={}
    for r in rows:
        s,o=parse(r['prompt'])
        groups.setdefault((s,tuple(sorted(o))),[]).append(r)
    return list(groups.values())

def encode(tok,p):
    return tok.encode(tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True)+'The answer is',add_special_tokens=False)

def letters(tok):
    return [tok.encode(' '+x,add_special_tokens=False)[-1] for x in 'ABCDE']

def select_rows(rows,tok):
    groups=group(rows)
    random.Random(513).shuffle(groups)
    chosen=[]
    cost=0
    for g in groups:
        n=len(parse(g[0]['prompt'])[1])
        if not 3<=n<=5:
            continue
        group_cost=max(len(encode(tok,r['prompt'])) for r in g)*len(g)
        if cost+group_cost>8200 or len(chosen)+len(g)>100:
            continue
        chosen.extend(g)
        cost+=group_cost
    return chosen

def batches(rows,tok,dev,b=16):
    seq=[encode(tok,r['prompt']) for r in rows]
    order=sorted(range(len(rows)),key=lambda i:len(seq[i]))
    for j in range(0,len(rows),b):
        ix=order[j:j+b]
        n=len(seq[ix[-1]])
        x=torch.tensor([seq[i]+[0]*(n-len(seq[i])) for i in ix],device=dev)
        end=torch.tensor([len(seq[i])-1 for i in ix],device=dev)
        yield ix,x,(torch.arange(len(ix),device=dev),end)

def align(rows):
    m=torch.zeros(len(rows),5,dtype=torch.bool)
    a=torch.zeros(len(rows),5,dtype=torch.long)
    gs={}
    for i,r in enumerate(rows):
        s,o=parse(r['prompt'])
        so=tuple(sorted(o))
        m[i,:len(o)]=True
        a[i]=torch.tensor([o.index(x) for x in so]+list(range(len(o),5)))
        gs.setdefault((s,so),[]).append(i)
    return m,a,list(gs.values())

def centered(z,m):
    return (z-(z*m).sum(-1,keepdim=True)/m.sum(-1,keepdim=True))*m

def teacher(rows,z):
    m,a,gs=align(rows)
    u=centered(z,m).gather(1,a)
    for g in gs:
        u[g]=u[g].mean(0)
    return u.gather(1,a.argsort(1))

def rotate(x,c,s):
    a,b=x.chunk(2,-1)
    return x*c+torch.cat([-b,a],-1)*s

def parts(model,i,x,h,end):
    att=model.model.layers[i].self_attn
    B,S,D=h.shape
    c,s=model.model.rotary_emb(h,torch.arange(S,device=x.device)[None])
    q=att.q_norm(att.q_proj(h[end])).reshape(B,16,128)
    k=att.k_norm(att.k_proj(h)).view(B,S,16,128)
    v=att.v_proj(h).view(B,S,16,128)
    q=rotate(q,c[0,end[1],None,:],s[0,end[1],None,:])
    k=rotate(k,c[:,:,None,:],s[:,:,None,:])
    sc=torch.einsum('bhd,bshd->bhs',q,k)*att.scaling
    sc.masked_fill_(torch.arange(S,device=x.device)[None,None,:]>end[1][:,None,None],-torch.inf)
    prob=sc.float().softmax(-1).to(v.dtype)
    out=torch.einsum('bhs,bshd->bhd',prob,v)
    return prob,out,q,k,v

@torch.no_grad()
def features(model,tok,rows):
    device=model.device
    w=model.lm_head.weight[letters(tok)].detach()
    layer=model.model.layers[13]
    att=layer.self_attn
    cache={}
    for ix,x,end in batches(rows,tok,device,16):
        def save(key,v):
            if key not in cache:
                cache[key]=torch.empty((len(rows),)+v.shape[1:],dtype=torch.float32)
            cache[key][ix]=v.detach().float().cpu()
        data=model.model(x,use_cache=False,output_hidden_states=True)
        save('h',data.last_hidden_state[end])
        save('z',data.last_hidden_state[end]@w.T)
        h=data.hidden_states[13]
        p,out,q,k,v=parts(model,13,x,h,end)
        save('input',h[end])
        save('o',out.flatten(1))
        idx=[2,9]
        save('v',p[:,idx]@h)
        raw=att.o_proj(out.flatten(1))
        mid=h[end]+layer.post_attention_layernorm(raw)
        jac=w.float()[None].expand(len(ix),-1,-1)
        def backnorm(ly,y,g):
            y=y.float()[:,None,:]
            r=(y.square().mean(-1,True)+1e-6).rsqrt()
            yn=y*r
            grad=g*ly.weight.float()
            return (grad-(grad*yn).mean(-1,True)*yn)*r
        # Linearize residual and MLP paths with later attention fixed.
        for i in (15,14,13):
            l=model.model.layers[i]
            if i==13:
                a=mid
            else:
                residual=data.hidden_states[i]
                pe=model.model.rotary_emb(residual,torch.arange(x.size(1),device=device)[None])
                a=residual[end]+l.post_attention_layernorm(l.self_attn(residual,position_embeddings=pe,attention_mask=None)[0][end])
            mlp=l.mlp
            gate=mlp.gate_proj(a)
            up=mlp.up_proj(a)
            act=mlp.act_fn(gate)
            down=mlp.down_proj(act*up)
            if i==15:
                jac=backnorm(model.model.norm,a+l.post_feedforward_layernorm(down),jac)
            grad=backnorm(l.post_feedforward_layernorm,down,jac).to(w.dtype)@mlp.down_proj.weight
            dg=grad*(up*(gate.sigmoid()*(1+gate*(1-gate.sigmoid()))))[:,None]
            du=grad*act[:,None]
            jac=jac+(dg@mlp.gate_proj.weight+du@mlp.up_proj.weight).float()
        jac=backnorm(layer.post_attention_layernorm,raw,jac)
        save('jo',jac)
        dv=(jac.to(w.dtype)@att.o_proj.weight).reshape(len(ix),5,16,128)[:,:,idx]
        save('jv',dv)
        dk=torch.einsum('blhd,bshd->blhs',dv,v[:,:,idx])-(dv*out[:,None,idx]).sum(-1,True)
        ds=dk*p[:,None,idx]*att.scaling
        dq=torch.einsum('blhs,bshd->blhd',ds,k[:,:,idx])
        c,s=model.model.rotary_emb(h,torch.arange(x.size(1),device=device)[None])
        dq=rotate(dq,c[0,end[1],None,None,:],-s[0,end[1],None,None,:])
        rms=att.q_proj(h[end]).float().square().mean(-1,True).sqrt()
        save('jq',dq.float()*att.q_norm.weight.reshape(16,128)[idx].float()/rms[:,:,None,None])
    return cache

def blocks(c):
    yield 'lm',c['h'],torch.eye(5)[None].expand(len(c['h']),-1,-1)
    yield 'o',c['o'],c['jo']
    for k in range(2):
        yield 'v'+str(k),c['v'][:,k],c['jv'][:,:,k]
        yield 'q'+str(k),c['input'],c['jq'][:,:,k]

def basis(x,j,mask):
    j=(j-(j*mask[:,:,None]).sum(1,True)/mask.sum(1)[:,None,None])*mask[:,:,None]
    y=j.flatten(0,1)
    K=(y@y.T).view(len(x),5,len(x),5)*(x@x.T)[:,None,:,None]
    return K.reshape(len(y),len(y)),j

def fit(c,mask,target):
    mats={}
    K=0
    for name,x,j in blocks(c):
        gram,jc=basis(x,j,mask)
        factor=1/gram.diag().mean().clamp_min(1e-8)
        K=K+gram*factor
        mats[name]=x,jc,factor
    y=(target-centered(c['z'],mask)).flatten()
    penalty=(((target.square().sum(1)/mask.sum(1)).sqrt()+.15)/.65).pow(4)
    dual=torch.linalg.solve(K+torch.diag(penalty.repeat_interleave(5)),y).reshape(-1,5)
    return {name:factor*(jc*dual[:,:,None]).sum(1).T@x for name,(x,jc,factor) in mats.items()}

@torch.no_grad()
def edit(model,tok,training):
    rows=select_rows(training,tok)
    if not rows:
        return
    old=model.training
    model.eval()
    try:
        cache=features(model,tok,rows)
        mask,_,_=align(rows)
        d=fit(cache,mask,teacher(rows,cache['z']))
        att=model.model.layers[13].self_attn
        for name,delta in d.items():
            cap={'lm':.09,'o':.55,'v':.25,'q':.30}[name.rstrip('01')]
            delta.mul_((cap/delta.norm().clamp_min(1.e-8)).clamp_max(1.))
            if name=='lm':
                w=model.lm_head.weight
                idx=letters(tok)
                w[idx]=(w[idx].float()+delta.to(w.device)).to(w.dtype)
            else:
                if name=='o':
                    w=att.o_proj.weight
                else:
                    j=[2,9][int(name[-1])]
                    proj=att.q_proj if name[0]=='q' else att.v_proj
                    w=proj.weight[j*128:(j+1)*128]
                w.copy_((w.float()+delta.to(w.device)).to(w.dtype))
    finally:
        model.train(old)
