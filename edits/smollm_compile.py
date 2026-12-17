import torch,re
def groups(rows):
    g={}
    for row in rows:
        p=row['prompt'].strip().removesuffix('Answer with only the letter.').strip()
        stem,*opts=re.split(r'\n[A-E]\.\s+',p)
        if 3<=len(opts)<=5:
            g.setdefault((stem,tuple(sorted(opts))),[]).append((row,opts))
    return [v for v in g.values() if len(v)>1]
def encode(tok,p):
    return tok.encode(tok.apply_chat_template([dict(role="user",content=p)],tokenize=False,add_generation_prompt=True)+"The answer is",add_special_tokens=False)
def letters(tok):
    return [tok.encode(" "+c,add_special_tokens=False)[-1] for c in "ABCDE"]

def batches(model,tok,G,B=8):
    seq=[encode(tok,r['prompt']) for g in G for r,o in g]
    for a in range(0,len(seq),B):
        s=seq[a:a+B]
        n=max(map(len,s))
        x=torch.tensor([t+[2]*(n-len(t)) for t in s],device=model.device)
        idx=(torch.arange(len(s),device=x.device),torch.tensor([len(t)-1 for t in s],device=x.device))
        yield x,idx

@torch.no_grad()
def features(model,tok,G):
    m=model.model
    W=model.lm_head.weight[letters(tok)].float()
    D=W*m.norm.weight.float()
    D=D-D.mean(0)
    F=[];Z=[];H=[]
    for x,j in batches(model,tok,G):
        res=m(x,use_cache=True,output_hidden_states=True)
        h=res.hidden_states
        Z.append(h[-1][j].float()@W.T)
        co,si=m.rotary_emb(h[0],j[1][:,None])
        mask=torch.arange(x.size(1),device=x.device)[None,:]<=j[1][:,None]
        A=[];Y=[]
        for i in range(22,24):
            l=m.layers[i]
            a=l.self_attn
            q=a.q_proj(l.input_layernorm(h[i][j])).view(-1,32,64)
            u,v=q.chunk(2,-1)
            q=q*co+torch.cat([-v,u],-1)*si
            k,v=res.past_key_values.layers[i].keys,res.past_key_values.layers[i].values
            y=torch.nn.functional.scaled_dot_product_attention(q.unsqueeze(2),k,v,attn_mask=mask[:,None,None,:]).flatten(1)
            Y.append(y.float())
            T=D@a.o_proj.weight.float()
            A.append((y.float()[:,None]*T).view(len(x),5,32,64).sum(-1))
        H.append(torch.stack(Y,1).cpu())
        last=h[23][j]+a.o_proj(y)
        last=last+l.mlp(l.post_attention_layernorm(last))
        F.append(torch.cat(A,2)/last.float().square().mean(-1).sqrt()[:,None,None])
    return torch.cat(Z).cpu(),torch.cat(F).cpu(),torch.cat(H)

def coefficients(z,f,G,reg=.02):
    X=[];Y=[]
    offset=0
    for g in G:
        n=len(g[0][1])
        ids=torch.tensor([[o.index(c) for c in g[0][1]] for _,o in g])
        ix=(torch.arange(offset,offset+len(g))[:,None],ids)
        a,b=z[ix],f[ix]
        a=a-a.mean(1,True)
        X.append((b-b.mean(1,True)).flatten(0,1))
        Y.append((a.mean(0)-a).flatten())
        offset+=len(g)
    x,y=torch.cat(X),torch.cat(Y)
    return torch.linalg.solve(x.T@x+reg*len(y)*torch.eye(x.size(1)),x.T@y)

@torch.no_grad()
def edit(model,tok,training):
    import random
    pool=groups(training)
    rng=random.Random(42)
    rng.shuffle(pool)
    G=[]
    total=0
    for g in pool:
        if len(g)!=len(g[0][1]) or len(set(g[0][1]))!=len(g): continue
        if total+len(g)>128: continue
        G.append(g)
        total+=len(g)
    if not G: return
    G.sort(key=lambda g:len(g[0][0]['prompt']))
    z,f,H=features(model,tok,G)
    w=coefficients(z,f,G,.01)
    D=model.lm_head.weight[letters(tok)].float().cpu()*model.model.norm.weight.float().cpu()
    D=D[:4]-D[4:]
    P=torch.linalg.pinv(D)
    for i in range(2):
        M=model.model.layers[i+22].self_attn.o_proj.weight
        V=M.float().cpu()
        delta=P@((D@V)*w[32*i:32*i+32].repeat_interleave(64))
        X=H[:,i]
        gram=X@X.T
        delta=((delta@X.T)@torch.linalg.solve(gram+torch.eye(len(X))*gram.diag().mean()*.12,X))
        M.copy_((V+1.75*delta).to(M))
