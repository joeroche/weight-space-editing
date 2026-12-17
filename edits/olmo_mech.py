import torch

@torch.no_grad()
def _features(model,tok,rows):
    m=model.model
    dev=model.device
    ids=[tok.encode(' '+a,add_special_tokens=False)[0] for a in 'ABCDE']
    W=model.lm_head.weight[ids].float()
    U=(W-W.mean(0))*m.norm.weight.float()
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    data=[]
    for start in range(0,len(order),16):
        seq=[rows[i][0] for i in order[start:start+16]]
        L=max(map(len,seq))
        x=torch.tensor([s+[tok.pad_token_id]*(L-len(s)) for s in seq],device=dev)
        pos=torch.arange(L,device=dev)[None,:]
        last=torch.tensor([len(s)-1 for s in seq],device=dev)
        idx=(torch.arange(len(seq),device=dev),last)
        mask=pos<=last[:,None]
        hs=m(x,attention_mask=mask.long(),output_hidden_states=True,use_cache=False).hidden_states
        logits=hs[-1][idx].float()@W.T
        cos,sin=m.rotary_emb(hs[0],pos)
        cos=cos.float()[:,:,None,:]
        sin=sin.float()[:,:,None,:]
        def half(t):
            a,b=t.chunk(2,-1)
            return torch.cat((-b,a),-1)
        def rmsinv(t):
            return (t.float().square().mean(-1,keepdim=True)+1e-6).rsqrt()
        for layer in (13,15):
            l=m.layers[layer]
            a=l.self_attn
            h=hs[layer]
            r=h[idx]
            q0=a.q_proj(r)
            q=a.q_norm(q0).float().reshape(-1,16,128)
            k=a.k_norm(a.k_proj(h)).view(len(seq),L,16,128).float()
            v=a.v_proj(h).view(len(seq),L,16,128).float()
            k=cos*k+sin*half(k)
            # Move the query rotation to the keys.
            k=cos[0,last][:,None]*k-sin[0,last][:,None]*half(k)
            k=k/(128**0.5)
            z=(k*q[:,None]).sum(-1).masked_fill(~mask[:,:,None],-1.e9)
            p=z.softmax(1)
            c=(p[:,:,:,None]*v).sum(1)
            o=a.o_proj(c.flatten(1).to(h.dtype))
            if layer==13:
                R=r.float()
                A=U*l.post_attention_layernorm.weight.float()
                # Local direct-write Jacobian of head 9, at fixed RMS denominators.
                sl=slice(9*128,10*128)
                OV=A@a.o_proj.weight[:,sl].float()
                dv=(v[:,:,9]-c[:,None,9])@OV.T
                dy=dv*p[:,:,9:10]*rmsinv(o)[:,None]
                J=dy.transpose(1,2)@k[:,:,9]
                J=J*a.q_norm.weight[sl].float()*rmsinv(q0)[:,None]
            else:
                t=r+l.post_attention_layernorm(o)
                g=l.mlp.act_fn(l.mlp.gate_proj(t))*l.mlp.up_proj(t)
                d=l.mlp.down_proj(g)
                scale=rmsinv(t+l.post_feedforward_layernorm(d))
                G=g.float()*rmsinv(d)*scale
                B=U*l.post_feedforward_layernorm.weight.float()
        data.append(tuple(t.cpu() for t in (logits,R,J*scale[:,None],G)))
    inv=torch.tensor(order).argsort()
    return [torch.cat(col)[inv] for col in zip(*data)],B.cpu()

def _probes(tok):
    import random
    rng=random.Random(718)
    # Unkeyed item pools. No correctness information is used.
    pools="""Which material is commonly used in the process?|copper|glass|wood|iron|paper
Which of the following is most likely to change?|pressure|velocity|mass|temperature|density
What is the most likely location for this event?|China|India|Peru|Egypt|Japan
Which of the following is an example of adaptation?|a seed falls|a bird has a curved beak|a fire starts|the tide rises|a tree dies
A student repeated the experiment. Which observation should be recorded?|the water cooled down|the level rose|the sample became darker|a solid formed|the gas escaped
Which group is involved in this interaction?|insects|reptiles|birds|fish|mammals
What is the approximate value of the result?|10|15|20|25|30
What is the primary function of the structure?|providing support|transporting oxygen|storing energy|removing waste|protecting cells
Which of the following is a chemical change?|cutting a wire|burning a log|adding sugar to water|freezing a liquid|crushing a can
Which direction will the object move?|north|east|west|south|up
What is the best explanation for these results?|the surface was uneven|the sample was too small|the scale was inaccurate|the air was warmer|the light was blocked
Which of these is closest in meaning to persistent?|patient|quick|steady|firm|active
Which factor is most important in determining a region's climate?|latitude|elevation|soil type|vegetation|proximity to water
Which of the following represents a transfer of energy?|a ball rolls down a hill|a child jumps into water|a battery powers a lamp|a cup rests on a shelf|a window is closed
Which substance is likely to be found in the sample?|oxygen|calcium|sulfur|carbon|sodium
Which of these quantities is measured in meters?|length|time|volume|speed|weight
What is one possible consequence of the new policy?|prices increase|production falls|demand changes|employment rises|tax rates fall
Which of the following is characteristic of a desert?|little rainfall|rich soil|rapid growth|dense forest|high humidity
Which process occurs first in the cycle?|evaporation|condensation|precipitation|runoff|infiltration
Which statement best describes the relationship between the two variables?|both increase|one falls as the other rises|both remain constant|there is no relationship|both decrease
Which number is the largest?|42|84|67|38|73
Which term describes the motion of Earth around the Sun?|rotation|revolution|gravity|inertia|acceleration
Which part of the cell contains genetic information?|membrane|vacuole|nucleus|cytoplasm|cell wall
Which of the following is a source of light?|a mirror|a candle|the moon|a rock|a lens
What was the main cause of the conflict?|competition for land|religious differences|a change in government|economic problems|disputes over trade
Which property can be used to identify the unknown object?|shape|color|size|texture|hardness
Which instrument would be most useful for making the measurement?|ruler|timer|scale|beaker|compass
Which of these is the most reasonable prediction?|the population will grow|the habitat will shrink|food will become scarce|the species will migrate|the number will stay the same
A student wants to compare two solutions. Which test should be performed first?|measure the pH|compare the colors|heat each liquid|weigh the containers|add an indicator
Which type of wave travels through a vacuum?|sound|light|seismic|water|pressure
Which part of the body is involved in this response?|brain|heart|lungs|skin|liver
Which of the following is an example of a force?|friction|volume|density|heat|speed
In which environment would this organism most likely survive?|a shallow pond|an open grassland|a mountain forest|a rocky shore|an underground cave
Which organ helps to pump blood through the body?|heart|kidney|stomach|lung|brain
Which type of energy is stored in a stretched spring?|potential|kinetic|thermal|electrical|chemical
What would happen if the amount of available sunlight were reduced?|plants would make less food|more water would evaporate|temperatures would increase|clouds would disappear|rivers would flow faster
Where would you look to find the definition of a word?|dictionary|atlas|calendar|newspaper|novel
Which number is closest to the correct estimate?|100|150|200|250|300
Which of the following is a type of precipitation?|rain|fog|mist|dew|frost
A scientist studies the effect of fertilizer on plant height. What should be kept the same?|amount of water|amount of fertilizer|final height|growth rate|number of new leaves
Which example shows movement caused by gravity?|an apple drops|a magnet attracts metal|a kite rises|a motor turns|a light flashes
Who is responsible for making this decision?|the president|the governor|the mayor|the judge|the council
Which characteristic is shared by all living organisms?|they use energy|they have wings|they have fur|they produce flowers|they live in water
Which object would be the best conductor of electricity?|a metal rod|a rubber band|a plastic cup|a glass tube|a wooden block
Which one of these is a unit of time?|second|liter|gram|meter|degree
Which food is a good source of protein?|beans|rice|bread|apples|butter
A liquid turns into a gas when heated. What is this called?|evaporation|melting|freezing|condensation|deposition
What should the student do next to improve the investigation?|repeat the experiment|discard the observations|change several factors at once|write a different hypothesis|stop collecting data
Which feature is shown on the map?|a mountain|a lake|a river|a valley|a plain
Which of these events is most likely to occur next?|the car stops|the road becomes wet|the driver speeds up|the light changes|the engine starts
What is the main purpose of the passage?|to inform|to persuade|to entertain|to explain|to describe
Which system is primarily responsible for carrying nutrients around the body?|circulatory|respiratory|digestive|nervous|skeletal
Which of the following would reduce heat loss from a building?|adding insulation|opening a door|removing the roof|breaking a window|using a fan
Which color has the longest wavelength?|red|blue|green|yellow|violet
Which is the best description of a solid?|fixed shape and volume|fixed volume only|no fixed volume|fills any container|expands without limit
Which of the following is a simple machine?|lever|battery|motor|generator|lamp""".splitlines()
    rows=[]
    for i,row in enumerate(pools):
        stem,*o=row.split('|')
        rng.shuffle(o)
        n=(4,3,5,4,5,4,3,4)[i%8]
        o=o[:n]
        fmt=(i+i//8*3)%8
        for j in range(n):
            choices='\n'.join((a+'. ',a+') ','('+a+') ',a+': ')[(0,1,0,2,0,1,0,3)[fmt]]+b for a,b in zip('ABCDE',o[j:]+o[:j]))
            p=tok.apply_chat_template([{'role':'user','content':stem+('\n\n' if i%3==1 else '\n')+choices}],tokenize=False,add_generation_prompt=True)+'The answer is'
            rows.append((tok.encode(p,add_special_tokens=False),n,j))
    return rows

def _fit(rows,F,B):
    logits,R,J,G=F
    N=len(rows)
    y=torch.zeros_like(logits)
    for i,(_,n,j) in enumerate(rows):
        if j: continue
        z=logits[i:i+n,:n]
        z=z-z.mean(1,keepdim=True)
        mu=torch.stack([v.roll(k) for k,v in enumerate(z)]).mean(0)
        y[i:i+n,:n]=torch.stack([1.13*mu.roll(-k) for k in range(n)])-z
    # Dual ridge with two normalized linear responses.
    J=J.flatten(0,1)
    Kq=(R@R.T).repeat_interleave(5,0).repeat_interleave(5,1)*(J@J.T)
    Kg=G@G.T
    sq=0.35/Kq.diag().mean()
    sg=1.0/Kg.diag().mean()
    K=sq*Kq+torch.kron(sg*Kg,torch.eye(5))
    K.diagonal().add_(0.32)
    beta=torch.linalg.solve(K,y.flatten()).view(N,5)
    dq=((beta[:,:,None]*J.view(N,5,-1)).sum(1).T@R)*sq
    def lift(M):
        return M.T@torch.linalg.inv(M@M.T+1e-5*torch.eye(5))
    dd=(lift(B)@(beta.T@G))*sg
    return dq,dd

@torch.no_grad()
def edit(model, tok):
    rows=_probes(tok)
    F,B=_features(model,tok,rows)
    dq,dd=_fit(rows,F,B)
    layers=model.model.layers
    # Keep FP32 until the final rounded write, even for bfloat16.
    for w,delta,gain in ((layers[13].self_attn.q_proj.weight[1152:1280],dq,1.30),
                         (layers[15].mlp.down_proj.weight,dd,1.05)):
        w.copy_(w.float()+gain*delta.to(w.device))
