"""Unconditional target-domain DDPM with partial forward noising (new implementation).
Fixed posterior variance and epsilon prediction; no paired sim/real images required.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self,a,b,td):
        super().__init__(); self.c1=nn.Conv2d(a,b,3,padding=1); self.c2=nn.Conv2d(b,b,3,padding=1)
        self.n1=nn.GroupNorm(4,b); self.n2=nn.GroupNorm(4,b); self.time=nn.Linear(td,b); self.skip=nn.Conv2d(a,b,1) if a!=b else nn.Identity()
    def forward(self,x,t):
        h=F.silu(self.n1(self.c1(x)))+self.time(t)[:,:,None,None]
        return self.skip(x)+self.n2(self.c2(F.silu(h)))


class Denoiser(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        if width<8 or width%8: raise ValueError('width must be divisible by 8')
        self.width=width; td=width*4
        self.time=nn.Sequential(nn.Linear(width,td),nn.SiLU(),nn.Linear(td,td))
        self.enc=Block(3,width,td); self.down=nn.Conv2d(width,width*2,4,2,1); self.mid=Block(width*2,width*2,td)
        self.dec=Block(width*3,width,td); self.out=nn.Conv2d(width,3,3,padding=1)
    def forward(self,x,t):
        half=self.width//2; freq=torch.exp(-math.log(10000)*torch.arange(half,device=x.device)/max(half-1,1))
        a=t.float()[:,None]*freq[None]; emb=self.time(torch.cat((a.sin(),a.cos()),1))
        h=self.enc(x,emb); z=self.mid(self.down(h),emb); z=F.interpolate(z,size=h.shape[-2:],mode='nearest')
        return self.out(self.dec(torch.cat((z,h),1),emb))


class DDPM(nn.Module):
    def __init__(self,steps=1000,beta_start=.0001,beta_end=.02):
        super().__init__()
        if steps<2 or not 0<beta_start<beta_end<1: raise ValueError('Invalid schedule')
        beta=torch.linspace(beta_start,beta_end,steps); alpha=1-beta; abar=alpha.cumprod(0); prev=torch.cat((torch.ones(1),abar[:-1]))
        for name,t in [('beta',beta),('alpha',alpha),('abar',abar),('posterior_var',beta*(1-prev)/(1-abar))]: self.register_buffer(name,t)
        self.steps=steps
    def q(self,x,t,noise):
        a=self.abar[t][:,None,None,None]; return a.sqrt()*x+(1-a).sqrt()*noise
    def loss(self,model,x):
        t=torch.randint(self.steps,(len(x),),device=x.device); noise=torch.randn_like(x)
        return F.mse_loss(model(self.q(x,t,noise),t),noise)
    @torch.no_grad()
    def translate(self,model,x,partial_steps,generator=None):
        if not 0<partial_steps<self.steps: raise ValueError('Require 0 < T prime < T')
        rand=lambda: torch.randn(x.shape,device=x.device,dtype=x.dtype,generator=generator)
        t=torch.full((len(x),),partial_steps-1,device=x.device,dtype=torch.long); z=self.q(x,t,rand())
        for i in range(partial_steps-1,-1,-1):
            t.fill_(i); eps=model(z,t); mean=(z-self.beta[i]/(1-self.abar[i]).sqrt()*eps)/self.alpha[i].sqrt()
            z=mean+(self.posterior_var[i].sqrt()*rand() if i else 0)
        return z.clamp(-1,1)
