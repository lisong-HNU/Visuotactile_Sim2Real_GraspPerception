
import math
import torch
from torch import nn
from torch.nn import functional as F


def valid_mean(x, valid):
    return (x * valid.unsqueeze(-1)).sum(-2) / valid.sum(-1, keepdim=True).clamp(min=1)


class MaskedAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(4*d, d))

    def forward(self, x, valid):
        # MHA cannot softmax an all-masked row. A temporary dummy key avoids NaNs;
        # the true validity mask zeros its output immediately afterwards.
        safe = valid.clone()
        safe[:, 0] |= ~safe.any(dim=1)
        z = self.norm(x)
        y = self.attn(z, z, z, key_padding_mask=~safe, need_weights=False)[0]
        x = (x + y) * valid.unsqueeze(-1)
        return (x + self.ff(x)) * valid.unsqueeze(-1)


class TokenPool(nn.Module):
    """Learned CLS-query importance; top valid tokens plus aggregate of remainder.
    Fixed-size packing is unnecessary: invalid/padded entries have zero weight.
    This is a reconstruction of the retention idea, not the original CLS implementation.
    """
    def __init__(self, d, heads, dropout, ratio):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, std=.02)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ratio = ratio

    def forward(self, x, valid):
        b, n, d = x.shape
        safe = valid.clone(); safe[:, 0] |= ~safe.any(1)
        q = self.cls.expand(b, -1, -1)
        # Attention weights averaged across heads (PyTorch default).
        _, weights = self.attn(q, x, x, key_padding_mask=~safe, need_weights=True)
        score = weights[:, 0].masked_fill(~valid, -float('inf'))
        order = score.argsort(dim=1, descending=True)
        rank = order.argsort(dim=1)
        count = torch.ceil(valid.sum(1).float() * self.ratio).long()
        kept = valid & (rank < count[:, None]); rest = valid & ~kept
        aggregate = valid_mean(x, rest).unsqueeze(1)
        packed = torch.cat([x * kept.unsqueeze(-1), aggregate], 1)
        packed_valid = torch.cat([kept, rest.any(1, keepdim=True)], 1)
        # Always permit the CLS query as a key; zero branch after pooling if absent.
        keys = torch.cat([q, packed], 1)
        allowed = torch.cat([torch.ones_like(valid[:, :1]), packed_valid], 1)
        pooled = self.attn(q, keys, keys, key_padding_mask=~allowed, need_weights=False)[0][:, 0]
        return pooled * valid.any(1, keepdim=True)


class Branch(nn.Module):
    def __init__(self, cfg, data, spatial=True, temporal=True):
        super().__init__()
        d, p = cfg['embed_dim'], cfg['patch_size']
        self.p, self.frames, self.size = p, data['frames'], data['image_size']
        self.grid = math.ceil(self.size / p)
        self.window = cfg['temporal_window']
        self.spatial_enabled, self.temporal_enabled = spatial, temporal
        self.patch = nn.Conv2d(3, d, p, stride=p)
        self.pos = nn.Parameter(torch.empty(1, self.frames, self.grid**2, d))
        nn.init.normal_(self.pos, std=.02)
        args = (d, cfg['heads'], cfg['dropout'])
        self.space = nn.ModuleList([MaskedAttention(*args) for _ in range(cfg['depth'])]) if spatial else nn.ModuleList()
        self.time = nn.ModuleList([MaskedAttention(*args) for _ in range(cfg['depth'])]) if temporal else nn.ModuleList()
        self.spool = TokenPool(*args, cfg['retention_ratio'])
        self.tpool = TokenPool(*args, cfg['retention_ratio'])

    def forward(self, images, keep=None, reorganization=True):
        b, t, c, h, w = images.shape
        if (t,c,h,w) != (self.frames,3,self.size,self.size):
            raise ValueError('Expected [B,T,3,H,W] matching configuration')
        pad = self.grid*self.p - self.size
        x = self.patch(F.pad(images.reshape(b*t,c,h,w), (0,pad,0,pad)))
        x = x.flatten(2).transpose(1,2).reshape(b,t,self.grid**2,-1)
        b,t,n,d = x.shape
        if keep is None:
            keep = torch.ones((b,t,n), dtype=torch.bool, device=x.device)
        if keep.shape != (b,t,n) or keep.dtype != torch.bool:
            raise ValueError('keep mask must be bool [B,T,N]')
        # Mask AFTER positional embedding, and mask keys/values at every attention block.
        x = (x + self.pos) * keep.unsqueeze(-1)
        s = x
        for i in range(max(len(self.space),len(self.time))):
            if self.spatial_enabled:
                s = self.space[i](x.reshape(b*t,n,d), keep.reshape(b*t,n)).reshape(b,t,n,d)
            else:
                s = x
            if self.temporal_enabled:
                # Non-overlapping temporal windows. Default window equals the 8-frame clip.
                pieces=[]
                for start in range(0,t,self.window):
                    end=min(t,start+self.window); length=end-start
                    y=s[:,start:end].transpose(1,2).reshape(b*n,length,d)
                    m=keep[:,start:end].transpose(1,2).reshape(b*n,length)
                    pieces.append(self.time[i](y,m).reshape(b,n,length,d).transpose(1,2))
                x=torch.cat(pieces,dim=1)
            else:
                x=s
        mask = keep.flatten(1)
        s, x = s.flatten(1,2), x.flatten(1,2)
        if reorganization:
            return self.spool(s,mask), self.tpool(x,mask)
        return valid_mean(s,mask), valid_mean(x,mask)


class FusionNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, data = cfg['model'], cfg['data']; self.variant = m['variant']
        if self.variant not in {'proposed','wo_mg','df','visual','tactile','patch_only','patch_sa','patch_ta'}:
            raise ValueError('Unknown model variant')
        if m['patch_boundary']!='pad' or m['depth']<1 or m['temporal_window']<1 or not 0<m['retention_ratio']<=1:
            raise ValueError('Invalid reconstruction architecture settings')
        d = m['embed_dim']; self.frames=data['frames']; self.tokens_per_frame=math.ceil(data['image_size']/m['patch_size'])**2
        sa=self.variant not in {'patch_only','patch_ta'}; ta=self.variant not in {'patch_only','patch_sa'}
        self.visual = Branch(m,data,sa,ta) if self.variant!='tactile' else None
        self.tactile = Branch(m,data,sa,ta) if self.variant!='visual' else None
        self.modality_gating = self.variant=='proposed'
        self.gates = nn.ModuleList([nn.Sequential(nn.Linear(d,d),nn.Sigmoid()) for _ in range(4)]) if self.modality_gating else nn.ModuleList()
        inputs=2*d if self.variant in {'visual','tactile'} else 4*d
        if self.variant not in {'df','visual','tactile'}:
            self.spatial_fuse=nn.Sequential(nn.Linear(2*d,d),nn.GELU())
            self.temporal_fuse=nn.Sequential(nn.Linear(2*d,d),nn.GELU())
            inputs=2*d
        self.fusion=nn.Linear(inputs,m['fusion_dim'])
        self.classifier=nn.Sequential(nn.Linear(m['fusion_dim'],256),nn.GELU(),nn.Dropout(m['dropout']),nn.Linear(256,128),nn.GELU(),nn.Dropout(m['dropout']),nn.Linear(128,2))

    def freeze_encoder(self, freeze):
        # Reference patch projection only; NOT an ImageNet CNN.
        for branch in (self.visual,self.tactile):
            if branch is not None:
                for p in branch.patch.parameters(): p.requires_grad_(not freeze)

    def forward(self, visual, tactile, keep_v=None, keep_t=None, return_aux=False):
        if self.variant=='visual':
            feats=self.visual(visual,keep_v); gates=[]; fused=torch.cat(feats,1)
        elif self.variant=='tactile':
            feats=self.tactile(tactile,keep_t); gates=[]; fused=torch.cat(feats,1)
        else:
            vs,vt=self.visual(visual,keep_v)
            ts,tt=self.tactile(tactile,keep_t)
            feats=[vs,ts,vt,tt]; gates=[]
            if self.modality_gating:
                gates=[g(f) for g,f in zip(self.gates,feats)]
                feats=[f*g for f,g in zip(feats,gates)]
            if self.variant=='df': fused=torch.cat(feats,1)
            else: fused=torch.cat([self.spatial_fuse(torch.cat(feats[:2],1)),self.temporal_fuse(torch.cat(feats[2:],1))],1)
        logits=self.classifier(self.fusion(fused))
        if return_aux: return logits, {'gated_features':feats,'gate_weights':gates}
        return logits
